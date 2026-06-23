#!/usr/bin/env python3
"""Plot train/loss from a wandb offline run without cloud sync or login."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


def find_wandb_file(run_dir: Path) -> Path:
    run_dir = run_dir.resolve()
    if run_dir.is_file() and run_dir.suffix == ".wandb":
        return run_dir
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Directory not found: {run_dir}")

    if run_dir.name == "latest-run" or run_dir.is_symlink():
        run_dir = run_dir.resolve()

    files = sorted(run_dir.glob("run-*.wandb"))
    if not files:
        files = sorted(run_dir.rglob("run-*.wandb"))
    if not files:
        raise FileNotFoundError(f"No run-*.wandb under {run_dir}")
    return files[0]


def infer_max_step(run_dir: Path) -> int | None:
    """Best-effort upper bound from saved training config (wandb dir -> output_dir)."""
    try:
        output_dir = run_dir.parent.parent  # .../outputs/train/<job>/wandb/offline-run-*
        for cfg_path in (
            output_dir / "checkpoints/last/pretrained_model/train_config.json",
            output_dir / "checkpoints/last/training_state/training_step.json",
        ):
            if not cfg_path.is_file():
                continue
            data = json.loads(cfg_path.read_text())
            if "steps" in data:
                return int(data["steps"])
            if "step" in data:
                return int(data["step"])
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        pass
    return None


def extract_metric(text: str, metric_name: str, max_step: int | None = None) -> list[tuple[int, float]]:
    entries: list[tuple[int, float]] = []
    idx = 0
    while True:
        pos = text.find(metric_name, idx)
        if pos == -1:
            break
        before = text[max(0, pos - 200) : pos]
        steps = re.findall(r"_step[^\d]*(\d+)", before)
        after = text[pos : pos + 100]
        floats = re.findall(r"(\d+\.\d+|\d+)", after[len(metric_name) :])
        if steps and floats:
            try:
                step = int(steps[-1])
                val = float(floats[0].rstrip("."))
                if max_step is None or step <= max_step:
                    entries.append((step, val))
            except ValueError:
                pass
        idx = pos + 1

    by_step: dict[int, float] = {}
    for step, val in entries:
        if step not in by_step:
            by_step[step] = val
    return sorted(by_step.items())


def default_run_dir() -> Path:
    runs = sorted(
        Path("outputs/train").glob("*/wandb/offline-run-*"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not runs:
        raise FileNotFoundError("No outputs/train/*/wandb/offline-run-* found")
    return runs[0]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export train/loss PNG and CSV from a wandb offline run (no wandb login)."
    )
    parser.add_argument(
        "run_dir",
        nargs="?",
        default=None,
        help="offline run dir, wandb/latest-run symlink, or run-*.wandb file "
        "(default: newest outputs/train/*/wandb/offline-run-*)",
    )
    parser.add_argument(
        "--max-step",
        type=int,
        default=None,
        help="Ignore parsed steps above this value (default: from train_config.json or 100000)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: wandb run directory)",
    )
    args = parser.parse_args()

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Install matplotlib first: pip install matplotlib", file=sys.stderr)
        return 1

    run_path = Path(args.run_dir) if args.run_dir else default_run_dir()
    wandb_file = find_wandb_file(run_path)
    run_dir = wandb_file.parent
    out_dir = args.out_dir.resolve() if args.out_dir else run_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    max_step = args.max_step if args.max_step is not None else infer_max_step(run_dir)
    if max_step is None:
        max_step = 100_000

    text = wandb_file.read_bytes().decode("utf-8", errors="ignore")
    loss = extract_metric(text, "train/loss", max_step=max_step)
    if not loss:
        print(f"No train/loss parsed from {wandb_file}", file=sys.stderr)
        return 1

    steps, vals = zip(*loss)
    job_name = run_dir.parent.parent.name
    title = f"Training loss ({job_name})"

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(steps, vals, "b-", linewidth=1.5, label="train/loss")
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()

    png_path = out_dir / "loss_curve.png"
    csv_path = out_dir / "loss_history.csv"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    with csv_path.open("w", encoding="utf-8") as f:
        f.write("step,loss\n")
        for step, val in loss:
            f.write(f"{step},{val}\n")

    print(f"wandb:  {wandb_file}")
    print(f"PNG:   {png_path}")
    print(f"CSV:   {csv_path}")
    print(f"points: {len(loss)}, last: step={loss[-1][0]}, loss={loss[-1][1]:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
