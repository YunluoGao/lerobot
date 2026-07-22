# LeRobot + 双 CRP 臂遥操作与数据采集

LeRobot 适配 **卡诺普（CRP）双 GP 从臂 + 双 SO101 主臂**：遥操作、数据集录制、ACT 训练、GJ 回放与策略部署。

**Conda 环境：** `lerobot_duo_arm`（双臂专用，下文命令均在此环境中执行）

顶视 Orbbec 与 `lerobot-find-cameras` 相同，走 **OrbbecSDK**（`OrbbecCameraConfig`）；默认 `serial_number=""` 自动连接第一台 Orbbec，**无需** `export ORBBEC_PATH`。

## 目录

- [常用命令](#常用命令)
- [默认参数](#默认参数)
- [环境安装](#环境安装)
- [CrpRobotPy 自检](#crprobotpy-自检)
- [开录前检查](#开录前检查)
- [遥操作](#遥操作)
- [数据采集](#数据采集)
- [训练](#训练)
- [回放与策略部署](#回放与策略部署)
- [已知限制与排查](#已知限制与排查)
- [后续待办明细](#后续待办明细)

---

## 常用命令

```bash
cd ~/lerobot
conda activate lerobot_duo_arm
sudo chmod 666 /dev/ttyACM*

# 相机自检（可选；多台 Orbbec 或排查时用）
lerobot-find-cameras

# Z 下限标定
lerobot-crp-calibrate-z-dual \
  --calib_z_floor_mm=42 \
  --calib_z_scale=1.0 \
  --gp_align_delay_s=5

sed -i 's/"left_z_floor_mm": 132.0/"left_z_floor_mm": 137.0/' \
  ~/.cache/huggingface/lerobot/calibration/crp_dual_z_floor.json

cat ~/.cache/huggingface/lerobot/calibration/crp_dual_z_floor.json

# 遥操
lerobot-crp-tele-dual

# 录制（``--dataset.single_task`` 必写）
lerobot-crp-record-dual \
  --dataset.repo_id=user/20260630_gyl_right_fixed_2 \
  --dataset.single_task="Right arm: pick part, place in center yellow box, retreat." \
  --dataset.episode_time_s=100 \
  --dataset.reset_time_s=20 \
  --dataset.num_episodes=30 \
  --resume=false \
  --gp_align_delay_s=5

# --dataset.single_task="Right arm: pick part, place in center yellow box, retreat."
# --dataset.single_task="Left arm: grasp gray top, rotate 90deg CW, place on left base, release, retreat."
# --dataset.single_task="Dual-arm assembly: right seats part in center yellow box; left rotates gray top 90deg CW, lifts with box to left base, releases."

# 续录
lerobot-crp-record-dual \
  --dataset.repo_id=user/20260630_gyl_right_fixed_1 \
  --dataset.root=/home/crp/.cache/huggingface/lerobot/user/20260630_gyl_right_fixed_1 \
  --dataset.single_task="Right arm: pick part, place in center yellow box, retreat." \
  --dataset.episode_time_s=100 \
  --dataset.reset_time_s=3 \
  --dataset.num_episodes=10 \
  --resume=true \
  --gp_align_delay_s=5

# 离线看数据
lerobot-dataset-viz --repo-id user/20260630_gyl_right_fixed_1 --episode-index 23

# 查看文件夹中数据组数
grep -E 'total_episodes' \
  ~/.cache/huggingface/lerobot/user/20260630_gyl_right_fixed_1/meta/info.json

# 合并数据集
lerobot-edit-dataset \
  --new_repo_id=user/20260630_gyl_fixed_merged \
  --operation.type=merge \
  --operation.repo_ids="['user/20260626_gyl_fixed_1', 'user/20260626_gyl_fixed_2', 'user/20260630_gyl_fixed_1', 'user/20260630_gyl_fixed_2']"

# 删除数据
lerobot-edit-dataset \
  --repo_id user/20260630_gyl_fixed_2 \
  --operation.type delete_episodes \
  --operation.episode_indices "[23]"

# 训练
## act
lerobot-train \
  --policy.type=act \
  --dataset.repo_id=user/20260630_gyl_fixed_merged \
  --output_dir=outputs/train/act_20260630_gyl_fixed \
  --job_name=act_20260630_gyl_fixed \
  --policy.device=cuda \
  --steps=40000 \
  --batch_size=8 \
  --save_freq=10000 \
  --eval.n_episodes=0 \
  --wandb.enable=true \
  --wandb.mode=offline \
  --policy.push_to_hub=false

## smolvla
lerobot-train \
  --policy.type=smolvla \
  --policy.pretrained_path=lerobot/smolvla_base \
  --policy.load_vlm_weights=true \
  --dataset.repo_id=user/20260624_gyl_merged \
  --output_dir=outputs/train/smolvla_20260624_gyl \
  --job_name=smolvla_20260624_gyl \
  --policy.device=cuda \
  --steps=40000 \
  --batch_size=16 \
  --save_freq=10000 \
  --eval.n_episodes=0 \
  --wandb.enable=true \
  --wandb.mode=offline \
  --policy.push_to_hub=false

## pi0
lerobot-train \
  --policy.type=pi0 \
  --policy.pretrained_path=lerobot/pi0_base \
  --dataset.repo_id=user/20260622_gyl_merged \
  --output_dir=outputs/train/pi0_20260623_gyl \
  --job_name=pi0_20260623_gyl \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --policy.gradient_checkpointing=true \
  --policy.compile_model=true \
  --steps=50000 \
  --batch_size=16 \
  --eval.n_episodes=0 \
  --wandb.enable=true \
  --wandb.mode=offline \
  --policy.push_to_hub=false

# GJ 回放
lerobot-crp-replay-dual \
  --dataset.repo_id=user/gyl_duo_arm_mixture_subtask \
  --dataset.episode=30 \
  --max_joint_delta_deg=10 \
  --speed_ratio=10 \
  --gp_align_delay_s=3

# 查看loss曲线（loss_curve.png + loss_history.csv）
python scripts/plot_wandb_offline.py outputs/train/act_20260626_gyl_fixed/wandb/latest-run

# 策略部署
## act
lerobot-crp-deploy-dual \
  --policy.path=outputs/train/act_20260626_gyl_fixed/checkpoints/030000/pretrained_model \
  --policy.n_action_steps=30 \
  --fps=16 \
  --duration_s=null \
  --max_joint_delta_deg=10 \
  --speed_ratio=20 \
  --play_sounds=false \
  --gp_align_delay_s=5

lerobot-crp-deploy-dual \
  --policy.path=outputs/train/act_20260625_gyl_curriculum/checkpoints/030000/pretrained_model \
  --policy.n_action_steps=10 \
  --fps=16 \
  --duration_s=null \
  --max_joint_delta_deg=10 \
  --speed_ratio=25 \
  --play_sounds=false \
  --gp_align_delay_s=5

## smolvla
lerobot-crp-deploy-dual \
    --policy.path=outputs/train/smolvla_20260624_gyl/checkpoints/last/pretrained_model \
    --policy.n_action_steps=30 \
    --single_task="Dual-arm assembly: right seats part in center yellow box; left rotates gray top 90deg CW, lifts with box to left base, releases." \
    --fps=16 \
    --duration_s=null \
    --max_joint_delta_deg=10 \
    --speed_ratio=20 \
    --play_sounds=false \
    --gp_align_delay_s=5

## pi05
conda activate lerobot_pi05

lerobot-crp-deploy-dual \
    --policy.path=outputs/train/pi05_subtask/checkpoints/080000/pretrained_model \
    --policy.compile_model=false \
    --policy.n_action_steps=50 \
    --single_task="Dual-arm assembly: right seats part in center yellow box; left rotates gray top 90deg CW, lifts with box to left base, releases." \
    --fps=16 \
    --duration_s=null \
    --max_joint_delta_deg=20 \
    --speed_ratio=25 \
    --gp_align_delay_s=3 \
    --play_sounds=false

```

改代码或首次克隆后刷新 CLI：`pip install -e ".[crp-dual-arm]"`

---

## 默认参数（可复制命令）

### 遥操作 — 完整默认

若已运行过 Z 标定，启动时会从 `crp_dual_z_floor.json` 自动加载 `left/right.z_floor_mm`（`--use_z_floor_calib=true`，默认开启）。下列 `--left.z_floor_mm` / `--right.z_floor_mm` 仅在未标定或加 `--use_z_floor_calib=false` 时生效。

```bash
lerobot-crp-tele-dual \
  --robot.ip1=192.168.0.100 \
  --robot.ip2=192.168.0.101 \
  --fps=80 \
  --gp_send_fps=50 \
  --gp_align_delay_s=5 \
  --gp_position_step_mm=80 \
  --gripper_send_fps=0 \
  --gripper_min_pos_delta=0.35 \
  --gripper_ui_probe=true \
  --gripper_ui_probe_hz=1.0 \
  --use_z_floor_calib=true \
  --left.gp_index=10 \
  --left.wrist_roll_sign=-1.0 \
  --left.wrist_flex_sign=0 \
  --left.wrist_roll_max_step_deg=12.0 \
  --left.wrist_flex_max_step_deg=12.0 \
  --left.z_floor_mm=42.0 \
  --left.z_scale=2.0 \
  --right.gp_index=20 \
  --right.wrist_roll_sign=-1.0 \
  --right.wrist_flex_sign=0 \
  --right.wrist_roll_max_step_deg=2.0 \
  --right.wrist_flex_max_step_deg=1.0 \
  --right.z_floor_mm=42.0 \
  --right.z_scale=2.0
```

### Z 下限标定 — 遥操单次采样

标定阶段临时将软件 Z 下限设为 `0`（`--calib_z_floor_mm`），用主臂分别压左右从臂到最低安全位，**每臂按一次热键采样**。左右均采样后写入固定路径（默认 `~/.cache/huggingface/lerobot/calibration/crp_dual_z_floor.json`），**`z_floor_mm` = 采样 Z（无安全余量）**。

```bash
lerobot-crp-calibrate-z-dual \
  --robot.ip1=192.168.0.100 \
  --robot.ip2=192.168.0.101 \
  --calib_z_floor_mm=0 \
  --calib_z_scale=1.0 \
  --gp_align_delay_s=5
```

**热键（保持本终端聚焦）：** `l` = 采样左臂 TCP Z（仅一次） · `r` = 采样右臂 · `q` = 结束并保存。

**保存路径：** `~/.cache/huggingface/lerobot/calibration/crp_dual_z_floor.json`（可用环境变量 `HF_LEROBOT_CALIBRATION` 改目录）。

**配置定义：** `CalibrateZDualConfig` 在 `src/lerobot/scripts/crp_gp/config.py`。

之后直接运行 `lerobot-crp-tele-dual` / `lerobot-crp-record-dual` 会自动读取该文件。若要改用 CLI 参数或代码默认值，加 `--use_z_floor_calib=false`。

### 录制 — 完整默认

**必写：** `--dataset.single_task=...`（无默认值；与训练/部署时的任务描述保持一致）。

与遥操相同，默认 `--use_z_floor_calib=true`，从 `crp_dual_z_floor.json` 加载 `left/right.z_floor_mm`。

```bash
lerobot-crp-record-dual \
  --robot.ip1=192.168.0.100 \
  --robot.ip2=192.168.0.101 \
  --dataset.repo_id=user/date_name_ordinal \
  --dataset.single_task=assemble \
  --dataset.fps=16 \
  --dataset.episode_time_s=300 \
  --dataset.reset_time_s=30 \
  --dataset.num_episodes=30 \
  --dataset.push_to_hub=false \
  --dataset.num_image_writer_processes=0 \
  --dataset.num_image_writer_threads_per_camera=2 \
  --resume=false \
  --control_fps=80 \
  --gp_send_fps=50 \
  --gp_align_delay_s=5 \
  --gp_position_step_mm=80 \
  --gripper_ui_probe=true \
  --gripper_ui_probe_hz=1.0 \
  --use_z_floor_calib=true \
  --display_data=false \
  --play_sounds=true
```

相机默认：`top` Orbbec SDK 640×480@30（自动第一台）；腕部 RealSense `218622273151` / `218622278121`，848×480@30，**须 USB3**。MP4 编码 `h264` / `crf=18`。

热键：**→**/ **d** 结束本集；**←**/ **a** 重录；**Esc** 停止。

### 回放 — 完整默认

```bash
lerobot-crp-replay-dual \
  --robot.ip1=192.168.0.100 \
  --robot.ip2=192.168.0.101 \
  --dataset.repo_id=user/20260615_gyl_1 \
  --dataset.episode=0 \
  --gj_register_left=10 \
  --gj_register_right=20 \
  --gj_trajectory_group_size=5 \
  --max_joint_delta_deg=5 \
  --speed_ratio=20 \
  --gp_align_delay_s=5 \
  --gp_lock_on_start=false \
  --gp_lock_on_exit=true \
  --play_sounds=true
```

省略 `--dataset.fps` 时使用数据集 meta fps（CRP 录制通常为 16）。默认 replay **无相机**（仅 GJ 验证）。

### 策略部署 — 完整默认

```bash
lerobot-crp-deploy-dual \
  --policy.path=outputs/train/your_run/checkpoints/last/pretrained_model \
  --policy.n_action_steps=1 \
  --robot.ip1=192.168.0.100 \
  --robot.ip2=192.168.0.101 \
  --single_task=assemble \
  --fps=4 \
  --duration_s=60 \
  --gj_register_left=10 \
  --gj_register_right=20 \
  --gj_trajectory_group_size=5 \
  --max_joint_delta_deg=3 \
  --speed_ratio=10 \
  --gp_align_delay_s=5 \
  --gripper_ui_probe=true \
  --gripper_ui_probe_hz=1.0 \
  --gripper_ui50_close_threshold=100 \
  --gp_lock_on_exit=true \
  --play_sounds=true
```

**夹爪 UI50 闭合阈值（deploy 专用）：** CRP 上 `ui50=0` 全闭、`255` 全开。策略若预测偏小（例如该夹紧却输出 50–99），夹爪会夹不稳。`--gripper_ui50_close_threshold=100`（**默认**）会把 **小于 100** 的 `left_ui50` / `right_ui50` **按 0 发送**（强制全闭）。`--gripper_ui50_close_threshold=null` 关闭该 remap；可试 `80` 等更保守值。仅影响 deploy/replay 的 GJ 发送，**录制不受影响**；replay 默认不启用（阈值为 `null`）。

### 查看全部 CLI 选项

```bash
lerobot-crp-tele-dual --help
lerobot-crp-calibrate-z-dual --help
lerobot-crp-record-dual --help
lerobot-crp-replay-dual --help
lerobot-crp-deploy-dual --help
```

### 核心目录

| 路径 | 作用 |
| ---- | ---- |
| `src/lerobot/scripts/crp_gp/config.py` | 双臂 CRP 配置（tele/record/replay/deploy + Z-floor JSON） |
| `src/lerobot/scripts/crp_gp/record.py` | 录制控制环 / 热键 / reset（入口编排在 CLI） |
| `src/lerobot/scripts/lerobot_crp_calibrate_z_dual.py` | Z 下限标定 CLI |
| `src/lerobot/scripts/lerobot_crp_tele_dual.py` | 遥操作 CLI |
| `src/lerobot/scripts/lerobot_crp_record_dual.py` | 录制 CLI（会话编排） |
| `src/lerobot/scripts/lerobot_crp_replay_dual.py` | 数据集 GJ 回放 CLI |
| `src/lerobot/scripts/lerobot_crp_deploy_dual.py` | ACT 等策略 GJ 部署 CLI |
| `src/lerobot/scripts/crp_gp/` | GP 环、录制、deploy、配置 |
| `src/lerobot/robots/crp_arm_dual/` | CRP 双臂 Robot |
| `third_party/CrpRobotPy/` | 厂商 SDK |
| `third_party/README.md` | CrpRobotPy 说明 |
| `$HF_LEROBOT_HOME/models/SO101/` | SO101 URDF + meshes（本机缓存，不进 git） |

---

## 环境安装

| 组件 | 说明 |
| ---- | ---- |
| Conda | **`lerobot_duo_arm`**，Python **≥ 3.12** |
| LeRobot | `pip install -e ".[crp-dual-arm]"`（含 Orbbec SDK + RealSense + dataset） |
| 训练 | 另装 `pip install -e ".[training]"` |
| CrpRobotPy | 从 `~/python_C++/CrpRobotPy` 编译，部署 `CrpRobotPy.so` |
| UI 探针 | `bash src/lerobot/robots/crp_arm_dual/getui_probe/build.sh` |
| SO101 URDF | 放在 `$HF_LEROBOT_HOME/models/SO101/`（与标定同属缓存树；见下） |

```bash
cd ~/lerobot
conda activate lerobot_duo_arm
pip install -e ".[crp-dual-arm]"
pip install -e ".[training]"

# SO101 主臂 FK 模型（$HF_LEROBOT_HOME/models/SO101/；也可 export SO101_URDF=...）
mkdir -p ~/.cache/huggingface/lerobot/models/SO101
cp -a /path/to/so101_new_calib.urdf ~/.cache/huggingface/lerobot/models/SO101/
cp -a /path/to/assets ~/.cache/huggingface/lerobot/models/SO101/
# 例：从另一份 checkout 拷贝
# cp -a ~/ego/lerobot/third_party/SO101/{so101_new_calib.urdf,assets} \
#   ~/.cache/huggingface/lerobot/models/SO101/
```
