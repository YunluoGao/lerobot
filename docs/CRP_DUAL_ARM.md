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

# 遥操
lerobot-crp-tele-dual

# 录制（``--dataset.single_task`` 必写）
lerobot-crp-record-dual \
  --dataset.repo_id=user/20260622_wy_try \
  --dataset.single_task=rotation \
  --dataset.episode_time_s=300 \
  --dataset.reset_time_s=10 \
  --dataset.num_episodes=10 \
  --resume=false \
  --gp_align_delay_s=5

# 续录
lerobot-crp-record-dual \
  --dataset.repo_id=user/20260622_wy_1 \
  --dataset.root=/home/crp/.cache/huggingface/lerobot/user/20260622_wy_1 \
  --dataset.single_task=rotation \
  --dataset.episode_time_s=300 \
  --dataset.reset_time_s=20 \
  --dataset.num_episodes=3 \
  --resume=true \
  --gp_align_delay_s=5

# 离线看数据
lerobot-dataset-viz --repo-id user/20260622_wy_1 --episode-index 0

# 查看文件夹中数据组数
grep -E 'total_episodes' \
  ~/.cache/huggingface/lerobot/user/20260618_gyl_1/meta/info.json

# 合并数据集
lerobot-edit-dataset \
  --new_repo_id=user/20260618_gyl_merged \
  --operation.type=merge \
  --operation.repo_ids="['user/20260618_gyl_1', 'user/20260618_gyl_2', 'user/20260618_gyl_3']"

# 训练
pip install -e ".[training]"
lerobot-train \
  --policy.type=act \
  --dataset.repo_id=user/20260618_gyl_1 \
  --output_dir=outputs/train/act_20260618_gyl \
  --job_name=act_20260618_gyl \
  --policy.device=cuda \
  --steps=50000 \
  --batch_size=4 \
  --eval.n_episodes=0 \
  --wandb.enable=false \
  --policy.push_to_hub=false

# GJ 回放
lerobot-crp-replay-dual \
  --dataset.repo_id=user/20260618_gyl_1 \
  --dataset.episode=0 \
  --max_joint_delta_deg=5 \
  --speed_ratio=20 \
  --gp_align_delay_s=5

# 策略部署
lerobot-crp-deploy-dual \
  --policy.path=outputs/train/act_20260618_gyl/checkpoints/last/pretrained_model \
  --policy.n_action_steps=100 \
  --single_task=rotation \
  --fps=16 \
  --duration_s=600 \
  --max_joint_delta_deg=10 \
  --speed_ratio=25 \
  --play_sounds=false \
  --gp_align_delay_s=5
```

改代码或首次克隆后刷新 CLI：`pip install -e ".[crp-dual-arm]"`

---

## 默认参数（可复制命令）

### 遥操作 — 完整默认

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

### 录制 — 完整默认

**必写：** `--dataset.single_task=...`（无默认值；与训练/部署时的任务描述保持一致）。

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
  --right_joint_backend=auto \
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
  --right_joint_backend=auto \
  --gripper_ui_probe=true \
  --gripper_ui_probe_hz=1.0 \
  --gp_lock_on_exit=true \
  --play_sounds=true
```

### 查看全部 CLI 选项

```bash
lerobot-crp-tele-dual --help
lerobot-crp-record-dual --help
lerobot-crp-replay-dual --help
lerobot-crp-deploy-dual --help
```

### 核心目录

| 路径 | 作用 |
| ---- | ---- |
| `src/lerobot/scripts/lerobot_crp_tele_dual.py` | 遥操作 CLI |
| `src/lerobot/scripts/lerobot_crp_record_dual.py` | 录制 CLI |
| `src/lerobot/scripts/lerobot_crp_replay_dual.py` | 数据集 GJ 回放 CLI |
| `src/lerobot/scripts/lerobot_crp_deploy_dual.py` | ACT 等策略 GJ 部署 CLI |
| `src/lerobot/scripts/crp_gp/` | GP 环、录制、deploy、配置 |
| `src/lerobot/robots/crp_arm_dual/` | CRP 双臂 Robot |
| `third_party/CrpRobotPy/` | 厂商 SDK |
| `third_party/README.md` | CrpRobotPy 说明 |

---

## 环境安装

| 组件 | 说明 |
| ---- | ---- |
| Conda | **`lerobot_duo_arm`**，Python **≥ 3.12** |
| LeRobot | `pip install -e ".[crp-dual-arm]"`（含 Orbbec SDK + RealSense + dataset） |
| 训练 | 另装 `pip install -e ".[training]"` |
| CrpRobotPy | 从 `~/python_C++/CrpRobotPy` 编译，部署 `CrpRobotPy.so` |
| UI 探针 | `bash src/lerobot/robots/crp_arm_dual/getui_probe/build.sh` |

```bash
cd ~/lerobot
conda activate lerobot_duo_arm
pip install -e ".[crp-dual-arm]"
pip install -e ".[training]"    # 仅训练时需要
```