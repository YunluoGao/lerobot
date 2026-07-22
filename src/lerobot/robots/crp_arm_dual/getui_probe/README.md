# crp_getui_probe — 官方 `IRobotService::getUI` 读夹爪 UI

独立 C++ 可执行文件，通过 **CrobotpOSSDK** 头文件里的 `IRobotService::getUI` 轮询示教器 UI 寄存器。  
**不**链接 `CrpRobotPy`（与主遥操作进程的写 UI / 发 GP 路径隔离）。

由 Python 侧 `lerobot.scripts.crp_gp.ui_probe.GripperUiProbeManager` 以子进程方式调用（每臂一个），**不要**在 teleop/record/deploy 运行期间对同一 IP 再手动起第二个实例。

## 在 LeRobot 中的角色

| 场景 | 说明 |
|------|------|
| 遥操作 | `lerobot-crp-tele-dual` 默认 `--gripper_ui_probe=true`，心跳日志中的 `L_UI50` / `L_POSIT` 等 |
| 录制 | `observation.state`：ui50←action；ui57 速度 + ui58 力矩（**不**做右臂地板） |
| 部署 | ui50←上次下发；读 ui57/ui58；**仅部署**右臂 ui58&lt;15→0（适配重装后空载约 6–11） |

| 项 | 说明 |
|----|------|
| 写入 UI50/51–54 | 主进程 `CrpRobotPy` |
| 读取 UI50/56/57/58 | 本子进程（`--json` 模式） |
| 默认索引 | `50,56,57,58`（与 `config_crp_arm_dual.py` 中 UI 常量一致） |
| 默认频率 | `2 Hz`（`--gripper_ui_probe_hz`） |

**首次使用前必须构建**（未构建时遥操作会打 warning，POSIT/SPEED/TORQUE 显示为 `?`）：

```bash
bash src/lerobot/robots/crp_arm_dual/getui_probe/build.sh
lerobot-crp-tele-dual
```

关闭子进程读数（部署会回退 SDK `get_ui`；录制力矩 ui58 可能为 0）：

```bash
lerobot-crp-tele-dual --gripper_ui_probe=false
```

调轮询频率：

```bash
lerobot-crp-tele-dual --gripper_ui_probe_hz=5
```

完整配置见 [`docs/CRP_DUAL_ARM.md`](../../../../../docs/CRP_DUAL_ARM.md)。

## 构建

```bash
bash src/lerobot/robots/crp_arm_dual/getui_probe/build.sh
```

- 头文件：仓库里的 `CrobotpOSSDK-*/cpp/include`
- **默认运行时库**：`third_party/CrpRobotPy/libRobotService.so`（与 `lerobot-crp-tele-dual` 相同，可用仓库根目录的 `license.key`）
- 构建时会自动把仓库根目录的 `license.key` 复制到本目录

若要用 **CrobotpOSSDK 安装包自带** 的 `bin/libRobotService.so`（需厂商为该版本单独授权）：

```bash
CRP_PROBE_LIB=oss bash src/lerobot/robots/crp_arm_dual/getui_probe/build.sh
```

产物：

- `src/lerobot/robots/crp_arm_dual/getui_probe/crp_getui_probe`
- `src/lerobot/robots/crp_arm_dual/getui_probe/libRobotService.so`

## 授权（`unlicensed` / `getService failed`）

日志里出现：

```text
[warning] unlicensed
error: getService<IRobotService> failed
```

说明 **`license.key` 与当前目录下的 `libRobotService.so` 不匹配**。

| 使用的库 | `license.key` |
|----------|----------------|
| 默认（CrpRobotPy vendor） | 仓库根目录 `license.key`（构建时会复制到本目录） |
| `CRP_PROBE_LIB=oss` | 需向卡诺普索取 **针对 CrobotpOSSDK 1.0.4 / 本机** 的授权 |

检查本目录文件是否存在且匹配：

```bash
cd src/lerobot/robots/crp_arm_dual/getui_probe
ls -la license.key libRobotService.so crp_getui_probe
```

修复后重新 `build.sh`，再跑 `lerobot-crp-tele-dual`；子进程 stderr 中不应再出现 `unlicensed`。

### `connect` 失败 / 段错误

- **段错误**：旧版在 `connect` 失败后会重复释放 SDK，请重新 `bash .../build.sh` 后再试。
- **Could not connect**：检查 `ping`、柜机上电/急停、IP 是否与 `ip1`/`ip2` 一致。
- **与遥操作并发**：每臂已有一个子进程；勿对同一 IP 再起额外 SDK 连接。

## 子进程参数（Python 调用）

`GripperUiProbeManager` 启动时固定传：`--json`、`--arm-label`、`--indices 50,56,57,58`、`--hz`。  
修改 C++ 后需重新 `build.sh`。

## 注意

- 默认链接 **CrpRobotPy 的 `libRobotService.so`**（与遥操作同授权）；纯 1.0.4 包 so 用 `CRP_PROBE_LIB=oss` 并换对应 `license.key`。
- 本工具**只读** UI；写 UI50/51–54 仍由主进程完成。
- Python 侧仅通过子进程 stdout 解析 JSON，无编译期依赖。
