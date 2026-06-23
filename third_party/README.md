# CrpRobotPy SDK

Binaries: `CrpRobotPy.so`, `libRobotService.so`.

## Build (recommended)

Dual-arm reads require `dlmopen` isolation for the second `libRobotService.so` session.
Build from source and deploy **CrpRobotPy.so only** (keep vendor `libRobotService.so`):

```bash
cd ~/python_C++/CrpRobotPy
PYTHON=~/miniforge3/envs/lerobot_duo_arm/bin/python3 ./build.sh
cp -f CrpRobotPy.so ~/lerobot/third_party/CrpRobotPy/
cp -f ~/lerobot/license.key ~/lerobot/third_party/CrpRobotPy/
```

Do **not** overwrite `libRobotService.so` unless you also replace `license.key` with the
matching CrobotpOSSDK authorization (`DEPLOY_OSS_LIB=1 ./build.sh`).

Vendor layout: `libRobotService.so` ~14.4 MB + repo root `license.key` (480 B hex file).

See also `接口参考文件.cpp` for the pybind surface.

## Verify native dual-arm API

LeRobot expects **native** pybind methods on `CrpRobotPy` (no separate patch module):

```bash
conda activate lerobot_duo_arm
cd ~/lerobot
python -c "
from lerobot.robots.crp_arm_dual.sdk import ensure_crp_sdk_loaded
ensure_crp_sdk_loaded()
from CrpRobotPy import CrpRobotPy
r = CrpRobotPy()
print('connect_second', hasattr(r, 'connect_second'))
print('read_end_pose_user_second', hasattr(r, 'read_end_pose_user_second'))
print('read_joints_second', hasattr(r, 'read_joints_second'))
print('set_GJs_second', hasattr(r, 'set_GJs_second'))
"
```

If any are missing, rebuild from `~/python_C++/CrpRobotPy` and redeploy `CrpRobotPy.so`.

## Exit segfault (dual session)

Some builds segfault when the pybind destructor runs after dual disconnect. `CRPArmDual.disconnect()`
registers `os._exit(0)` at process exit. Disable with: `export CRP_DUAL_NO_OS_EXIT=1`.
