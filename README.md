# RoboDojo VR

用 VR 手柄或键盘控制 RoboDojo 仿真中的双 X5 机械臂，支持连续试操、切换布局和录制。每条录制包含头部及左右腕相机、关节状态和动作。VR 模式另外保存原始手柄数据与控制诊断。

## 从哪里读代码

| 功能 | 入口 |
|---|---|
| 启动与回合控制 | [vr-teleop.sh](vr-teleop.sh)、[vr.sh](vr.sh) |
| 宿主机输入 | [sources.py](host_input/robodojo_vr_input/sources.py)、[bridge.py](host_input/robodojo_vr_input/bridge.py) |
| 手柄相对位姿转夹爪中心目标 | [mapping.py](vr/robodojo_vr/mapping.py) |
| 双臂逆运动学和夹爪控制 | [controller.py](vr/robodojo_vr/controller.py)、[batch_ik.py](vr/robodojo_vr/batch_ik.py) |
| 仿真步进 | [runner.py](vr/runner.py) 调用 [eval_env.py](bundle/RoboDojo/src/eval_client/eval_env.py) 的 `take_action()` |
| 键盘点动 | [gui_teleop.py](robodojo_capture/gui_teleop.py) |
| 写入 HDF5 和视频 | [recording.py](vr/robodojo_vr/recording.py)、[writer.py](vr/robodojo_vr/writer.py) |

## 准备运行环境

这是从 `robodojo-vr-collection.bundle` 的提交 `6a61a1a8bedb76837a3098d05e80f81e067c2806` 整理的主代码。下面的命令均在项目根目录执行。仅运行 Python 单元测试时可以跳过部署。

1. 准备 Linux x86_64、NVIDIA RTX GPU、Docker、NVIDIA Container Toolkit 和图形桌面。执行下方脚本可从相同版本的交付包恢复 IsaacLab、cuRobo、XPolicyLab、XRoboToolkit PC-Service 源码和 GUI 字体。脚本检查提交号，跳过已有文件。没有交付包时需自行提供这些依赖。
2. 在 [config/deployment.json](config/deployment.json) 中填写本机 RoboDojo 资产目录和兼容基础镜像的 Docker ID。镜像需包含 Isaac Sim 5.1、Python 3.11 环境 `/opt/conda/envs/robodojo` 和仿真依赖。核对并同意对应许可后运行构建。启动器会为容器设置 Isaac 的许可接受变量。
3. 真实手柄需要 Python 3.12 宿主环境以及匹配的原生 SDK。交付包缺少 `libPXREARobotSDK.so`，需通过 `XRBT_SDK_LIBRARY` 指定另行取得的库。按[宿主机说明](host_input/README.md)安装编译依赖并创建 `host-runtime/envs/xrbt-input`。构建后用 `scripts/deploy_host.py` 准备输入进程使用的 `host-env`。

```bash
./scripts/restore_dependencies.sh /path/to/robodojo-vr-collection.bundle
./vr.sh build --dry-run
./vr.sh build
./vr.sh doctor
XRBT_SDK_LIBRARY=/path/to/libPXREARobotSDK.so ./host_input/build_host.sh
python3 scripts/deploy_host.py
```

## 操作

在有图形桌面的终端运行。先试操，确认双手位姿、方向和夹爪响应。按住 Grip 跟随手柄相对运动，松开后保持目标，扳机控制夹爪。校准参数见 [config/vr.json](config/vr.json)。

```bash
./vr-teleop.sh start --task stack_bowls --seed 100 --layouts 7
./vr-teleop.sh status
./vr-teleop.sh stop
```

需要采集时单独启动录制会话，执行任务后确认保存。其他命令见[操作说明](docs/VR使用说明.md)和[通信协议](docs/protocol.md)。

```bash
./vr-teleop.sh start --record --task stack_bowls --seed 100 --layouts 7
./vr-teleop.sh save
./vr-teleop.sh saved
```

没有头显时可使用键盘。先将根目录的 `config.json` 中的 `image`、`assets` 调整为本机兼容的采集镜像和资产路径。键盘模式使用独立的采集配置。方括号切换通道，减号和等号点动。加 `--ee` 可改用末端 XYZ 和偏航控制，加 `--record` 可录制。

```bash
python3 robodojo_capture/capture.py --config config.json teleop --task stack_bowls --seed 100 --layouts 7
```

## 录制数据

VR 回合保存在 `output/<run>/episodes/<episode_id>/`。每臂 6 个关节和 1 个夹爪，两臂共 14 维。HDF5 的 `action[t]` 为下一帧实测状态，末帧重复。分析实际下发的目标时读 `debug/commanded_joint_target`，检查手柄输入和 IK 时读 `debug/vr/frames_json`。25 Hz 是仿真时间基准，墙钟速度应查看本次的 `performance.json`。

## 本地测试

在已安装 NumPy、PyTorch、SciPy、PyYAML、OpenCV、h5py 和 Pillow 的 Python 环境执行。两个布局测试需要 `ROBODOJO_ASSETS` 指向含 `Eval_Layout` 的资产目录，缺少布局时会跳过。以下检查不启动真实头显或 Isaac Sim。

```bash
export PYTHONPATH="$PWD/vr:$PWD/host_input:$PWD/bundle/RoboDojo"
python3 -m unittest discover -s host_input/tests -v
python3 -m unittest discover -s tests -v
./vr.sh validate --gates static
```

代码范围与原始许可见 [FILE.md](FILE.md)。
