# RoboDojo 宿主机 VR 输入（阶段一）

本目录是独立开发版复用的阶段一源码快照。开发版的运行步骤与私有目录以顶层 `README.md` 为准；
下面保留阶段一的构建说明与协议定义，供追溯和重新构建。

这个组件独立运行 PC-Service、读取 XR SDK、转发手柄输入，并提供 mock 接收器。
它不导入 Isaac/ROS/Placo，不执行机器人动作，也不修改仿真容器。

## 4090 上运行

部署目录：`$PWD/host-runtime`。在不同终端启动：

```bash
# 终端 1：真实头显接入服务
$PWD/host-runtime/vr_host.sh service

# 终端 2：观察真实手柄（与 bridge 二选一）
$PWD/host-runtime/vr_host.sh monitor

# 或：独立接收器与转发程序
# 终端 2
$PWD/host-runtime/vr_host.sh mock --capture $PWD/host-runtime/logs/inputs.jsonl
# 终端 3
$PWD/host-runtime/vr_host.sh bridge
```

没有头显时，显式使用 `bridge --source mock` 或 `monitor --source mock`。
模拟输入在日志与每个包中都标记为 `source=mock`。`Ctrl+C`/SIGTERM 有序退出；不配置开机自启动。
SDK 追踪订阅为单客户端，真实 `monitor` 与真实 `bridge` 不要同时运行。
头显需通过现有 XR 应用连接这台 4090 的 PC-Service；未连接时界面如实显示 disconnected。

`config.json` 配置 source/host/port/duration，命令行覆盖配置。
`mock --reset-every 5` 每五秒切换模拟回合，验证旧数据隔离。
接入仿真时请从项目根目录运行 `./vr.sh input --source real`，使用宿主端口 60063。

## 协议 v1

UTF-8 JSON Lines，每条不超过 64 KiB，所有数字有限。连接开启 `TCP_NODELAY`。

1. 客户端发送 `hello`：version=1、stream_id、source=real/mock、position_unit=m、quaternion_order=wxyz、pose_frame=vr_tracking_origin。
2. 接收端返回 `capabilities`：episode_id、mode、position_unit、quaternion_order。
3. 客户端发送新的 `input` 和独立的 `heartbeat`。
4. 接收端返回 `ack`/`error`/`state`；回合重置再次发送 `capabilities`。

input 包含 stream_id、episode_id、device_id、connection_generation、sequence、source_time_ns、received_monotonic_ns、sent_monotonic_ns、connected、stale、left/right。
每只手包含 pose=`[x,y,z,qw,qx,qy,qz]`（或无效时 null）、pose_valid、valid、tracking_valid（bool/null）、grip、trigger、axis、buttons。
buttons 为 menu/axis_click/primary/secondary；对应原 SDK 左手 X/Y、右手 A/B。

`source_time_ns` 是设备原始时钟，不与主机时钟直接相减。
`received_monotonic_ns` 只在 SDK 接到设备数据时更新；重复轮询、心跳、TCP 重连均不更新它。
800ms 未更新即 stale。接收和发送时间来自同一宿主机的单调时钟，协议当前按同主机部署设计。
pose_valid 表示数值和位姿格式有效；tracking_valid=null 表示设备没有提供可靠追踪标志，不代表追踪成功。

mock 的 ack 仅为 `result=validated_only`，始终 `applied_sequence=null`、`robot_actions_executed=0`。
格式正确但某只手 valid=false 的包可接收用于诊断，不能据此驱动该手。
重连和回合重置不补发缓存帧。输入进程重启产生新的 stream_id。

## 构建与部署

Ubuntu 24.04 amd64 已验证构建依赖：

```bash
sudo apt-get install --no-install-recommends build-essential cmake ninja-build \
  qt6-base-dev libgrpc++-dev protobuf-compiler-grpc libprotobuf-dev \
  nlohmann-json3-dev pkg-config
```

在 VR 专属目录安装 amd64 Miniconda，创建 Python 3.12 环境。部署使用的安装器为
`Miniconda3-py313_25.9.1-3-Linux-x86_64.sh`，来自 `https://repo.anaconda.com/miniconda/`；base Python 与输入环境版本不同。

```bash
VR_ROOT=$PWD/host-runtime
bash Miniconda3-py313_25.9.1-3-Linux-x86_64.sh -b -p "$VR_ROOT/miniconda3"
"$VR_ROOT/miniconda3/bin/conda" create -y -p "$VR_ROOT/envs/xrbt-input" \
  --override-channels -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge \
  python=3.12 pip 'setuptools<80' wheel pybind11
```

从源码构建，不依赖旧脚本中的固定 Qt 路径和不同版本的静态 gRPC 库：

```bash
VR_HOST_ROOT=$PWD/host-runtime \
XRBT_PC_SERVICE_SOURCE=/path/to/XRoboToolkit-PC-Service/RoboticsService \
bash host_input/build_host.sh
```

PC-Service 直接编译当前仓库的业务、TCP 设备连接和 gRPC 源码；使用系统 Qt6/gRPC/protobuf，生成文件只写入独立 build 目录。
SDK 使用按架构验证过的原生库，链接与打包选择同一文件。原 SDK getter 和 init/close 接口保留。
新快照增加 frame_sequence、received_monotonic_ns、pose_valid、tracking_valid。

## 测试

```bash
PYTHONPATH=host_input python3 -m unittest discover -s host_input/tests -v
```

SDK 原生位姿解析测试随 CMake 构建，构建后运行 `ctest --test-dir <SDK构建目录> --output-on-failure`。
自动测试覆盖异常位姿、四元数顺序、错架构库、TCP 分包、重复快照、断流、重连、回合切换和退出清理。

构建产物、环境清单、原生测试与部署验证日志保存在宿主机 `artifacts/`、`logs/`。
mock 链路测试不代表真实头显验证，也不代表仿真控制或三路录制的实时性验收。

部署后可以重复执行整套宿主机检查（先停止已有的宿主机 VR 服务）：

```bash
$PWD/host-runtime/envs/xrbt-input/bin/python \
  host_input/verify_host.py \
  $PWD/host-runtime
```

检查会临时启动 PC-Service 与 mock 接收器，结束后关闭自己启动的进程。
额外的合成 gRPC fixture 测试真实原生 SDK 的接收时间、重复快照、失追标志和连接代次；它不是硬件验证。
结果写入 `artifacts/host_verification.json`，各项详细日志写入 `logs/`。

## Dev runtime source

`./vr.sh input` (and therefore `./vr-teleop.sh start`) puts `host_input` ahead of `host-env/lib/python3.12/site-packages` on `PYTHONPATH`. The source in `host_input/robodojo_vr_input` is the runtime; the installed copy is a stale fallback. Do not edit the site-packages copy.
