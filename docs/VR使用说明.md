# RoboDojo VR 遥操使用说明

本说明适用于双 X5 机械臂的 RoboDojo 独立 VR 开发版。日常试操使用不录制的连续预览；采集数据时使用正常录制模式。开发版复用原仿真的资产，拥有独立的代码、镜像、输入端口、输出和缓存。

## 主机和目录

下面的命令都在所选主机的开发版目录执行。图形桌面重新登录后，DISPLAY 和 XAUTHORITY 可能变化；可在该主机的桌面终端执行 `printenv DISPLAY XAUTHORITY` 核对。密码不写入文档。

原仿真与开发版共用 GPU，应错峰运行。开发入口发现其他仿真或 GPU 计算进程时会拒绝启动；ToDesk 的固定路径编码进程允许共存。

## 启动连续试操

推荐使用一键入口启动完整的真实头显试操流程：

```bash
./vr-teleop.sh start
```

它会按顺序检查并启动 PC-Service、GUI 仿真和 `input --source real`，等待场景就绪及真实头显两手有效后自动 Resume。默认使用 `stack_bowls`、seed 100、layout 7、连续预览不录制；每次会自动生成未使用的 `vr_trial_YYYYMMDD_HHMMSS` run 名。常用选项：

```bash
./vr-teleop.sh start --task stack_bowls --seed 100 --layouts 0,1,7
./vr-teleop.sh start --record --task stack_bowls --seed 100 --layouts 0,1,7
./vr-teleop.sh status
./vr-teleop.sh pause             # 也支持 resume/save/discard/next/reset/quit
./vr-teleop.sh stop              # 顺序停止仿真、input 和本脚本启动的 PC-Service
```

`./vr-teleop.sh monitor 10` 仅用于在 input 尚未启动时检查真实 SDK；真实 monitor 和 input 不能并行运行。遇到主线程冻结时，`stop` 会在 control quit 无响应后强制停止开发仿真容器。

如果需要区分渲染/显示问题与头显链路，可以只启动仿真，不启动 PC-Service 或 input：

```bash
# 无头 GPU 基线，不使用 X11
./vr.sh sim --headless --task stack_bowls --seed 100 --layouts 7 \
  --run vr_diag_headless_001 --benchmark --no-record --seconds 180

# GUI 基线；SSH 启动时使用本机 DISPLAY 和 XAUTHORITY
DISPLAY=:0 XAUTHORITY="$HOME/.Xauthority" \
  ./vr.sh sim --task stack_bowls --seed 100 --layouts 7 \
  --run vr_diag_gui_001 --benchmark --no-record --seconds 180
```

以上诊断回合不连接头显、不执行遥操，日志中的 `input_connected=false` 是预期结果。

### GUI 录制冻结诊断

在已登录且授权有效的桌面上，用 `--diagnostics` 开启探针（不传 `--headless`、`--no-record`）：

```bash
DISPLAY=:0 XAUTHORITY="$HOME/.Xauthority" \
  ./vr.sh sim --task stack_bowls --seed 100 --layouts 0 \
  --run gui_record_probe_001 --purpose diagnostic --diagnostics --seconds 900

# 另一个终端：仅采集资源/冻结证据，不启动或停止仿真
python3 scripts/watch_run.py --container rdvr-dev-gui_record_probe_001 \
  --run-dir output/gui_record_probe_001 --report-dir reports/gui_record_probe_001
```

每次换未使用的 run 名。探针写入 `output/<run>/diagnostics/`：`stages.jsonl` 记录渲染、相机读回、动作、编码、保存、重置与清理阶段；`heartbeat.json` 记录主线程进度及队列长度；`threads.log` 在调用长时间不返回时输出全部 Python 线程栈。普通调用默认 30 秒，初始化和重置允许更长时间。探针不自动恢复或终止仿真。阶段日志约每秒 fsync，重要操作边界立即同步；整机硬锁死时只能保证已经落盘的部分，不能保证生成最后的线程栈。

宿主监控另记主机可用内存、swap、内存压力、容器 cgroup 的 OOM 计数与 GPU 状态；外部命令均有限时。若主线程停止更新，额外保存可读取的线程等待位置和内核日志。`memory.current` 是容器内存计费值，不能当作进程 RSS。探针默认关闭，启用后会增加诊断 I/O，性能数据应注明此条件。临时虚拟显示可验证 GUI 窗口和录制，但不覆盖物理显示、桌面合成器或 ToDesk 链路。

头显使用现有 XR 应用连接所选仿真主机的 PC-Service。头显所填的是它能访问到的主机网络地址；`127.0.0.1` 只用于主机内部通信。换网后执行 `hostname -I` 核对地址，不能照搬另一台主机的地址。

### 启动服务并检查头显

终端一，先进入开发版目录，启动 PC-Service：

```bash
./vr.sh service
```

PC-Service 启动后保持该终端打开。已在运行的服务需要与部署配置匹配。

PC-Service 的本机 SDK 接口是 `127.0.0.1:60061`，真实 SDK 只允许一个订阅者。真实 monitor、input 和旧遥操程序不能同时订阅。

`./vr-teleop.sh status` 中“转发连接”表示 input 程序是否连到了仿真接收端；“设备连接”才表示当前 SDK 帧报告头显设备在线。两者都正常且左右手 `valid=true` 才能安全 Resume。
终端二检查头显输入：

```bash
./vr.sh monitor --source real --duration 10
```

检查日志中 `source=real`、`connected=true`、左右手 `valid=true`，`sequence` 持续增加，`sdk_hz` 大于零，`frame_age_ms` 小于 200。检查结束后再启动 input；不要同时保留真实 monitor。追踪质量未提供时显示 unknown，不代表已确认追踪质量良好。

### 启动仿真窗口

在已登录的图形桌面终端执行：

```bash
./vr.sh sim --task stack_bowls --seed 100 --layouts 7 \
  --run vr_trial_001 --benchmark --no-record
```

每次启动换一个未使用的 `--run` 名称。场景初始化需等待，不要在准备过程中重复启动。

从 SSH 启动时请按桌面会话的实际环境设置显示变量。

```bash
DISPLAY=:0 XAUTHORITY="$HOME/.Xauthority" \
  ./vr.sh sim --task stack_bowls --seed 100 --layouts 7 \
  --run vr_trial_002 --benchmark --no-record
```

通过 ToDesk 查看该主机的 **Head Camera** 窗口。连续试操窗口显示 `PREVIEW - NOT RECORDING`，不累积录制帧，也不能保存录制回合。`--benchmark` 用于 diagnostic，关闭任务步数上限；与 `--no-record` 同用时，官方任务成功只显示提示，仍可继续遥操。明确环境失败和输入故障仍会停止。

### 启动输入并继续回合

终端三执行：

```bash
./vr.sh input --source real
```

输入转发连接本机 `127.0.0.1:60063`。接收端尚未启动时会持续监视设备并重连。
`./vr.sh input` 优先加载项目中的 `host_input`，修改 Python 代码后重启输入进程即可。
`./vr-teleop.sh start` 最终也是调用这条命令，所以用它启动即可。

场景准备完成后默认暂停。先确认两手有效，再点击 Resume、按左菜单键或执行：

```bash
./vr.sh control resume
```

恢复后，先松开两手 grip，再分别按住，建立新的跟随参考。只有按住 grip 的对应机械臂才跟随手柄。

## 手柄操作

grip 是握把键，控制机械臂是否跟随；trigger 是食指扳机，控制夹爪。松开 grip 时机械臂保持目标，手柄可以换一个更舒服的位置，再握住继续。

| 操作 | VR 手柄 | 键盘或命令 |
|---|---|---|
| 暂停或继续 | 左菜单键 | P 暂停、Space 继续；`./vr.sh control pause` 或 `resume` |
| 保存录制回合 | A 双击 | S；`./vr.sh control save` |
| 丢弃录制回合 | B 双击 | D；`./vr.sh control discard` |
| 下一个布局 | X 双击 | N；`./vr.sh control next` |
| 重置当前布局 | Y 双击 | R；`./vr.sh control reset` |
| 查看状态 | 窗口面板 | `./vr.sh control status` |
| 退出开发仿真 | 窗口面板 | Esc；`./vr.sh control quit` |

双击间隔不超过 400ms。键盘操作需要对应窗口取得焦点。要切换多个布局，启动时指定例如 `--layouts 0,1,7`。

trigger 从 0 到 1 对应夹爪由打开到关闭。左右臂分别响应各自的 grip 和 trigger。

碰到关节限位或不可达位置时，窗口显示 Boundary：对应臂会保持或尝试附近可达方向。**保持 grip，可直接后退或侧移**，不用点击 Resume，也不用松开重握。另一臂和夹爪继续工作；部分方向仍可能没有可行解。

原始手柄追踪发生大跳变时，仅对应臂保持，需松开再握 grip。输入断流超过 800ms、手柄无效或设备连接变化会暂停整个回合；恢复有效输入后需要人工继续，再松开并重新握 grip。

## 录制和保存

采集时启动正常录制模式，去掉连续预览的两个参数：

```bash
./vr.sh sim --task stack_bowls --seed 100 --layouts 0,1,7 \
  --run vr_record_001 --purpose training
```

在 SSH 下仍需使用本主机的 DISPLAY 和 XAUTHORITY。真实输入程序保持运行即可；新回合会重新握手，不补发历史姿态。

正常录制保留原任务步数限制，在官方成功、超时或录制达到 3000 帧时停止，等待处理。已有非空回合必须先保存或丢弃，才能重置或切换。

```bash
./vr.sh control pause
./vr.sh control save
# 或丢弃当前回合：./vr.sh control discard
./vr.sh control reset
```

等待保存命令返回 `saved=true`；仅点击保存按钮还不能确认写盘完成。保存完成后仍需重置或切换，再继续并重新建立 grip 参考。`save --reject` 保存人工拒绝标签，官方成功标签保持原值。

数据保存在开发版目录的 `output/<run>/`：

| 路径 | 内容 |
|---|---|
| `episodes/<episode_id>/` | 已提交的 HDF5、三路视频和 metadata.json |
| `meta.jsonl` | 已确认提交的回合索引 |
| `.pending/<episode_id>/` | 尚未完成或保存失败的事务 |
| `discarded/` | 丢弃记录 |
| `interrupted.jsonl` | 中断记录，不计为正常提交 |
| `performance.json`、`timings.json` | 本次运行的频率和耗时 |

录制模式使用有界异步写盘：三路视频由单独 writer 线程写入，队列达到 `recording_queue_frames` 会暂停并提示人工继续，不静默丢帧。保存命令返回 `saved=true` 后才算提交完成；如果保存校验失败，保留 `.pending/<episode_id>/` 供排查，不要把它当作已保存数据。Headless 诊断不需要图形桌面；GUI 仿真必须先确认当前登录会话的 `DISPLAY`/`XAUTHORITY` 可用，不能只照搬旧会话路径。
## 当前参数和修改方法

参数文件为开发版的 `config/vr.json`。修改后重启开发仿真生效；只改参数无需重新构建镜像，改仿真 Python 源码需执行 `./vr.sh build`。

| 参数 | 当前值 | 含义 |
|---|---|---|
| `joint_speed_rad_s` | 2.0 | 按仿真时间的关节限速，每个 40ms 动作最多 0.08rad |
| `joint_filter_tau_s` | 0.0 | 额外关节低通滤波关闭，原仿真的动作插值仍保留 |
| `translation_scale` | 0.7 | 手柄位移比例 |
| `rotation_scale` | 0.55 | 相邻手柄姿态增量的跟随比例 |
| `clutch_press`、`clutch_release` | 0.75、0.25 | grip 按下和释放阈值 |
| `control_hz` | 25 | 目标控制频率和仿真时间基准 |
| `max_tcp_step_m`、`max_tcp_step_rad` | 0.04、0.35 | 单次目标平移和旋转步长 |
| `max_solution_jump_rad` | 0.6 | IK 解的连续性检查 |
| `max_input_jump_m`、`max_input_jump_rad` | 0.25、1.2 | 处理帧间手柄追踪跳变阈值 |
| `contact_follow`、`contact_lag_m` | true、0.008 | 实测 TCP 停住而目标继续前进时，按实测位姿跟随，避免把目标压进物体 |
| `enable_ccd` | false | 全局连续碰撞关闭；手指 `link7/link8` 仍由 `gripper_hold` 单独开启 |
| `render_profile`、`antialiasing_mode` | balanced、DLAA | 当前渲染预设和抗锯齿 |
| `preview_resolution` | 960×720 | 不录制预览分辨率；录制相机为 640×480 |
| `sim_device`、`use_fabric` | cpu、false | 当前状态读取路径；IK 和图像渲染仍用 GPU |

关节限速按整个关节变化向量同比例缩放，保留运动方向；关节范围、自身碰撞和 IK 连续性检查仍生效。坐标标定配置仍标为 `unverified-hardware`，首次在另一台主机使用时应检查左右臂和各方向对应关系。

25 Hz 为仿真时间基准。用 `control status` 的 `timing.wall_control_hz` 查看实际控制频率。

## 常见问题

| 现象 | 检查和处理 |
|---|---|
| 手柄连接但机械臂不动 | 检查 `control status` 是否为 running、两手是否有效；恢复后先释放 grip，再握住。看 Head Camera 窗口。 |
| 到边界后某个方向不动 | 保持 grip，向后或侧向移动。Boundary 只限制对应臂；该目标方向可能不可达。 |
| `input_stale_or_invalid` | 查看 input 日志的 `sequence`、`sdk_hz` 和 `frame_age_ms`；确认头显应用和网络连接。恢复新帧后 Resume 并重新握 grip。 |
| connected 为 true，但序号长期不变 | SDK 接收流可能停止。先暂停仿真，Ctrl+C 结束当前 input，再启动同一个 `input --source real`；不要再开第二个订阅者。恢复新帧后人工继续。 |
| `input_connection_changed` | 输入程序或设备发生重连。确认两手有效后 Resume，松开并重新握 grip。 |
| `ended` 或任务结束提示 | 正常录制需保存或丢弃再重置。连续试操确认使用 `--benchmark --no-record`；明确环境失败仍需重置。 |
| 显示相关错误、窗口没出现 | 核对图形桌面已登录，以及当前 DISPLAY、XAUTHORITY。使用 `./vr.sh doctor` 查看主机情况。 |
| GPU 被占用、拒绝启动 | 用 `docker ps` 和 `nvidia-smi` 确认占用者，结束自己不再使用的仿真后重试。 |
| 画质或延迟不满意 | 默认 balanced 加 DLAA；`--render-profile quality` 可使用质量预设，但性能和录制图像分布会变化。查看本次 timing，不只看 SDK 频率。 |
| `control` 提示连接被拒绝 | 仿真尚未准备完成或已退出，查看启动终端及 `output/<run>.log`。 |

## 无头显检查

只检查模拟输入和协议，可执行：

```bash
./vr.sh monitor --source mock --duration 5
```

改完代码或正式采集前，建议先跑分档验证：

```bash
./vr.sh validate --gates static,unit          # 最快，不启动仿真
./vr.sh validate --gates static,unit,mock     # headless 端到端 + 录制校验
./vr.sh validate --gates live --take-over-input   # 真实遥操手臂/夹爪检查
./vr.sh validate --gates soak --soak-duration 1800  # 长跑稳定性
```

`mock`/`soak` 只在没有其他 `rdvr-dev-*` 容器时启动，并只停止自己启动的容器；`live` 默认不动真实 input。报告写到 `reports/validate-loop/<run>/`。完整说明见 [验证 Loop](VALIDATION_LOOP.md)。

需要验证完整运动、暂停、保存和重置时，先启动专用诊断录制回合，再运行：

```bash
# 终端一；SSH 启动 GUI 时加上本主机的显示变量
./vr.sh sim --task stack_bowls --seed 100 --layouts 0 \
  --run synthetic_check_001 --benchmark

# 终端二；此时不运行真实 input
python3 scripts/exercise.py --duration 12 --report reports/synthetic_check_001.json
```

exercise 会控制该专用回合并在完成后退出。日志和数据明确标为 mock；这类结果仅验证输入和仿真链路，不代表真实头显、任务质量或录制实时性通过。

## 退出和再次启动

录制回合先保存或丢弃，再执行 `./vr.sh control quit`。连续预览可直接 quit。随后在 input 终端按 Ctrl+C；自己启动的 PC-Service 可在服务终端按 Ctrl+C。b 复用的既有服务由原程序管理，quit 不会停止它。

开发版没有开机自启动。下一次按服务、仿真、输入的顺序启动，使用新的 run 名称，再 Resume 并重新建立 grip 参考。原仿真仍可使用原目录的入口。
