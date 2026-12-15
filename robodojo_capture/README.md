# RoboDojo Capture：4090 仿真部署与数据处理包

下文保留早期采集工具的使用说明。双臂键盘控制见 [gui_teleop.py](gui_teleop.py)，VR 控制和当前启动参数见[项目首页](../README.md)。

早期功能包括官方源码可迁移打包、资产重定位、单环境保持/回放采集、原始数据校验、官方兼容 LeRobot v2.1 转换。**不是已完成的 VR 遥操程序，也不是已验证可直接加载的 Docker 镜像。** 仿真镜像配方需在目标 RTX 主机或合适构建机执行 build；GUI/头显、全部任务运行和实时性能仍需目标机验收。

## 交付目录

- `bundle.py`：源码stage、42/54/6300场景索引、SHA256校验与tar.gz。
- `capture.py`：主机端配置、doctor、构建、单环境采集启动；Python **3.10+**。
- `Dockerfile.sim`、`requirements-sim.txt`、`constraints-sim.txt`：Isaac 5.1 / Python 3.11 / CUDA 12.8 的构建配方。约束不是全部依赖lock，未验证完整冷构建。
- `runtime_assets.py`：只复制机器人资产到容器可写层，其余资产只读引用；修复x5/franka规划路径，不修改源资产。
- `runtime_launch.py`、`sim_collect.py`：无旧工作站fallback的运行入口，复用官方任务设置、奖励、相机和录制器。
- `data_tools.py`：inspect、validate/select、convert、check-loader。
- `requirements-data.txt`：与Isaac隔离的数据处理环境。

## 1. 准备可迁移源码与资产

在有当前源码的机器上：

```bash
python3.11 robodojo_capture/bundle.py stage \
  --source /path/to/RoboDojo --output ./bundle \
  --assets-mode external --max-copy-bytes 2000000000
python3.11 robodojo_capture/bundle.py verify --bundle ./bundle
python3.11 robodojo_capture/bundle.py archive --bundle ./bundle --output ./robodojo-source.tar.gz
```

stage不会包含权重、历史录制、开发虚拟环境或凭据；会拒绝未知外部链接。`external`不复制资产，不把旧机器Assets链接带到目标机器。目标机必须另行放置完整真实Assets目录，包含Robots/Object/Material/布局等；不要只传软链接。可用 `stage --assets-mode copy --max-copy-bytes <明确上限>` 制作包含资产的新包，复制前先用相同命令加 `--dry-run` 检查空间。

完整资产很大，本轮没有自动复制或上传。源码包不是完全离线包：Isaac运行时、Python依赖、外部USD资源需要构建/首次使用下载。若需要离线部署，应在有网RTX环境完成运行资源预热、镜像 `docker save` 和资产校验后再迁移，不能把扩展缓存当作所有资产齐全。

```bash
python3.11 robodojo_capture/bundle.py inventory \
  --source ./bundle/RoboDojo --assets /path/to/Assets \
  --format csv --output ./scenes.csv
```

当前官方口径：42逻辑任务、54可运行配置、seed0/1/2、6300场景；泛化任务每seed是base25+random25。inventory按SeedManager排序枚举，输出ID与文件名后缀分开。静态数量检查不表示全场景加载成功。

## 2. 目标4090主机

建议Linux x86_64、RTX4090 24GB、32GB及以上内存（实际任务峰值需测）、足够资产/缓存/数据磁盘、Docker与NVIDIA Container Toolkit。驱动应满足Isaac Sim 5.1当前官方要求；官方5.1文档列出的Linux测试版本为580.65.06，部署前再次核对。

将源码bundle、`robodojo_capture/`工具和Assets放在本地盘。不要运行原工作站的固定容器/共享盘路径脚本。

```bash
cp robodojo_capture/config.example.json robodojo_capture/config.json
```

编辑配置：`bundle`指stage目录；`assets`指完整Assets目录；`output/cache`为本地可写目录；单卡 `gpu=0`。相对路径按config文件所在目录解析。确认接受NVIDIA Isaac Sim使用条款后将 `accept_eula` 改为true；默认不替用户开启遥测/隐私同意。

```bash
python3.11 robodojo_capture/capture.py --config robodojo_capture/config.json build --dry-run
python3.11 robodojo_capture/capture.py --config robodojo_capture/config.json build
python3.11 robodojo_capture/capture.py --config robodojo_capture/config.json doctor
```

build把工具副本放到bundle构建上下文，拒绝覆盖不一致内容。首次构建很大、需要网络；配方中对vendored IsaacLab的starlette元数据有显式兼容调整，目前未做完整构建验收。若pip冲突或缺资源应按错误处理，不使用 `--no-deps` 隐藏依赖问题。

固定容器路径：`/workspace/RoboDojo`、`/assets`只读源资产、`/output`、`/opt/capture`工具。运行时在仓库Assets位置建立独立视图，修改的是容器内机器人配置。源仓库不在运行时以可写卷挂载。

## 3. 无VR的完整采集冒烟

```bash
python3.11 robodojo_capture/capture.py --config robodojo_capture/config.json collect \
  --task stack_bowls --seed 0 --layouts 0 --run smoke_001 \
  --purpose diagnostic --max-frames 100 --mode headless --no-planner
```

默认保持机器人当前位置，**不会自动完成任务**；预期任务失败但产生可用诊断录制。`--max-frames`是动作步上限，终帧可能使T=上限+1。任意布局选择用SeedManager ID，不假定等于文件后缀。运行目录必须新建，已有目录拒绝覆盖。

- `--mode gui`：X11窗口模式，需主机DISPLAY和有效XAUTHORITY；不使用全局 `xhost +`。尚未做GUI验证，不提供VR双目/视频网络服务。
- `--replay /path/to/trajectory.npy`：使用(T,14)绝对关节/归一夹爪轨迹，按25Hz仿真时间回放；也接受npz。
- 普通双臂hold/replay可 `--no-planner`。含辅助Franka任务不可禁用planner，否则辅助任务逻辑会缺失。
- 官方seed0/1/2的采集默认diagnostic。`purpose=training`要求事先准备独立seed>=100；不会修改官方布局或擅自把评测记录加入训练集。
- 目前没有人工录制按钮、VR输入、自动断线保存或暂停恢复；这版入口用于验证部署和数据链路。

输出包括：`config.json`、`resolved_config.json`、布局快照和哈希、`collection.json`、`meta.jsonl`、HDF5和三路MP4。输出视频在该run内 `eval_result/...`。启动日志在输出目录的 `<run>.log`。若Isaac静默exit0但无meta，主机入口会返回错误。

## 4. 数据检查与筛选

建立单独Python3.11环境，不在Isaac内安装LeRobot：

```bash
python3.11 -m venv .venv-data
.venv-data/bin/pip install -r robodojo_capture/requirements-data.txt
.venv-data/bin/python robodojo_capture/data_tools.py inspect output/smoke_001
.venv-data/bin/python robodojo_capture/data_tools.py validate output/smoke_001 \
  --selection all --output audit/smoke_001
```

筛选方式：

- `all`：保存格式有效的成功/失败诊断，不代表可作成功示范。
- `task-success`（默认）：格式有效且meta明确任务成功。
- `strict`：还要求同一run的experiment.json中该布局有 `physical_pass=true`；没有证据则不接受。**不把叠碗的物理门硬套到其他任务**，普通采集需要以后补任务对应质量验收。

校验包括：14维state/action、有限值、action下一状态对齐及末帧重复、三路JPEG逐帧解码、640×480、指令、25FPS元数据和文件SHA256。所有回合都输出结果；损坏/过短回合记录原因并使validate返回非0，但不会阻止其他回合被检查。`accepted.jsonl`是后续转换输入，原文件不改。

## 5. LeRobot导出与读取

```bash
.venv-data/bin/python robodojo_capture/data_tools.py convert \
  --repo bundle/RoboDojo --manifest audit/run/accepted.jsonl \
  --output datasets/robodojo_capture_v1
.venv-data/bin/python robodojo_capture/data_tools.py check-loader datasets/robodojo_capture_v1
```

复用 `XPolicyLab/scripts/transform_lerobot_v21_format.py`，固定LeRobot0.3.2生成v2.1结构，25FPS、float32 state/action14维；head→cam_high，加左右腕。导出schema对齐当前官方v2.1：只有三路相机，不再写入converter兼容的全黑占位cam_wrist；state/action的names使用官方`left_joint_0..6`/`right_joint_0..6`。视频、Parquet、meta与source_manifest一并保存。

action仍为 `state[t+1]`、终帧重复，不能当原始VR/关节命令；debug命令单独保留。check-loader逐回合首中末验证 `(50,14)`动作块、14维状态、三路图像和指令，使用真实 `lerobot.datasets.LeRobotDataset`，不是giga训练wrapper。训练侧若用其他wrapper仍应另验收。

同一输出目录不允许重建；转换失败保留半成品用于诊断，换新目录重试。转换不自动训练、不自动混合评测数据、不发布到云端。
