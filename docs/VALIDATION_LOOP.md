# VR 采集验证 Loop

`scripts/validate_loop.py`（入口 `./vr.sh validate`）把现有单测、mock 联调、录制校验、live 手臂/夹爪检查和长跑采样串成一条分档流水线。目标是两个：改完代码能快速判断有没有破坏既有行为；每次正式采集前能确认这台机器还能稳定跑。

## 分档

| Gate | 是否启动仿真 | 作用 | 通过条件 |
| --- | --- | --- | --- |
| `static` | 否 | 配置、夹爪策略、碰撞策略、粒子清理、文档一致性、git 状态 | 检查项全过；警告不影响退出码 |
| `unit` | 否（容器 CPU） | 宿主机纯逻辑单测 + 仿真镜像内全量单测 | 两边都 `OK` |
| `mock` | 是（headless） | 启动仿真 → mock 输入 → 暂停/恢复/保存/重置/丢弃 → 录制校验 | exercise `passed`，HDF5/JPEG/视频校验通过，日志无禁用签名 |
| `live` | 连接已有仿真 | `check_right_arm.py` + `check_gripper_chatter.py` | 两个检查都返回 `passed` |
| `soak` | 是（headless） | 长时间运行 + 任务/布局切换，采样控制频率、RSS、日志签名 | 无 cook/malloc/PhysX 异常，切换全部完成，无 status 超时（>10s），频率漂移和 RSS 增长在阈值内 |

## 常用命令

改完代码，先跑最快的一档：

```bash
./vr.sh validate --gates static,unit
```

正式采集前，GPU 空闲时跑 mock 端到端（会自己起一个 `vr_loop_*_mock` 容器，跑完自己停）：

```bash
./vr.sh validate --gates static,unit,mock --min-hz 8
```

检查真实遥操的手臂和夹爪（会临时接管 `logs/teleop-input.pid`，结束后恢复真实 input）：

```bash
./vr.sh validate --gates live --take-over-input
```

长跑稳定性（默认 300 秒，建议正式采集前跑 1800 秒）：

```bash
./vr.sh validate --gates soak --soak-duration 1800
```

全量严格模式（任何 skip 都算失败，适合发版前）：

```bash
./vr.sh validate --gates all --strict
```

任务切换压力测试（最容易复现“越用越卡/卡死”；会临时接管真实 input）：

```bash
./vr.sh validate --gates soak --seed 0 --soak-duration 1800 \
  --switch-count 20 --switch-interval 60 --switch-timeout 180 \
  --switch-tasks stack_bowls,align_blocks --take-over-input
```

`soak` 必须完成全部 `--switch-count`，`switch_failures=0`，`status_timeouts=0`，`max_status_gap_s <= 10`。一次任务重建正常会阻塞 status 约 30–60s，切换期间不计入 gap；切换后仍无状态才是卡死。

报告写到 `reports/validate-loop/<run>/REPORT.md` 和 `report.json`。`--run` 可以指定前缀，默认 `vr_loop_<时间戳>`。

`live` 的报告会记录 `gripper_grasp.means_min_mm`（接触时开口）、`gaps_max_mm`（两爪最大分离）、`flips` 和选中的物体。`means_min_mm <= 36` 且 `> 4` 才算夹到物体；`gaps_max_mm <= 8`、`flips <= 1` 才算不抖、不换爪。

## 穿模的边界

静态 gate 只能保证策略：A/B 上 authored solid decomposition 仍是 `convexHull` 会直接失败（锤柄实测缝 12.6mm）；mock/soak 只能证明日志里有 `cavity_sdf`、没有 decomposition cook。`scene_stability_warning` 表示 VR settle 保留了仍在轻微移动的物体（例如棒球棒滚动 2mm），任务可以继续加载；记录这个计数，不要据此宣称场景稳定。**没有任何自动断言能证明“没有穿模”**。每次改碰撞相关代码后，除了跑 mock/live，还要看 `output/scene-report/<task>.png` 和一次实际抓取；报告里要写明这是目视检查，不是测试结论。

## 安全边界

- `mock`/`soak` 发现任何 `rdvr-dev-*` 或 `rdcapture-*` 容器就直接 skip，不会抢占 GPU，也不会停止别人的会话。
- `mock`/`soak` 发现 `logs/teleop-input.pid` 指向真实 bridge 时默认 skip；只有 `--take-over-input` 才会停掉它，结束后恢复并写回 pid。
- 只停止自己创建的 `rdvr-dev-<run>` 容器；不使用 `pkill`。
- `live` 默认不动真实 input；只有显式 `--take-over-input` 才会读 `logs/teleop-input.pid`，核对 `/proc/<pid>/cmdline` 里确实是 `robodojo_vr_input`，发 SIGTERM，检查结束后重新启动真实 input 并写回 pid。
- `live` 检查期间同一时刻只发一个 operator 命令；仿真正在 reset 时不要并发轮询。
- 检查失败不会自动重启或改写正在采集的会话。

## 阈值和机器差异

- `--min-hz` 默认 0（只记录不判定）。headless CPU 物理通常 15–20Hz，GUI 录制会低很多；按机器和任务设阈值，不要三台共用一个数。
- `--max-rss-growth-mb` 默认 4096。冷启动的准备阶段会一次性涨到十几 GB，之后应基本持平；如果 `rss_peak - rss_start` 超过阈值，先看是不是准备阶段，再判断泄漏。
- `--max-drift-fraction` 默认 0.2，即长跑最后 10% 的平均频率相对最初 10% 下降不超过 20%。
- `static` 在 C 上会把 `collision_cook.py` 记为警告而不是失败；A/B 上出现运行时 decomposition cook 会直接失败。
- `unit` 在 C 上目前有 4 个既有失败（`ClutchMapping.reset` 的 `armed=True` 与旧测试冲突、`buttons` 返回 `return_home_right` 与旧测试冲突）。修测试或改行为前，这条 gate 在 C 上不会全绿。

## 读报告

`REPORT.md` 顶部是 gate 表和每个 gate 的指标。常见失败：

| 现象 | 先看 |
| --- | --- |
| `static` 失败 | 配置键、`grip_pair` 预载、碰撞策略、`clear_particle_attributes`、文档 200ms |
| `unit` 失败 | 具体 `FAIL:`/`ERROR:`；宿主机缺 torch/h5py 时看容器结果 |
| `mock` 失败 `recording validation failed` | `output/<run>/validation.json`，先查 HDF5 帧数、JPEG、三路视频 |
| `mock` 失败 `ConvexDecompositionTask` | 任务重载时又做了 decomposition cook，回退碰撞策略 |
| `mock` 失败 `no collision policy log lines` | 物体没有 spawn，或 `keep_cavity` 没执行 |
| `live` 失败 `right arm joint left one turn` | 关节读数/命令越界，按 AGENTS.md 的 494846 rad 流程排查 |
| `live` 失败 `jaws swapped` / `sprang apart` | `grip_pair` 的成对闭合或预载被改坏 |
| `soak` 失败频率漂移 | 看 `performance.json` 的 `stage_p95_ms`，先分清物理、渲染、GUI |

## 扩展

任务矩阵目前是一条命令一个任务。要覆盖多个任务，重复执行并换 `--task/--seed/--layouts`，或在外层用 shell 循环；每次用新的 `--run`，报告目录会自动分开。mock gate 一次只跑一个任务，避免一个失败掩盖另一个。
