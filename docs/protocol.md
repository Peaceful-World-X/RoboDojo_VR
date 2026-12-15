# 仿真接收协议 v1

沿用宿主机阶段一的 TCP UTF-8 JSON Lines（64KiB 上限、有限数值、米、wxyz）。
开发版宿主机地址 `127.0.0.1:60063` 映射到容器 60062。SDK 接收时钟与容器使用同一 Linux 主机单调时钟；
设备 source_time_ns 未校准，不能直接与主机时间相减。

输入 hello/capabilities/input/heartbeat 字段见 `host_input/README.md`。
本接收器能力响应 `mode=simulation`；`ack.status=validated_and_queued`，`applied_sequence=null`。
只有仿真主线程成功完成 take_action 后，state 才更新 applied_sequence 与 robot_actions_executed。
心跳不更新姿态新鲜度。800ms 过期、断连、非法输入或追踪无效使仿真暂停；新连接不能自动恢复。

每个回合有独立 UUID。旧回合消息与非递增帧被拒绝；SDK 连接代次变化触发暂停。
仅保留最新有效输入，控制周期不排队重放全部手姿。重置时切换回合并重建环境，重新握手与离合。

本机操作客户端首先发送：

```json
{"version":1,"type":"operator_hello"}
```

接到 capabilities 的当前 episode_id 后发送命令：

```json
{"version":1,"type":"command","episode_id":"当前UUID","request_id":"请求UUID","command":"save","human_accept":true}
```

command 为 status/resume/pause/save/discard/reset/next/quit。save 必須指定 human_accept 布尔值。
operator 命令在有界队列中交给主线程，完成后返回 command_result：

```json
{"version":1,"type":"command_result","episode_id":"当前UUID","request_id":"请求UUID","ok":true,"saved":true,"frames":153,"directory":"/output/run/episodes/UUID","official_success":false,"official_score":0.0}
```

save 只有三个视频、HDF5、元数据提交并索引完成才返回 saved=true。
失败返回 ok=false、saved=false、reason 与 recoverable_directory。此时暂停并等待重试或丢弃。
success/score 始终来自官方任务，人工接受不覆盖官方失败。

手柄操作通过接收帧按下沿和400ms双击检测产生相同的主线程命令；连接／回合变化时清空按钮历史，
按住的按钮不在重连后重新触发。其完成结果在 state.last_command_result 与 GUI 面板显示。
输入程序的收包计数和实际应用步数分别统计，不能把 ack 当成机器人已执行。

接收器在独立 Python 进程运行，不导入 Isaac。主线程从有锁的共享内存读取最新帧，
命令和结果经过有界本机 IPC；不会排队重放姿态。接收进程退出、IPC 失效或进程超过 200ms 未响应也触发暂停。
input_fault 保留最近一次锁存故障的原因，恢复后的有效帧不会抹去它；是否可步进仍由当前位姿新鲜度、
连接代次和人工恢复状态共同决定。
