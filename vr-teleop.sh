#!/usr/bin/env bash
# VR 遥操一键脚本：把 PC-Service、仿真、输入转发整合到一条命令。
# 用法：
#   ./vr-teleop.sh                 # 一键启动连续试操（不录制），场景就绪且双手有效后自动 Resume
#   ./vr-teleop.sh start --record  # 正常录制模式（--purpose training，保留任务步数上限）
#   ./vr-teleop.sh start --task stack_bowls --layouts 0,1,7 --seed 100
#   ./vr-teleop.sh status          # 紧凑状态（阶段/原因/双手/频率）
#   ./vr-teleop.sh pause|resume|save|discard|next|reset|quit
#   ./vr-teleop.sh saved           # 列出最近这次已保存的数据（含种子）
#   ./vr-teleop.sh watch 编号      # 打开这一条的头相机视频
#   ./vr-teleop.sh drop [编号|run] # 删刚刚误保存的一条；drop run 把整次改名为作废
#   ./vr-teleop.sh monitor [秒]    # 真实头显输入检查，默认 10 秒
#   ./vr-teleop.sh stop            # 顺序停止：仿真 → input → 自己启动的 PC-Service
set -uo pipefail

DEV_ROOT=$(cd -- "$(dirname -- "$0")" && pwd)
VR="$DEV_ROOT/vr.sh"
LOG_DIR="$DEV_ROOT/logs"
SVC_PIDFILE="$LOG_DIR/pc-service.pid"
SVC_LOG="$LOG_DIR/pc-service.log"
IN_PIDFILE="$LOG_DIR/teleop-input.pid"
IN_LOG="$LOG_DIR/teleop-input.log"
mkdir -p "$LOG_DIR"

TASK=stack_bowls
SEED=100
LAYOUTS=
RUN=
RECORD=0
RESUME=1
EXTRA=()

say() { echo "[vr-teleop] $*"; }
die() { say "错误：$*"; exit 1; }

port_open() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null && { exec 3>&- 3<&-; return 0; }; return 1; }

pid_alive() { [[ -f "$1" ]] && kill -0 "$(cat "$1" 2>/dev/null)" 2>/dev/null; }

input_pid_alive() {
  local pid cmdline
  [[ -f "$IN_PIDFILE" ]] || return 1
  pid=$(cat "$IN_PIDFILE" 2>/dev/null) || return 1
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  [[ -r "/proc/$pid/cmdline" ]] || return 1
  cmdline=$(tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null || true)
  [[ "$cmdline" == *"$DEV_ROOT/host-env/bin/python -m robodojo_vr_input"* ]]
}

input_process_pids() {
  ps -eo pid=,args= 2>/dev/null | awk -v root="$DEV_ROOT" \
    '$0 ~ root "/host-env/bin/python -m robodojo_vr_input (bridge|monitor)" && $0 ~ /--source real/ {print $1}'
}

input_running() {
  input_pid_alive || [[ -n "$(input_process_pids)" ]]
}

sim_containers() { docker ps --format '{{.Names}} {{.Status}}' 2>/dev/null | grep '^rdvr-dev-' || true; }

# 自动探测图形桌面：SSH 下 DISPLAY 为空时按文档值逐个试，选第一个可用的组合
detect_display() {
  local displays=() xauths=() d x
  if [[ -n "${DISPLAY:-}" ]]; then displays=("$DISPLAY"); else displays=(); fi
  local logged
  while read -r logged; do
    [[ -n "$logged" ]] && displays+=("$logged")
  done < <(who 2>/dev/null | sed -n 's/.*(\(:[0-9][0-9]*\)).*/\1/p' | awk '!seen[$0]++')
  displays+=(":0" ":1")
  xauths=("${XAUTHORITY:-}" "$HOME/.Xauthority" "/run/user/$(id -u)/gdm/Xauthority")
  for d in "${displays[@]}"; do
    for x in "${xauths[@]}"; do
      if command -v xdpyinfo >/dev/null 2>&1; then
        if [[ -n "$x" ]]; then
          DISPLAY="$d" XAUTHORITY="$x" timeout 3 xdpyinfo >/dev/null 2>&1 || continue
        else
          env -u XAUTHORITY DISPLAY="$d" timeout 3 xdpyinfo >/dev/null 2>&1 || continue
        fi
      fi
      printf '%s|%s' "$d" "$x"
      return 0
    done
  done
  return 1
}

# 按启动时刻命名：录制 vr_record_20261016_015630，试操 vr_trial_20261016_015630
new_run_name() {
  local prefix=vr_trial stamp name n=0
  [[ "$RECORD" == 1 ]] && prefix=vr_record
  stamp=$(date +%Y%m%d_%H%M%S)
  name="${prefix}_${stamp}"
  while [[ -e "$DEV_ROOT/output/$name" || -e "$DEV_ROOT/output/${name}.log" ]]; do
    n=$((n + 1))
    name="${prefix}_${stamp}_${n}"
  done
  printf '%s' "$name"
}

status_json() { timeout 10 "$VR" control status 2>/dev/null; }

print_status() {
  status_json | python3 -c '
import json, sys
raw = sys.stdin.read().strip()
if not raw:
    print("无响应（仿真未启动或主线程冻结）"); raise SystemExit(0)
d = json.loads(raw)
inp = d.get("input") or {}
l = inp.get("left") or {}; r = inp.get("right") or {}
t = d.get("timing") or {}
print("阶段:", d.get("phase"), " 原因:", d.get("reason"))
print("回合:", d.get("episode_id", ""), " 已执行动作:", d.get("robot_actions_executed"), " 录制帧:", d.get("frames"))
print("转发连接: connected=%s | 设备连接: connected=%s stale=%s | source=%s" % (
    d.get("input_transport_connected", d.get("input_connected")), d.get("device_connected"),
    d.get("device_stale"), d.get("source")))
print("设备: id=%s generation=%s sequence=%s fault=%s" % (
    d.get("device_id"), d.get("input_generation"), d.get("input_sequence"), d.get("input_fault")))
print("左手: valid=%s grip=%s | 右手: valid=%s grip=%s" % (l.get("valid"), l.get("grip"), r.get("valid"), r.get("grip")))
print("墙钟频率: %s Hz  动作延迟P95: %s ms" % (t.get("wall_control_hz"), t.get("action_latency_p95_ms")))
'
}

cmd_start() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --task) TASK=$2; shift 2 ;;
      --seed) SEED=$2; shift 2 ;;
      --layouts) LAYOUTS=$2; shift 2 ;;
      --run) RUN=$2; shift 2 ;;
      --record) RECORD=1; shift ;;
      --no-resume) RESUME=0; shift ;;
      --render-profile) EXTRA+=(--render-profile "$2"); shift 2 ;;
      *) die "未知参数 $1（支持 --task/--seed/--layouts/--run/--record/--no-resume/--render-profile）" ;;
    esac
  done
  [[ -z "$LAYOUTS" ]] && { [[ "$RECORD" == 1 ]] && LAYOUTS=0,1,7 || LAYOUTS=7; }
  [[ -z "$RUN" ]] && RUN=$(new_run_name)

  if [[ -n "$(sim_containers)" ]]; then
    say "已有开发仿真在运行，先执行 $0 stop："
    sim_containers | sed 's/^/    /'
    exit 1
  fi

  # 1/5 PC-Service：已在监听则复用，否则后台启动并等就绪
  if port_open 60061; then
    say "1/5 PC-Service 已在运行，直接复用"
  else
    say "1/5 启动 PC-Service ..."
    nohup "$VR" service >>"$SVC_LOG" 2>&1 &
    echo $! >"$SVC_PIDFILE"
    ok=""
    for _ in $(seq 1 30); do port_open 60061 && { ok=1; break; }; sleep 0.5; done
    [[ -n "$ok" ]] || die "PC-Service 未就绪，查看 $SVC_LOG"
    say "    PC-Service 就绪（本脚本启动，stop 时会一并停止）"
  fi

  # 2/5 仿真：自动补显示变量，后台启动
  local pair d x
  pair=$(detect_display) || pair=":0|$HOME/.Xauthority"
  d=${pair%%|*}; x=${pair#*|}
  # The simulator is root inside Docker. A desktop cookie for another display
  # does not let that root open this X server.
  if command -v xhost >/dev/null 2>&1; then
    if [[ -n "$x" ]]; then
      DISPLAY="$d" XAUTHORITY="$x" xhost +SI:localuser:root >/dev/null 2>&1 || true
    else
      env -u XAUTHORITY DISPLAY="$d" xhost +SI:localuser:root >/dev/null 2>&1 || true
    fi
  fi
  say "2/5 启动仿真 run=$RUN（task=$TASK seed=$SEED layouts=$LAYOUTS 显示=$d）"
  local simargs=(--task "$TASK" --seed "$SEED" --layouts "$LAYOUTS" --run "$RUN")
  if [[ "$RECORD" == 1 ]]; then
    simargs+=(--purpose training)
    say "    模式：正常录制（保留任务步数上限）"
  else
    simargs+=(--benchmark --no-record)
    say "    模式：连续试操，不录制"
  fi
  [[ "${EXTRA:-}" ]] && simargs+=("${EXTRA[@]}")
  if [[ -n "$x" ]]; then
    nohup env DISPLAY="$d" XAUTHORITY="$x" "$VR" sim "${simargs[@]}" >"$LOG_DIR/sim-$RUN.nohup.log" 2>&1 &
  else
    nohup env -u XAUTHORITY DISPLAY="$d" "$VR" sim "${simargs[@]}" >"$LOG_DIR/sim-$RUN.nohup.log" 2>&1 &
  fi
  local sim_pid=$!
  echo "$sim_pid" >"$LOG_DIR/sim-$RUN.pid"

  # 3/5 输入转发：本脚本启动的旧 bridge 先停掉，保证加载 host_input 源码。
  if input_pid_alive; then
    local old_in
    old_in=$(cat "$IN_PIDFILE")
    say "3/5 重启 input（加载 host_input 源码，旧 pid=$old_in）..."
    kill "$old_in" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$old_in" 2>/dev/null || break
      sleep 0.5
    done
    if kill -0 "$old_in" 2>/dev/null; then
      die "旧 input 未退出（pid=$old_in），先手动停止再启动"
    fi
    nohup "$VR" input --source real >>"$IN_LOG" 2>&1 &
    echo $! >"$IN_PIDFILE"
  elif [[ -n "$(input_process_pids)" ]]; then
    say "3/5 检测到非本脚本启动的 input，复用；若它是改 bridge 前启动的，请先手动停止"
  else
    say "3/5 启动 input --source real ..."
    nohup "$VR" input --source real >>"$IN_LOG" 2>&1 &
    echo $! >"$IN_PIDFILE"
  fi

  # 4/5 等场景就绪
  say "4/5 等待场景就绪（首次加载约 1-3 分钟，请勿重复启动）..."
  local ready=""
  for _ in $(seq 1 600); do
    grep -q '"event": "scene_ready"' "$DEV_ROOT/output/$RUN.log" 2>/dev/null && { ready=1; break; }
    kill -0 "$sim_pid" 2>/dev/null || {
      say "仿真进程提前退出，日志末尾："
      tail -15 "$DEV_ROOT/output/$RUN.log" 2>/dev/null || tail -15 "$LOG_DIR/sim-$RUN.nohup.log"
      exit 1
    }
    sleep 1
  done
  [[ -n "$ready" ]] || die "等待场景就绪超时（10 分钟），查看 output/$RUN.log"
  say "    场景就绪，窗口应已显示（可用 ToDesk 查看 Head Camera）"

  # 5/5 等头显输入有效，然后自动 Resume
  say "5/5 等待头显双手输入有效 ..."
  local valid="" json
  for _ in $(seq 1 40); do
    json=$(status_json)
    if [[ -z "$json" ]]; then
      say "    警告：control status 无响应（主线程可能冻结），稍后重试；连续无响应请执行 $0 stop"
    else
      if python3 -c '
import json, sys
d = json.loads(sys.argv[1])
inp = d.get("input") or {}
sys.exit(0 if (d.get("input_transport_connected", d.get("input_connected"))
              and d.get("device_connected") is True
              and d.get("device_stale") is False
              and (inp.get("left") or {}).get("valid")
              and (inp.get("right") or {}).get("valid")) else 1)
' "$json" 2>/dev/null; then valid=1; break; fi
    fi
    sleep 3
  done
  if [[ -z "$valid" ]]; then
    say "    120 秒内未等到真实头显双手有效输入，回合保持暂停。请检查头显："
    say "    - XR 应用里的 PC-Service 地址应为本机网络地址（hostname -I 核对）"
    say "    - 或运行 $0 monitor 10 查看连接状态"
    say "    就绪后执行 $0 resume 继续（先松开两手 grip 再按住）"
    return 0
  fi
  say "    双手输入有效"
  if [[ "$RESUME" == 1 ]]; then
    local res
    res=$(timeout 15 "$VR" control resume 2>/dev/null)
    if [[ "$res" == *'"ok": true'* ]]; then
      say "    已自动 Resume"
    else
      say "    Resume 未确认（$res），可手动执行 $0 resume"
    fi
  fi

  say "启动完成：run=$RUN"
  say "手柄：按住 grip 对应臂跟随；trigger 控夹爪；A双击保存 B双击丢弃 X双击下一布局 Y双击重置 左菜单暂停"
  print_status
}

cmd_stop() {
  say "停止顺序：仿真 → input → 本脚本启动的 PC-Service"
  local c
  if [[ -n "$(sim_containers)" ]]; then
    for c in $(docker ps --format '{{.Names}}' 2>/dev/null | grep '^rdvr-dev-'); do
      say "  请求退出 $c ..."
      timeout 25 "$VR" control quit >/dev/null 2>&1 || say "    quit 无响应（主线程可能冻结），转强制停止"
      sleep 2
      if docker ps --format '{{.Names}}' 2>/dev/null | grep -q "^$c$"; then
        say "  强制停止容器 $c ..."
        docker stop -t 60 "$c" >/dev/null || say "    docker stop 失败，请手动检查"
      fi
    done
  else
    say "  没有运行中的开发仿真"
  fi
  if input_pid_alive; then
    local input_pid input_cmd
    input_pid=$(cat "$IN_PIDFILE")
    input_cmd=$(tr '\0' ' ' <"/proc/$input_pid/cmdline" 2>/dev/null || true)
    kill "$input_pid" 2>/dev/null && say "  input 已停止（pid=$input_pid）"
  elif [[ -n "$(input_process_pids)" ]]; then
    say "  检测到 input 进程但不是本脚本 pid 文件所有者，保留不动：$(input_process_pids | tr '\n' ' ')"
  fi
  rm -f "$IN_PIDFILE"
  if pid_alive "$SVC_PIDFILE"; then
    local p exe
    p=$(cat "$SVC_PIDFILE")
    exe=$(readlink -f "/proc/$p/exe" 2>/dev/null || true)
    if [[ "$exe" == "$DEV_ROOT/host-runtime/pc-service/RoboticsServiceProcess" ]]; then
      kill "$p" 2>/dev/null && say "  PC-Service 已停止"
    else
      say "  PC-Service 非本脚本启动（复用的既有服务），保留不动"
    fi
  else
    rm -f "$SVC_PIDFILE"
  fi
  say "完成"
}

cmd_control() {
  local out ok
  out=$(timeout 20 "$VR" control "$@" 2>/dev/null)
  if [[ -z "$out" ]]; then
    die "control ${1:-} 无响应（仿真未启动或主线程冻结；可用 $0 stop 强制清理）"
  fi
  printf '%s\n' "$out"
  ok=$(python3 -c 'import json,sys; print("true" if json.loads(sys.argv[1]).get("ok") is True else "false")' "$out" 2>/dev/null || printf 'false')
  if [[ "$ok" != true ]]; then
    say "control ${1:-} 未成功完成"
    return 1
  fi
  if [[ "${1:-}" == "save" ]]; then
    [[ "$out" == *'"saved": true'* ]] || say "注意：saved 未置 true，查看 .pending 目录与日志，不要当作已完成的采集"
  fi
}

cmd_monitor() {
  local duration=${1:-10}
  if input_running; then
    die "真实 input 已在运行，不能同时启动 monitor（SDK 只允许一个订阅者）；先执行 $0 stop 或结束 input，再运行 $0 monitor $duration"
  fi
  exec "$VR" monitor --source real --duration "$duration"
}

case "${1:-start}" in
  start) shift; cmd_start "$@" ;;
  stop) cmd_stop ;;
  status) print_status ;;
  monitor) shift; cmd_monitor "${1:-10}" ;;
  pause|resume|save|discard|next|reset|quit|select|record_start|record_end)
    control_name=$1
    shift
    cmd_control "$control_name" "$@"
    ;;
  saved|drop|watch) exec "$VR" "$@" ;;
  help|-h|--help|*)
    sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
    [[ -z "${1:-}" || "$1" == help || "$1" == -h || "$1" == --help ]] || { echo; say "未知命令 $1"; exit 1; }
    ;;
esac
