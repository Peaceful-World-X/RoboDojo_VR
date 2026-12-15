#!/usr/bin/env bash
set -Eeuo pipefail
VR_ROOT="${VR_HOST_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
VR_PYTHON="${VR_HOST_PYTHON:-$VR_ROOT/envs/xrbt-input/bin/python}"
command_name="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
case "$command_name" in
  service)
    export XDG_DATA_HOME="$VR_ROOT/state"
    mkdir -p "$XDG_DATA_HOME/PICOBusinessSuitData"
    cd "$VR_ROOT/pc-service"
    exec ./RoboticsServiceProcess "$@"
    ;;
  monitor|bridge|mock)
    if [[ ! -x "$VR_PYTHON" ]]; then
      echo "VR Python missing: $VR_PYTHON" >&2
      exit 1
    fi
    cd "$VR_ROOT/input"
    exec "$VR_PYTHON" -m robodojo_vr_input "$command_name" --config "$VR_ROOT/config.json" "$@"
    ;;
  *)
    echo "Usage: $0 service|monitor|bridge|mock [options]"
    echo "Real input: monitor / bridge (PC-Service must be running)"
    echo "Synthetic input: bridge --source mock (never drives a robot)"
    echo "Receiver: mock --capture /path/to/inputs.jsonl --reset-every 5"
    ;;
esac
