#!/bin/bash
set -euo pipefail
DEV_ROOT=$(cd -- "$(dirname -- "$0")" && pwd)
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$DEV_ROOT/vr${PYTHONPATH:+:$PYTHONPATH}"

# Ubuntu 20.04's glibc cannot load the headset SDK. The bundled loader is a
# no-op on machines that already have glibc 2.38 or newer.
host_exec() {
  local loader="$DEV_ROOT/host-noble-libs/ld-linux-x86-64.so.2"
  local version
  version=$(ldd --version | awk 'NR==1 {print $NF}')
  if [[ -x "$loader" ]] && python3 -c 'import sys; v=tuple(int(x) for x in sys.argv[1].split(".")); sys.exit(0 if v < (2, 38) else 1)' "$version"; then
    local libs="$DEV_ROOT/host-noble-libs/lib:$DEV_ROOT/host-env/lib"
    exec "$loader" --library-path "$libs" "$@"
  fi
  exec "$@"
}

case "${1:-help}" in
  build|doctor|sim) exec python3 "$DEV_ROOT/scripts/dev.py" "$@" ;;
  saved|drop|watch) exec python3 -m robodojo_vr.saved_admin --root "$DEV_ROOT/output" "$@" ;;
  control) shift; exec python3 -m robodojo_vr.operator "$@" ;;
  service)
    exec python3 "$DEV_ROOT/scripts/service.py" ;;
  input|monitor)
    ENTRY="$1"; shift
    if [[ "$ENTRY" == input ]]; then ENTRY=bridge; fi
    cd "$DEV_ROOT/host-runtime/input"
    # The host_env site-packages copy is a stale install. Prefer the source so
    # vr-teleop.sh start runs the same bridge code the tests cover.
    export PYTHONPATH="$DEV_ROOT/host_input${PYTHONPATH:+:$PYTHONPATH}"
    host_exec "$DEV_ROOT/host-env/bin/python" -m robodojo_vr_input "$ENTRY" --port 60063 "$@" ;;
  test) exec python3 -m unittest discover -s "$DEV_ROOT/tests" -v ;;
  validate) shift; exec python3 "$DEV_ROOT/scripts/validate_loop.py" "$@" ;;
  *) echo "Usage: $0 {build|doctor|sim|service|input|monitor|control|saved|watch|drop|test|validate} [arguments]" ;;
esac
