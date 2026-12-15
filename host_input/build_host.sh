#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TELEOP_REPO="$(cd "$SCRIPT_DIR/../host_source/XRoboToolkit-Teleop-Sample-Python" && pwd)"
VR_ROOT="${VR_HOST_ROOT:-$SCRIPT_DIR/../host-runtime}"
VR_PYTHON="${VR_HOST_PYTHON:-$VR_ROOT/envs/xrbt-input/bin/python}"
PC_SOURCE="${XRBT_PC_SERVICE_SOURCE:-$TELEOP_REPO/../XRoboToolkit-PC-Service/RoboticsService}"
SDK_SOURCE="$TELEOP_REPO/dependencies/XRoboToolkit-PC-Service-Pybind-src"
if [[ "$(uname -m)" != x86_64 ]]; then echo "Requires amd64 host" >&2; exit 1; fi
if [[ ! -x "$VR_PYTHON" ]]; then echo "Create the Python 3.12 environment first: $VR_PYTHON" >&2; exit 1; fi
"$VR_PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 12), "Requires Python 3.12"'
mkdir -p "$VR_ROOT"/{sdk/include,build,logs,artifacts,input}
cp "${XRBT_SDK_LIBRARY:-$PC_SOURCE/SDK/linux/64/libPXREARobotSDK.so}" "$VR_ROOT/sdk/libPXREARobotSDK.so"
cp "$PC_SOURCE/SDK/include/PXREARobotSDK.h" "$VR_ROOT/sdk/include/"
cmake -S "$SCRIPT_DIR/pc_service" -B "$VR_ROOT/build/pc-service" -G Ninja \
  -DXRBT_PC_SERVICE_SOURCE="$PC_SOURCE" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$VR_ROOT/pc-service"
cmake --build "$VR_ROOT/build/pc-service" -j4
cmake --install "$VR_ROOT/build/pc-service"
XRBT_SDK_ROOT="$VR_ROOT/sdk" XRBT_SDK_LIBRARY="$VR_ROOT/sdk/libPXREARobotSDK.so" \
  "$VR_PYTHON" -m pip wheel "$SDK_SOURCE" -w "$VR_ROOT/artifacts" --no-deps --no-build-isolation --no-cache-dir
"$VR_PYTHON" -m pip wheel "$SCRIPT_DIR" -w "$VR_ROOT/artifacts" --no-deps --no-build-isolation --no-cache-dir
"$VR_PYTHON" - "$VR_ROOT" <<'PY'
import configparser
import pathlib
import subprocess
import sys
root = pathlib.Path(sys.argv[1])
for pattern in ("xrobotoolkit_sdk-*.whl", "robodojo_vr_input-*.whl"):
    candidates = sorted((root / "artifacts").glob(pattern), key=lambda path: path.stat().st_mtime_ns)
    if not candidates:
        raise SystemExit(f"Missing wheel: {pattern}")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-deps", "--force-reinstall", str(candidates[-1])])
settings_path = root / "pc-service/setting.ini"
settings = configparser.ConfigParser(interpolation=None, strict=False)
settings.optionxform = str
settings.read(settings_path)
if not settings.has_section("Service"):
    settings.add_section("Service")
settings.set("Service", "listenAddr", "127.0.0.1")
settings.set("Service", "listenPort", "60061")
with settings_path.open("w") as stream:
    settings.write(stream)
(root / "input/PXREASetting.ini").write_text("[Client]\nconnectAddr=127.0.0.1\nconnectPort=60061\n")
PY
cp "$SCRIPT_DIR/vr_host.sh" "$VR_ROOT/vr_host.sh"
chmod +x "$VR_ROOT/vr_host.sh"
if [[ ! -f "$VR_ROOT/config.json" ]]; then cp "$SCRIPT_DIR/config.example.json" "$VR_ROOT/config.json"; fi
echo "Host VR components installed at $VR_ROOT"
