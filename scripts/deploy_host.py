"""Create a private host runtime from verified phase-one build products."""
import os
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PHASE_ONE = Path(os.environ.get("VR_HOST_ROOT", ROOT / "host-runtime")).resolve()  # 宿主机组件构建目录


def main():
    runtime = ROOT / "host-runtime"
    runtime.mkdir(exist_ok=True)
    pc = runtime / "pc-service"
    if pc.resolve() != (PHASE_ONE / "pc-service").resolve() and not pc.exists():
        shutil.copytree(PHASE_ONE / "pc-service", pc)
    input_dir = runtime / "input"
    input_dir.mkdir(exist_ok=True)
    if runtime.resolve() != PHASE_ONE:
        shutil.copy2(PHASE_ONE / "input/PXREASetting.ini", input_dir / "PXREASetting.ini")
    (runtime / "state").mkdir(exist_ok=True)
    env = ROOT / "host-env"
    if (env / "pyvenv.cfg").exists():
        backup = ROOT / "host-env-venv-backup"
        if backup.exists():
            raise ValueError("Host environment backup already exists")
        env.rename(backup)
    if not env.exists():
        shutil.copytree(PHASE_ONE / "envs/xrbt-input", env, symlinks=True)
        # Conda Python locates the copied standard library relative to bin;
        # update executable Python shebangs so pip does not use the old prefix.
        for script in (env / "bin").iterdir():
            if script.is_file() and not script.is_symlink():
                data = script.read_bytes()
                if data.startswith(b"#!"):
                    data = data.replace(str(PHASE_ONE / "envs/xrbt-input").encode(), str(env).encode())
                    script.write_bytes(data)
    wheel = next((PHASE_ONE / "artifacts").glob("xrobotoolkit_sdk*cp312*linux_x86_64.whl"))
    subprocess.run([str(env / "bin/python"), "-m", "pip", "install", "--no-index", str(wheel)], check=True)
    input_wheel = next((PHASE_ONE / "artifacts").glob("robodojo_vr_input*.whl"))
    subprocess.run([str(env / "bin/python"), "-m", "pip", "install", "--no-index", str(input_wheel)], check=True)
    report = {"python": subprocess.check_output([str(env / "bin/python"), "--version"], text=True).strip(),
              "python_prefix": subprocess.check_output([str(env / "bin/python"), "-c", "import sys; print(sys.prefix)"], text=True).strip(),
              "sdk_wheel": wheel.name, "sdk_wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
              "pc_service_sha256": hashlib.sha256((pc / "RoboticsServiceProcess").read_bytes()).hexdigest(),
              "private_state": str(runtime / "state"), "pc_service_grpc": "127.0.0.1:60061",
              "sim_receiver": "127.0.0.1:60063", "autostart": False}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/host-runtime.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
