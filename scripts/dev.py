"""Host launcher for the independent development image and output tree."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def performance_cpu_set():
    """Keep the simulator on the fast cores of a hybrid CPU.

    Efficiency cores cap well below the performance cores. PhysX and the camera
    composite are single-process CPU work, and the 5.15 scheduler parks those
    threads on the slow cores.
    """
    groups = {}
    root = Path("/sys/devices/system/cpu")
    for path in root.glob("cpu[0-9]*/cpufreq/cpuinfo_max_freq"):
        try:
            mhz = int(path.read_text()) // 1000
            index = int(path.parent.parent.name[3:])
        except (OSError, ValueError):
            continue
        groups.setdefault(mhz, []).append(index)
    if len(groups) < 2:
        return None
    fastest = max(groups)
    chosen = [cpu for mhz, cpus in groups.items() if mhz >= fastest * 0.85 for cpu in cpus]
    chosen.sort()
    if len(chosen) < 4 or len(chosen) == sum(len(cpus) for cpus in groups.values()):
        return None
    return ",".join(str(cpu) for cpu in chosen)


def configuration():
    value = json.loads((ROOT / "config/deployment.json").read_text())
    for name in ("assets", "output", "cache"):
        value[name] = (ROOT / value[name]).resolve()
    return value


def blocking_gpu_processes(output, resolve_executable=None):
    if resolve_executable is None:
        resolve_executable = lambda pid: str(Path(f"/proc/{pid}/exe").resolve(strict=True))
    blocked = []
    for row in csv.reader(output.splitlines()):
        if not row:
            continue
        pid = row[0].strip()
        reported_executable = row[1].strip() if len(row) == 2 else None
        if not pid:
            continue
        if not pid.isdecimal():
            raise ValueError("Unexpected GPU process query output")
        try:
            executable = resolve_executable(pid)
        except PermissionError:
            # ToDesk's encoder runs as root. Use the GPU driver's executable
            # path when the desktop user cannot inspect its /proc entry.
            executable = reported_executable
        except OSError:
            executable = None
        # The remote desktop encoder is needed to view the simulation window.
        if executable != "/opt/todesk/bin/ToDesk_Session":
            blocked.append(pid)
    return blocked


def docker_command(args, cfg):
    run = args.run or (args.task + "_" + time.strftime("%Y%m%d_%H%M%S"))
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,80}", run):
        raise ValueError("Invalid run name")
    if not re.fullmatch(r"[A-Za-z0-9_]+", args.task):
        raise ValueError("Invalid task")
    layouts = [int(x) for x in args.layouts.split(",")]
    directory = cfg["assets"] / "Eval_Layout/RoboDojo/arx_x5" / str(args.seed)
    files = sorted(directory.glob(args.task + "_*.json"))
    if not files or any(i < 0 or i >= len(files) for i in layouts):
        raise ValueError("Task/seed/layout not available")
    name = "rdvr-dev-" + run
    host_port = getattr(args, "host_port", 0) or cfg["host_input_port"]
    command = ["docker", "run", "--rm", "--name", name, "--gpus", "all", "--runtime=nvidia",
               "--ipc=private", "--shm-size=2g", "--stop-timeout=120"]
    cpu_set = performance_cpu_set()
    if cpu_set:
        command += ["--cpuset-cpus", cpu_set]
    command += ["--publish", f"127.0.0.1:{host_port}:60062",
               "--env", "NVIDIA_VISIBLE_DEVICES=all", "--env", "NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display",
               "--env", "ACCEPT_EULA=Y", "--env", "OMNI_KIT_ACCEPT_EULA=YES", "--env", "OMNI_KIT_ALLOW_ROOT=1",
               "--env", "PYTHONNOUSERSITE=1", "--env", "PYTHONDONTWRITEBYTECODE=1",
               "--env", "ROBODOJO_SIM_REPO=/workspace/RoboDojo", "--env", "ROBODOJO_SIM_FALLBACKS=",
               "--mount", f"type=bind,src={cfg['assets']},dst=/assets,readonly",
               "--mount", f"type=bind,src={cfg['output']},dst=/output",
               "--mount", f"type=bind,src={cfg['cache']},dst=/root/.cache",
               "--mount", f"type=bind,src={cfg['cache']}/ov-data,dst=/root/.local/share/ov/data",
               "--mount", f"type=bind,src={ROOT / 'vr'},dst=/opt/robodojo-vr",
               "--mount", f"type=bind,src={ROOT / 'config'},dst=/opt/robodojo-vr/config,readonly",
               "--mount", f"type=bind,src={ROOT / 'bundle/RoboDojo/task/RoboDojo/config/_task.yml'},dst=/workspace/RoboDojo/task/RoboDojo/config/_task.yml,readonly",
               "--mount", f"type=bind,src={ROOT / 'bundle/RoboDojo/task/RoboDojo/tasks/pour_liquid_into_cup.py'},dst=/workspace/RoboDojo/task/RoboDojo/tasks/pour_liquid_into_cup.py,readonly",
               "--mount", f"type=bind,src={ROOT / 'bundle/RoboDojo/task/RoboDojo/tasks/pour_liquid_into_cup_random.py'},dst=/workspace/RoboDojo/task/RoboDojo/tasks/pour_liquid_into_cup_random.py,readonly",
               "--mount", f"type=bind,src={ROOT / 'bundle/RoboDojo/task/RoboDojo/tasks/swap_T.py'},dst=/workspace/RoboDojo/task/RoboDojo/tasks/swap_T.py,readonly",
               "--mount", f"type=bind,src={ROOT / 'bundle/RoboDojo/task/RoboDojo/tasks/store_laptop_and_headphones.py'},dst=/workspace/RoboDojo/task/RoboDojo/tasks/store_laptop_and_headphones.py,readonly",
               "--mount", f"type=bind,src={ROOT / 'bundle/RoboDojo/task/RoboDojo/tasks/store_laptop_and_headphones_random.py'},dst=/workspace/RoboDojo/task/RoboDojo/tasks/store_laptop_and_headphones_random.py,readonly",
               "--mount", f"type=bind,src={ROOT / 'bundle/RoboDojo/env/reward_manager/func_parser.py'},dst=/workspace/RoboDojo/env/reward_manager/func_parser.py,readonly",
               "--mount", f"type=bind,src={ROOT / 'bundle/RoboDojo/env/reward_manager/reward_manager.py'},dst=/workspace/RoboDojo/env/reward_manager/reward_manager.py,readonly",
               "--mount", f"type=bind,src={ROOT / 'bundle/RoboDojo/env/scene_manager/scene_manager.py'},dst=/workspace/RoboDojo/env/scene_manager/scene_manager.py,readonly",
               "--mount", f"type=bind,src={ROOT / 'bundle/RoboDojo/env/scene_manager/layout_manager.py'},dst=/workspace/RoboDojo/env/scene_manager/layout_manager.py,readonly",
               "--mount", f"type=bind,src={ROOT / 'bundle/RoboDojo/env/scene_manager/objects/rigid.py'},dst=/workspace/RoboDojo/env/scene_manager/objects/rigid.py,readonly",
               "--mount", f"type=bind,src={ROOT / 'bundle/RoboDojo/env/scene_manager/objects/articulation.py'},dst=/workspace/RoboDojo/env/scene_manager/objects/articulation.py,readonly",
               "--mount", f"type=bind,src={ROOT / 'bundle/RoboDojo/env/scene_manager/objects/link_pose.py'},dst=/workspace/RoboDojo/env/scene_manager/objects/link_pose.py,readonly",
               "--mount", f"type=bind,src={ROOT / 'bundle/RoboDojo/env/scene_manager/objects/geometry.py'},dst=/workspace/RoboDojo/env/scene_manager/objects/geometry.py,readonly",
               "--mount", f"type=bind,src={ROOT / 'bundle/RoboDojo/env/scene_manager/objects/table.py'},dst=/workspace/RoboDojo/env/scene_manager/objects/table.py,readonly",
               "--mount", f"type=bind,src={ROOT / 'bundle/RoboDojo/env/scene_manager/objects/garment.py'},dst=/workspace/RoboDojo/env/scene_manager/objects/garment.py,readonly",
               "--mount", f"type=bind,src={ROOT / 'bundle/RoboDojo/env/scene_manager/objects/cavity.py'},dst=/workspace/RoboDojo/env/scene_manager/objects/cavity.py,readonly",
               "--mount", f"type=bind,src={ROOT / 'bundle/RoboDojo/env/scene_manager/objects/liquid_fit.py'},dst=/workspace/RoboDojo/env/scene_manager/objects/liquid_fit.py,readonly",
               "--mount", f"type=bind,src={ROOT / 'bundle/RoboDojo/env/scene_manager/objects/fluid.py'},dst=/workspace/RoboDojo/env/scene_manager/objects/fluid.py,readonly",
               "--mount", f"type=bind,src={ROOT / 'bundle/RoboDojo/env/scene_manager/objects/dynamic.py'},dst=/workspace/RoboDojo/env/scene_manager/objects/dynamic.py,readonly",
               "--mount", f"type=bind,src={ROOT / 'bundle/RoboDojo/env/scene_manager/objects/material_fit.py'},dst=/workspace/RoboDojo/env/scene_manager/objects/material_fit.py,readonly",
               "--mount", f"type=bind,src={ROOT / 'bundle/RoboDojo/env/description_manager/desc_manager.py'},dst=/workspace/RoboDojo/env/description_manager/desc_manager.py,readonly"]
    if not args.headless:
        display = os.environ.get("DISPLAY")
        auth = Path(os.environ.get("XAUTHORITY", str(Path.home() / ".Xauthority")))
        if not display or not auth.is_file():
            raise ValueError("GUI needs DISPLAY and an existing XAUTHORITY; use --headless for offline tests")
        command += ["--hostname", socket.gethostname(), "--env", f"DISPLAY={display}",
                    "--env", "XAUTHORITY=/tmp/rdvr.xauth",
                    "--mount", "type=bind,src=/tmp/.X11-unix,dst=/tmp/.X11-unix",
                    "--mount", f"type=bind,src={auth.resolve()},dst=/tmp/rdvr.xauth,readonly"]
    experience = "isaaclab.python.headless.rendering.kit" if args.headless else "isaaclab.python.rendering.kit"
    command += ["--entrypoint", "/opt/conda/envs/robodojo/bin/python", cfg["image"], "-u",
                "/opt/robodojo-vr/bootstrap.py", "--task", args.task, "--seed", str(args.seed),
                "--layouts", args.layouts, "--output", f"/output/{run}", "--purpose", args.purpose,
                "--device", "cuda:0", "--enable_cameras", "--experience", experience,
                "--kit_args", "--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera "
                "--/renderer/multiGpu/enabled=false --/app/extensions/registryEnabled=false"]
    if args.headless:
        command += ["--headless"]
    for flag in ("benchmark", "no_record", "diagnostics"):
        if getattr(args, flag, False):
            command += ["--" + flag.replace("_", "-")]
    if args.seconds:
        command += ["--seconds", str(args.seconds)]
    if args.render_profile:
        command += ["--render-profile", args.render_profile]
    return command, run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--dry-run", action="store_true")
    sub.add_parser("doctor")
    sim = sub.add_parser("sim")
    sim.add_argument("--task", default="stack_bowls")
    sim.add_argument("--seed", type=int, default=100)
    sim.add_argument("--layouts", default="0")
    sim.add_argument("--run")
    sim.add_argument("--headless", action="store_true")
    sim.add_argument("--benchmark", action="store_true")
    sim.add_argument("--render-profile", choices=("quality", "performance", "balanced"))
    sim.add_argument("--no-record", action="store_true")
    sim.add_argument("--diagnostics", action="store_true", help="Enable durable stage traces and stall stack dumps")
    sim.add_argument("--seconds", type=float, default=0)
    sim.add_argument("--purpose", choices=("diagnostic", "training"), default="diagnostic")
    sim.add_argument("--host-port", type=int, default=0)
    sim.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    cfg = configuration()
    if args.command == "build":
        base_ref = "robodojo-vr-base:" + cfg["base_image_id"].split(":", 1)[1][:12]
        command = ["docker", "build", "--network=none", "--file", str(ROOT / "docker/Dockerfile"),
                   "--build-arg", "BASE_IMAGE=" + base_ref, "--tag", cfg["image"], str(ROOT)]
        print(shlex.join(command), flush=True)
        if args.dry_run:
            return 0
        subprocess.run(["docker", "image", "tag", cfg["base_image_id"], base_ref], check=True)
        return subprocess.call(command)
    if args.command == "doctor":
        for label, value in cfg.items():
            print(label, value)
        subprocess.run(["docker", "ps", "--format", "{{.Names}}\t{{.Image}}"], check=True)
        subprocess.run(["nvidia-smi", "--query-gpu=name,memory.free,driver_version", "--format=csv,noheader"], check=True)
        return 0
    command, run = docker_command(args, cfg)
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return 0
    active = subprocess.check_output(["docker", "ps", "--format", "{{.Names}}"], text=True).splitlines()
    if any(name.startswith(("rdcapture-", "rdvr-dev-")) for name in active):
        raise ValueError("Another RoboDojo container is running; stop it explicitly before using the shared GPU")
    compute = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], text=True).strip()
    if blocking_gpu_processes(compute):
        raise ValueError("GPU compute processes are running; development simulation requires an idle GPU")
    if (cfg["output"] / run).exists():
        raise ValueError("Run output exists; use another --run")
    cfg["output"].mkdir(parents=True, exist_ok=True)
    (cfg["cache"] / "ov-data").mkdir(parents=True, exist_ok=True)
    with (cfg["output"] / (run + ".log")).open("x") as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            for line in process.stdout:
                log.write(line)
                log.flush()
                if line.startswith('{"event"') or "Traceback" in line or "Error" in line:
                    print(line, end="", flush=True)
        except KeyboardInterrupt:
            subprocess.run(["docker", "stop", "--time", "120", "rdvr-dev-" + run], check=False)
        return process.wait()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2)
