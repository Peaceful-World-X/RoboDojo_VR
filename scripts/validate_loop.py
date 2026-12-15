#!/usr/bin/env python3
"""Staged validation loop for the VR collection stack.

Gates, cheapest first:

  static  config, gripper/collision policy, docs and tree checks (no sim)
  unit    host unit tests plus the full suite inside the simulator image
  mock    headless sim + mock input + save/discard/reset + recording validation
  live    check_right_arm.py and check_gripper_chatter.py against a live sim
  soak    long headless run with rate, RSS and log-signature sampling

The loop only starts a simulator when no ``rdvr-dev-*``/``rdcapture-*``
container exists, and it only stops the container it started. It never uses
``pkill`` and never touches another session's output directory.

Exit codes: 0 all selected gates passed (skips allowed unless --strict),
1 any failure, 2 a selected gate was skipped under --strict.
"""

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPERATOR_PORT = 60063
CONTAINER_PREFIXES = ("rdcapture-", "rdvr-dev-")
DEFAULT_IMAGE = "robodojo-vr-dev:0.1.0"
HOST_TEST_MODULES = (
    "test_loop_regressions",
    "test_gripper_hold",
    "test_cavity_collision",
    "test_target_following",
    "test_buttons",
    "test_ik_selection",
    "test_contact_motion",
    "test_control",
    "test_launcher",
    "test_validate_loop",
)
FORBIDDEN_LOG_LINES = (
    "malloc(): unaligned tcache chunk detected",
    "Invalid PhysX transform",
    "voxels=200000",
)


class Result:
    def __init__(self, name):
        self.name = name
        self.status = "skip"
        self.reason = ""
        self.seconds = 0.0
        self.metrics = {}
        self.evidence = []
        self.started = time.monotonic()

    def pass_(self, reason="", metrics=None):
        self.status = "pass"
        self.reason = reason
        self.metrics.update(metrics or {})
        return self

    def fail(self, reason, metrics=None):
        self.status = "fail"
        self.reason = reason
        self.metrics.update(metrics or {})
        return self

    def skip(self, reason):
        self.status = "skip"
        self.reason = reason
        return self

    def done(self):
        self.seconds = round(time.monotonic() - self.started, 2)
        return self

    def as_dict(self):
        return {
            "gate": self.name,
            "status": self.status,
            "seconds": self.seconds,
            "reason": self.reason,
            "metrics": self.metrics,
            "evidence": self.evidence,
        }


def sh(cmd, timeout=120, cwd=None, env=None):
    started = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd or ROOT),
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout or "", time.monotonic() - started
    except subprocess.TimeoutExpired as exc:
        text = exc.stdout or ""
        if isinstance(text, bytes):
            text = text.decode("utf-8", "replace")
        return 124, text + "\n[timeout after %.1fs]" % timeout, time.monotonic() - started
    except FileNotFoundError as exc:
        return 127, str(exc), time.monotonic() - started


def docker_available():
    return shutil.which("docker") is not None


def active_sim_containers():
    if not docker_available():
        return []
    code, out, _ = sh(["docker", "ps", "--format", "{{.Names}}"], timeout=20)
    if code != 0:
        return []
    return [line.strip() for line in out.splitlines()
            if line.strip().startswith(CONTAINER_PREFIXES)]


def image_exists(image):
    if not docker_available():
        return False
    code, out, _ = sh(["docker", "image", "inspect", image], timeout=20)
    return code == 0


def port_open(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def git_info():
    code, head, _ = sh(["git", "rev-parse", "HEAD"], timeout=10)
    code2, status, _ = sh(["git", "status", "--porcelain", "--untracked-files=no"], timeout=10)
    code3, other, _ = sh(["git", "ls-files", "--others", "--exclude-standard",
                          "vr", "bundle", "tests", "scripts", "config", "docs"], timeout=10)
    tracked = [line for line in status.splitlines() if line.strip()] if code2 == 0 else []
    untracked = [line for line in other.splitlines() if line.strip()] if code3 == 0 else []
    return {"commit": head.strip() if code == 0 else None,
            "dirty": bool(tracked or untracked) if code2 == 0 and code3 == 0 else None,
            "changed": len(tracked) + len(untracked)}


def read_jsonl(path):
    rows = []
    try:
        for line in Path(path).read_text(errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    except OSError:
        pass
    return rows


def wait_for_event(log_path, event, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for row in read_jsonl(log_path):
            if row.get("event") == event:
                return row
        time.sleep(0.5)
    return None


def operator_command(name, timeout=30, **fields):
    sys.path.insert(0, str(ROOT / "vr"))
    from robodojo_vr.operator import command
    return command("127.0.0.1", OPERATOR_PORT, name, timeout=timeout, fields=fields or None)


def parse_unittest(text):
    ran = re.search(r"Ran (\d+) test", text)
    failed = re.search(r"(?:FAILED|ERROR) \((?:failures=(\d+))?(?:, )?(?:errors=(\d+))?\)", text)
    ok = ("\nOK" in text or text.rstrip().endswith("OK")) and "FAILED" not in text
    return {
        "ran": int(ran.group(1)) if ran else None,
        "ok": ok,
        "failures": int(failed.group(1) or 0) if failed else 0,
        "errors": int(failed.group(2) or 0) if failed else 0,
    }


def rates_from_lines(lines):
    values = []
    for row in lines:
        timing = row.get("timing") or {}
        value = timing.get("wall_control_hz")
        if value:
            values.append(float(value))
    return values


def drift(values):
    if len(values) < 10:
        return None
    window = max(1, len(values) // 10)
    first = sum(values[:window]) / window
    last = sum(values[-window:]) / window
    return {"first": round(first, 3), "last": round(last, 3),
            "fraction": round((last - first) / first, 4) if first else None}


def scan_log(path):
    text = Path(path).read_text(errors="ignore") if Path(path).exists() else ""
    counts = {token: text.count(token) for token in FORBIDDEN_LOG_LINES}
    counts["cavity_sdf"] = text.count("cavity_sdf")
    counts["collision_hull"] = text.count("collision_hull")
    counts["collision_coarse"] = text.count("collision_coarse ")
    counts["recording_backpressure"] = text.count("recording_backpressure")
    counts["input_stale_or_invalid"] = text.count("input_stale_or_invalid")
    counts["scene_stability_warning"] = text.count("scene_stability_warning")
    counts["scene_ready"] = text.count('"event": "scene_ready"')
    return counts


def write_report(report_dir, results, args, started):
    report_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "started": started,
        "finished": datetime.now().isoformat(timespec="seconds"),
        "machine": socket.gethostname(),
        "tree": str(ROOT),
        "git": git_info(),
        "gates": [item.as_dict() for item in results],
        "args": {key: str(value) for key, value in vars(args).items()},
    }
    (report_dir / "report.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    lines = [
        "# VR validation loop",
        "",
        "- machine: `%s`" % payload["machine"],
        "- tree: `%s`" % payload["tree"],
        "- commit: `%s` (dirty=%s)" % (payload["git"]["commit"], payload["git"]["dirty"]),
        "- started: %s" % payload["started"],
        "",
        "| gate | status | seconds | detail |",
        "| --- | --- | ---: | --- |",
    ]
    for item in results:
        lines.append("| %s | %s | %.1f | %s |" % (
            item.name, item.status, item.seconds, (item.reason or "").replace("|", "/")))
    lines.append("")
    for item in results:
        if not item.metrics:
            continue
        lines += ["## %s metrics" % item.name, "", "```json",
                  json.dumps(item.metrics, ensure_ascii=False, indent=2, sort_keys=True), "```", ""]
    (report_dir / "REPORT.md").write_text("\n".join(lines) + "\n")
    return payload


def gate_static(args):
    result = Result("static")
    problems = []
    warnings = []

    cfg_path = ROOT / "config/vr.json"
    try:
        cfg = json.loads(cfg_path.read_text())
    except (OSError, ValueError) as exc:
        return result.fail("cannot read config/vr.json: %s" % exc).done()

    if cfg.get("version") != 1:
        problems.append("config version is not 1")
    if cfg.get("control_hz") != 25:
        problems.append("control_hz is not 25")
    if int(cfg.get("max_recording_frames", 0)) < 30:
        problems.append("max_recording_frames is below 30")
    if int(cfg.get("recording_queue_frames", 0)) < 1:
        problems.append("recording_queue_frames is below 1")
    if not cfg.get("contact_follow", False):
        problems.append("contact_follow is off")
    if float(cfg.get("contact_lag_m", 0)) <= 0:
        problems.append("contact_lag_m is not positive")
    if float(cfg.get("gripper_speed_per_s", 0)) < 10:
        problems.append("gripper_speed_per_s is too low for a prompt close")
    result.metrics["config"] = {
        "control_hz": cfg.get("control_hz"),
        "render_profile": cfg.get("render_profile"),
        "sim_device": cfg.get("sim_device"),
        "enable_ccd": cfg.get("enable_ccd"),
        "gripper_speed_per_s": cfg.get("gripper_speed_per_s"),
        "max_recording_frames": cfg.get("max_recording_frames"),
    }

    sys.path[:0] = [str(ROOT / "vr"), str(ROOT / "bundle/RoboDojo")]
    try:
        from robodojo_vr.grip_pair import PRELOAD_M, paired_grip_command
        if PRELOAD_M <= 0:
            problems.append("grip_pair PRELOAD_M is not positive")
        position, velocity, state = paired_grip_command([0.03, 0.03], [0.0, 0.0], None)
        if position[0] != position[1]:
            problems.append("paired jaws do not share one target")
        if not position[0] < 0.03:
            problems.append("a close does not advance past the current opening")
        stalled = {"mean": state["mean"], "attempted": position[0] - 0.002}
        held, speeds, _ = paired_grip_command([state["mean"]] * 2, [0.0, 0.0], stalled)
        if not held[0] < state["mean"]:
            problems.append("a stalled close has no preload")
        if speeds != [0.0, 0.0]:
            problems.append("a stalled close still feeds velocity")
        result.metrics["grip_pair"] = {
            "preload_m": PRELOAD_M,
            "close_target": round(position[0], 5),
            "stalled_target": round(held[0], 5),
        }
    except Exception as exc:
        problems.append("grip_pair check failed: %s: %s" % (type(exc).__name__, exc))

    objects = ROOT / "bundle/RoboDojo/env/scene_manager/objects"
    official = {}
    for name in ("rigid.py", "geometry.py", "dynamic.py", "articulation.py", "table.py", "fluid.py", "garment.py"):
        official[name] = (objects / name).read_text(errors="ignore")
    for name in ("rigid.py", "geometry.py", "dynamic.py", "articulation.py"):
        if "keep_cavity" in official[name]:
            problems.append("%s rewrites authored collision" % name)
    rigid = official["rigid.py"]
    if 'get("static_friction", 0.6)' not in rigid or 'get("dynamic_friction", 1.5)' not in rigid:
        problems.append("rigid friction is not the official static 0.6 / dynamic 1.5 default")
    if "friction_pair" in rigid:
        problems.append("rigid friction is rewritten by friction_pair")
    articulation = official["articulation.py"]
    if "_dof_drive_targets" not in articulation or "ArticulationAction" not in articulation:
        problems.append("articulation drive targets are not pushed back to PhysX")
    table = official["table.py"]
    if 'set_collision_approximation("convexDecomposition")' not in table:
        problems.append("table collision is not the official convexDecomposition")
    if "convexHull" in table:
        problems.append("table collision was rewritten to convexHull")
    if "liquid_fit" in official["fluid.py"] or 'particle_contact_offset", 0.025' not in official["fluid.py"]:
        problems.append("fluid particles are not the official 2.5 cm skin")
    garment = official["garment.py"]
    if "CLOTH_SOLVER_ITERS" in garment or "_thicken_cloth" in garment:
        problems.append("cloth collision was rewritten")
    if 'contact_offset", 0.01' not in garment or "solver_position_iteration_count\", 16" not in garment:
        problems.append("cloth solver is not the official 16 iterations and 1 cm skin")
    result.metrics["collision"] = {
        "table": "convexDecomposition" if 'set_collision_approximation("convexDecomposition")' in table else "other",
        "friction": "official" if 'get("static_friction", 0.6)' in rigid else "local",
        "drive_reset": "_dof_drive_targets" in articulation,
    }

    fluid_source = (ROOT / "bundle/RoboDojo/env/scene_manager/objects/fluid.py").read_text(errors="ignore")
    scene_source = (ROOT / "bundle/RoboDojo/env/scene_manager/scene_manager.py").read_text(errors="ignore")
    has_fluid_cleanup = "clear_particle_attributes" in fluid_source or "_drop_orphan_particle_systems" in scene_source
    if not has_fluid_cleanup:
        problems.append("no particle-system cleanup on task/layout reload")
    if "updateParticlesToUsd" not in fluid_source:
        problems.append("fluid.py no longer turns the particle update flag on")
    if "updateToUsd" not in scene_source and "updateToUsd" not in fluid_source:
        warnings.append("the USD update flags are not reset anywhere")
    result.metrics["fluid_cleanup"] = has_fluid_cleanup

    cook_hits = []
    for path in (ROOT / "bundle/RoboDojo/env/scene_manager").rglob("*.py"):
        text = path.read_text(errors="ignore")
        if "PhysxConvexDecompositionCollisionAPI.Apply" in text or "voxelResolution" in text or "voxels=200000" in text:
            cook_hits.append(str(path.relative_to(ROOT)))
    if cook_hits:
        problems.append("runtime voxel recook: %s" % ", ".join(cook_hits))
    result.metrics["cook_hits"] = cook_hits

    # A new module imported by a bind-mounted scene file is invisible to the
    # running container unless scripts/dev.py also mounts it.
    dev_text = (ROOT / "scripts/dev.py").read_text(errors="ignore")
    missing_mounts = []
    for name in ("rigid", "geometry", "dynamic", "articulation", "table", "fluid", "garment"):
        if "objects/%s.py" % name not in dev_text:
            missing_mounts.append(name)
    if missing_mounts:
        problems.append("loaders not mounted by scripts/dev.py: %s" % ", ".join(missing_mounts))
    result.metrics["hot_mount_check"] = missing_mounts

    # Operational entry audit: ./vr-teleop.sh start must load every fix.
    vrsh = (ROOT / "vr.sh").read_text(errors="ignore")
    teleop = (ROOT / "vr-teleop.sh").read_text(errors="ignore")
    entry_problems = []
    if "host_input" not in vrsh or "robodojo_vr_input" not in vrsh:
        entry_problems.append("vr.sh input does not put host_input on PYTHONPATH")
    if "--source real" not in teleop:
        entry_problems.append("vr-teleop.sh does not start the real input")
    if "ROOT / 'vr'" not in dev_text or "ROOT / 'config'" not in dev_text:
        entry_problems.append("scripts/dev.py does not mount the vr and config directories")
    hot = [
        "bundle/RoboDojo/task/RoboDojo/config/_task.yml",
        "bundle/RoboDojo/task/RoboDojo/tasks/pour_liquid_into_cup.py",
        "bundle/RoboDojo/task/RoboDojo/tasks/pour_liquid_into_cup_random.py",
        "bundle/RoboDojo/task/RoboDojo/tasks/swap_T.py",
        "bundle/RoboDojo/task/RoboDojo/tasks/store_laptop_and_headphones.py",
        "bundle/RoboDojo/task/RoboDojo/tasks/store_laptop_and_headphones_random.py",
        "bundle/RoboDojo/env/reward_manager/func_parser.py",
        "bundle/RoboDojo/env/reward_manager/reward_manager.py",
        "bundle/RoboDojo/env/scene_manager/scene_manager.py",
        "bundle/RoboDojo/env/scene_manager/layout_manager.py",
        "bundle/RoboDojo/env/scene_manager/objects/rigid.py",
        "bundle/RoboDojo/env/scene_manager/objects/articulation.py",
        "bundle/RoboDojo/env/scene_manager/objects/link_pose.py",
        "bundle/RoboDojo/env/scene_manager/objects/geometry.py",
        "bundle/RoboDojo/env/scene_manager/objects/table.py",
        "bundle/RoboDojo/env/scene_manager/objects/garment.py",
        "bundle/RoboDojo/env/scene_manager/objects/cavity.py",
        "bundle/RoboDojo/env/scene_manager/objects/liquid_fit.py",
        "bundle/RoboDojo/env/scene_manager/objects/fluid.py",
        "bundle/RoboDojo/env/scene_manager/objects/dynamic.py",
        "bundle/RoboDojo/env/scene_manager/objects/material_fit.py",
        "bundle/RoboDojo/env/description_manager/desc_manager.py",
    ]
    unmounted = [rel for rel in hot if (ROOT / rel).exists() and rel not in dev_text]
    if unmounted:
        entry_problems.append("runtime files not loaded by vr-teleop.sh: " + ", ".join(unmounted))
    result.metrics["entry_check"] = entry_problems
    problems.extend(entry_problems)

    stale_docs = []
    stale_phrases = ("断流超过 200ms", "200ms 过期")
    for rel in ("README.md", "docs/protocol.md", "docs/VR使用说明.md"):
        path = ROOT / rel
        if not path.exists():
            continue
        text = path.read_text(errors="ignore")
        if any(phrase in text for phrase in stale_phrases):
            stale_docs.append(rel)
    if stale_docs:
        problems.append("stale 200ms input-staleness text in %s" % ", ".join(stale_docs))
    result.metrics["stale_docs"] = stale_docs

    git = git_info()
    result.metrics["git"] = git
    if git.get("dirty"):
        warnings.append("working tree has %s changed paths" % git.get("changed"))

    if problems:
        return result.fail("; ".join(problems + warnings)).done()
    return result.pass_("; ".join(warnings) or "config and policy checks passed").done()


def gate_unit(args):
    result = Result("unit")
    modules = [name for name in HOST_TEST_MODULES if (ROOT / "tests" / (name + ".py")).exists()]
    if not modules:
        return result.fail("no host test modules found").done()
    code, out, seconds = sh([sys.executable, "-B", "-m", "unittest"] + modules + ["-q"],
                            cwd=ROOT / "tests", timeout=args.unit_timeout)
    host = parse_unittest(out)
    result.metrics["host"] = host
    result.metrics["host_seconds"] = round(seconds, 2)
    result.evidence.append(out[-2000:])
    if code != 0 or not host["ok"]:
        return result.fail("host tests failed: %s" % out.strip().splitlines()[-1:]).done()

    input_root = ROOT / "host_input"
    if (input_root / "tests" / "test_input.py").exists():
        env = {**os.environ,
               "PYTHONPATH": str(input_root) + os.pathsep + str(input_root / "tests")}
        code, out, seconds = sh([sys.executable, "-B", "-m", "unittest", "test_input", "-q"],
                                cwd=input_root, env=env, timeout=args.unit_timeout)
        bridge = parse_unittest(out)
        result.metrics["bridge"] = bridge
        result.metrics["bridge_seconds"] = round(seconds, 2)
        result.evidence.append(out[-1500:])
        if code != 0 or not bridge["ok"]:
            return result.fail("input bridge tests failed: %s" % out.strip().splitlines()[-1:]).done()

    if not docker_available() or not image_exists(args.image):
        result.metrics["container"] = {"skipped": "docker image %s not available" % args.image}
        return result.pass_("host tests passed; container suite skipped").done()
    cmd = [
        "docker", "run", "--rm", "--workdir", "/devsrc/tests",
        "--mount", "type=bind,src=%s,dst=/devsrc,readonly" % ROOT,
        "--entrypoint", "/opt/conda/envs/robodojo/bin/python", args.image,
        "-B", "-m", "unittest", "discover", "-s", ".", "-q",
    ]
    code, out, seconds = sh(cmd, timeout=args.unit_timeout)
    suite = parse_unittest(out)
    result.metrics["container"] = suite
    result.metrics["container_seconds"] = round(seconds, 2)
    result.evidence.append(out[-2000:])
    if code != 0 or not suite["ok"]:
        return result.fail("container tests failed: %s" % out.strip().splitlines()[-1:]).done()
    return result.pass_("host and container suites passed").done()


def start_sim(args, run_name, record):
    log = ROOT / "output" / (run_name + ".log")
    if log.exists():
        raise RuntimeError("output log already exists: %s" % log)
    stdout_path = ROOT / "output" / (run_name + ".stdout.log")
    cmd = [str(ROOT / "vr.sh"), "sim", "--headless", "--task", args.task,
           "--seed", str(args.seed), "--layouts", args.layouts, "--run", run_name,
           "--seconds", str(int(args.mock_duration + args.soak_duration + 300))]
    if not record:
        cmd += ["--benchmark", "--no-record"]
    else:
        cmd += ["--purpose", "diagnostic"]
    handle = stdout_path.open("w")
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=handle, stderr=subprocess.STDOUT,
                            start_new_session=True)
    return proc, log, handle


def stop_sim(run_name):
    container = "rdvr-dev-" + run_name
    code, out, _ = sh(["docker", "stop", "-t", "30", container], timeout=60)
    return code == 0, out.strip()


def wait_sim_ready(proc, log, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if log.exists() and wait_for_event(log, "scene_ready", 0.1):
            return True
        if proc.poll() is not None:
            return False
        time.sleep(1.0)
    return False


def validate_recording(run_dir, image):
    report = run_dir / "validation.json"
    cmd = [
        "docker", "run", "--rm",
        "--mount", "type=bind,src=%s,dst=/data" % run_dir,
        "--mount", "type=bind,src=%s,dst=/devsrc,readonly" % ROOT,
        "--workdir", "/devsrc",
        "--entrypoint", "/opt/conda/envs/robodojo/bin/python", image,
        "scripts/validate_recording.py", "/data", "--report", "/data/validation.json",
        "--require-motion",
    ]
    code, out, _ = sh(cmd, timeout=300)
    data = None
    if report.exists():
        try:
            data = json.loads(report.read_text())
        except ValueError:
            data = None
    return code, out, data


def gate_mock(args):
    result = Result("mock")
    existing = active_sim_containers()
    if existing:
        return result.skip("another simulator is running: %s" % ", ".join(existing)).done()
    if not image_exists(args.image):
        return result.skip("docker image %s is not available" % args.image).done()
    restart_input = False
    pid = real_input_running()
    if pid:
        if not args.take_over_input:
            return result.skip("real input bridge %d is running; use --take-over-input" % pid).done()
        stopped, why = stop_real_input()
        if not stopped:
            return result.fail("cannot free the input stream: %s" % why).done()
        result.evidence.append(why)
        restart_input = True
    run_name = args.run + "_mock"
    proc = handle = None
    try:
        proc, log, handle = start_sim(args, run_name, record=True)
        if not wait_sim_ready(proc, log, args.startup_timeout):
            return result.fail("mock scene did not become ready; see %s" % log).done()
        report_path = Path(args.report_dir) / "exercise.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        code, out, seconds = sh([
            sys.executable, "-B", str(ROOT / "scripts/exercise.py"),
            "--duration", str(args.mock_duration), "--report", str(report_path),
        ], timeout=args.mock_duration + 240)
        result.metrics["exercise_seconds"] = round(seconds, 2)
        result.evidence.append(out[-2000:])
        if code != 0:
            return result.fail("mock exercise failed: %s" % out.strip().splitlines()[-1:]).done()
        try:
            exercise = json.loads(report_path.read_text())
        except (OSError, ValueError):
            exercise = {}
        if not exercise.get("passed"):
            return result.fail("exercise did not report passed").done()
        deadline = time.monotonic() + 180
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(1.0)
        if proc.poll() is None:
            stop_sim(run_name)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.terminate()

        run_dir = ROOT / "output" / run_name
        meta = run_dir / "meta.jsonl"
        rows = read_jsonl(meta)
        result.metrics["episodes"] = len(rows)
        if not rows:
            return result.fail("no committed episode in %s" % meta).done()
        code, out, data = validate_recording(run_dir, args.image)
        result.evidence.append(out[-2000:])
        result.metrics["recording_validation"] = (data or {}).get("passed")
        if code != 0 or not (data or {}).get("passed"):
            return result.fail("recording validation failed: %s" % out.strip().splitlines()[-1:]).done()

        perf = {}
        perf_path = run_dir / "performance.json"
        if perf_path.exists():
            perf = json.loads(perf_path.read_text())
        result.metrics.update({
            "control_hz": perf.get("control_hz_active"),
            "rtf": perf.get("rtf_active"),
            "action_p95_ms": perf.get("action_latency_p95_ms"),
            "rss_start_mb": perf.get("rss_start_mb"),
            "rss_baseline_mb": perf.get("rss_baseline_mb"),
            "rss_peak_mb": perf.get("rss_peak_mb"),
            "rss_end_mb": perf.get("rss_end_mb"),
            "queue_peak": perf.get("recording_queue_peak"),
        })
        log_scan = scan_log(log)
        result.metrics["log"] = log_scan
        failures = []
        for token in FORBIDDEN_LOG_LINES:
            if log_scan.get(token):
                failures.append("%s x%d" % (token, log_scan[token]))
        if log_scan.get("recording_backpressure"):
            failures.append("recording backpressure x%d" % log_scan["recording_backpressure"])
        if log_scan.get("cavity_sdf") or log_scan.get("collision_hull") or log_scan.get("collision_coarse"):
            failures.append("authored collision was rewritten: %s" % {
                key: log_scan.get(key) for key in ("cavity_sdf", "collision_hull", "collision_coarse")
            })
        if args.min_hz and (perf.get("control_hz_active") or 0) < args.min_hz:
            failures.append("control_hz %.2f below --min-hz %.2f" % (
                perf.get("control_hz_active") or 0, args.min_hz))
        start_rss = perf.get("rss_baseline_mb") or perf.get("rss_start_mb")
        peak_rss = perf.get("rss_peak_mb")
        if start_rss and peak_rss and peak_rss - start_rss > args.max_rss_growth_mb:
            failures.append("RSS grew %.0f MB (limit %.0f)" % (
                peak_rss - start_rss, args.max_rss_growth_mb))
        if failures:
            return result.fail("; ".join(failures)).done()
        return result.pass_("mock collection and recording validation passed").done()
    except Exception as exc:
        return result.fail("%s: %s" % (type(exc).__name__, exc)).done()
    finally:
        try:
            if handle is not None:
                handle.close()
        except Exception:
            pass
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=10)
            except Exception:
                pass
        if "rdvr-dev-" + run_name in active_sim_containers():
            stop_sim(run_name)
        restore_input_if_needed(restart_input, result)


def input_pid_path():
    return ROOT / "logs" / "teleop-input.pid"


def real_input_running():
    path = input_pid_path()
    if not path.exists():
        return None
    try:
        pid = int(path.read_text().strip())
    except (OSError, ValueError):
        return None
    try:
        cmdline = Path("/proc/%d/cmdline" % pid).read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
    except OSError:
        return None
    return pid if "robodojo_vr_input" in cmdline else None


def restore_input_if_needed(restart, result):
    if not restart:
        return
    try:
        start_real_input()
        result.metrics["input_restored"] = True
    except Exception as exc:
        result.metrics["input_restored"] = False
        result.evidence.append("input restart failed: %s: %s" % (type(exc).__name__, exc))


def stop_real_input():
    path = input_pid_path()
    if not path.exists():
        return False, "no logs/teleop-input.pid"
    try:
        pid = int(path.read_text().strip())
    except ValueError:
        return False, "invalid logs/teleop-input.pid"
    try:
        cmdline = Path("/proc/%d/cmdline" % pid).read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
    except OSError:
        return False, "pid %d is not running" % pid
    if "robodojo_vr_input" not in cmdline:
        return False, "pid %d is not the input bridge: %s" % (pid, cmdline[:120])
    os.kill(pid, 15)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if not Path("/proc/%d" % pid).exists():
            return True, "stopped input bridge %d" % pid
        time.sleep(0.2)
    return False, "input bridge %d did not exit" % pid


def start_real_input():
    log = ROOT / "logs" / "teleop-input.loop.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    handle = log.open("a")
    proc = subprocess.Popen([str(ROOT / "vr.sh"), "input", "--source", "real"],
                            cwd=str(ROOT), stdout=handle, stderr=subprocess.STDOUT,
                            start_new_session=True)
    input_pid_path().write_text(str(proc.pid) + "\n")
    return proc, handle


def gate_live(args):
    result = Result("live")
    if not port_open(OPERATOR_PORT):
        return result.skip("no simulator on 127.0.0.1:%d" % OPERATOR_PORT).done()
    try:
        status = operator_command("status", timeout=20)
    except Exception as exc:
        return result.skip("operator status failed: %s" % exc).done()
    had_input = bool(status.get("input_connected"))
    restored = False
    if had_input:
        if not args.take_over_input:
            return result.skip("a real input bridge is connected; rerun with --take-over-input").done()
        stopped, why = stop_real_input()
        if not stopped:
            return result.fail("cannot free the input stream: %s" % why).done()
        result.evidence.append(why)
    outcome = ("pass", "right-arm and gripper live checks passed")
    try:
        checks = (
            ("right_arm", str(ROOT / "scripts/check_right_arm.py"), 180),
            ("gripper", str(ROOT / "scripts/check_gripper_chatter.py"), 240),
        )
        for name, script, timeout in checks:
            if not Path(script).exists():
                result.metrics[name] = {"skipped": "missing"}
                continue
            code, out, seconds = sh([sys.executable, "-B", script], timeout=timeout)
            passed = code == 0
            result.metrics[name] = {"passed": passed, "code": code, "seconds": round(seconds, 2)}
            if name == "gripper":
                # Record the grasp observation even when the check fails.
                try:
                    grasp = json.loads(Path("/tmp/check_gripper_chatter.json").read_text())
                    result.metrics["gripper_grasp"] = {
                        "means_min_mm": round(1000 * min(grasp.get("means") or [0]), 2),
                        "means_max_mm": round(1000 * max(grasp.get("means") or [0]), 2),
                        "gaps_max_mm": round(1000 * max(grasp.get("gaps") or [0]), 2),
                        "flips": grasp.get("flips"),
                        "object": grasp.get("object"),
                    }
                except (OSError, ValueError):
                    result.metrics["gripper_grasp"] = {"missing": "no /tmp/check_gripper_chatter.json"}
            result.evidence.append(out[-1500:])
            if not passed:
                outcome = ("fail", "%s check failed: %s" % (
                    name, " / ".join(out.strip().splitlines()[-2:])))
                break
    except Exception as exc:
        outcome = ("fail", "%s: %s" % (type(exc).__name__, exc))
    finally:
        if args.take_over_input and had_input:
            try:
                bridge, handle = start_real_input()
                try:
                    deadline = time.monotonic() + 30
                    while time.monotonic() < deadline:
                        try:
                            if operator_command("status", timeout=5).get("input_connected"):
                                restored = True
                                break
                        except Exception:
                            pass
                        time.sleep(0.5)
                finally:
                    handle.close()
            except Exception as exc:
                result.evidence.append("input restart failed: %s: %s" % (type(exc).__name__, exc))
        result.metrics["input_restored"] = restored
    if outcome[0] == "fail":
        return result.fail(outcome[1]).done()
    if args.take_over_input and had_input and not restored:
        return result.fail("input bridge was stopped but did not reconnect").done()
    return result.pass_(outcome[1]).done()


def gate_soak(args):
    result = Result("soak")
    existing = active_sim_containers()
    if existing:
        return result.skip("another simulator is running: %s" % ", ".join(existing)).done()
    if not image_exists(args.image):
        return result.skip("docker image %s is not available" % args.image).done()
    restart_input = False
    pid = real_input_running()
    if pid:
        if not args.take_over_input:
            return result.skip("real input bridge %d is running; use --take-over-input" % pid).done()
        stopped, why = stop_real_input()
        if not stopped:
            return result.fail("cannot free the input stream: %s" % why).done()
        result.evidence.append(why)
        restart_input = True
    run_name = args.run + "_soak"
    proc = handle = input_proc = input_handle = None
    samples = []
    try:
        proc, log, handle = start_sim(args, run_name, record=False)
        if not wait_sim_ready(proc, log, args.startup_timeout):
            return result.fail("soak scene did not become ready; see %s" % log).done()
        input_log = ROOT / "logs" / (run_name + "-input.log")
        input_log.parent.mkdir(parents=True, exist_ok=True)
        input_handle = input_log.open("w")
        input_proc = subprocess.Popen(
            [str(ROOT / "vr.sh"), "input", "--source", "mock"],
            cwd=str(ROOT), stdout=input_handle, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.monotonic() + 60
        connected = False
        while time.monotonic() < deadline:
            try:
                if operator_command("status", timeout=10).get("input_connected"):
                    connected = True
                    break
            except Exception:
                pass
            time.sleep(0.5)
        if not connected:
            return result.fail("mock input did not connect").done()
        try:
            operator_command("resume", timeout=20)
        except Exception as exc:
            return result.fail("resume failed: %s" % exc).done()
        started = time.monotonic()
        switches = 0
        switch_failures = 0
        switch_seconds = []
        switch_errors = []
        status_timeouts = 0
        last_ok_status = time.monotonic()
        max_status_gap = 0.0
        next_switch = started + args.switch_interval
        switch_tasks = [name.strip() for name in (args.switch_tasks or "").split(",") if name.strip()]
        switch_tasks_done = []
        while time.monotonic() - started < args.soak_duration:
            if args.switch_count > switches and time.monotonic() >= next_switch:
                # A task switch rebuilds the scene; one command at a time.
                switch_start = time.monotonic()
                label = "next"
                try:
                    if switch_tasks:
                        label = switch_tasks[switches % len(switch_tasks)]
                        operator_command("select", timeout=args.switch_timeout,
                                         task=label, seed=args.seed, layout=0)
                    else:
                        operator_command("next", timeout=args.switch_timeout)
                    switch_tasks_done.append(label)
                except Exception as exc:
                    switch_failures += 1
                    switch_errors.append("%s: %s" % (label, exc))
                    break
                for _ in range(8):
                    try:
                        if operator_command("status", timeout=10).get("phase") == "running":
                            break
                        operator_command("resume", timeout=20)
                    except Exception:
                        pass
                    time.sleep(0.5)
                else:
                    switch_failures += 1
                    switch_errors.append("did not return to running after next")
                    break
                switches += 1
                switch_seconds.append(round(time.monotonic() - switch_start, 1))
                next_switch = time.monotonic() + args.switch_interval
                # A scene rebuild legitimately blocks status; do not count it
                # as a stalled main thread.
                last_ok_status = time.monotonic()
            try:
                status = operator_command("status", timeout=15)
                last_ok_status = time.monotonic()
            except Exception as exc:
                status_timeouts += 1
                samples.append({"t": round(time.monotonic() - started, 1), "error": str(exc)})
                max_status_gap = max(max_status_gap, time.monotonic() - last_ok_status)
                if max_status_gap > 10:
                    break
                continue
            max_status_gap = max(max_status_gap, time.monotonic() - last_ok_status)
            timing = status.get("timing") or {}
            samples.append({
                "t": round(time.monotonic() - started, 1),
                "hz": timing.get("wall_control_hz"),
                "frames": status.get("frames"),
                "phase": status.get("phase"),
                "reason": status.get("reason"),
            })
            time.sleep(max(1.0, args.sample_interval))
        try:
            operator_command("quit", timeout=60)
        except Exception:
            pass
        deadline = time.monotonic() + 120
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(1.0)
        if proc.poll() is None:
            stop_sim(run_name)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.terminate()

        run_dir = ROOT / "output" / run_name
        perf = {}
        perf_path = run_dir / "performance.json"
        if perf_path.exists():
            perf = json.loads(perf_path.read_text())
        hz_values = [float(row["hz"]) for row in samples if row.get("hz")]
        drift_info = drift(hz_values)
        log_scan = scan_log(log)
        result.metrics.update({
            "samples": len(samples),
            "control_hz": perf.get("control_hz_active"),
            "rtf": perf.get("rtf_active"),
            "rate_first_last": drift_info,
            "rss_start_mb": perf.get("rss_start_mb"),
            "rss_baseline_mb": perf.get("rss_baseline_mb"),
            "rss_peak_mb": perf.get("rss_peak_mb"),
            "rss_end_mb": perf.get("rss_end_mb"),
            "switches": switches,
            "switch_failures": switch_failures,
            "switch_seconds": switch_seconds,
            "switch_errors": switch_errors,
            "switch_tasks": switch_tasks_done,
            "status_timeouts": status_timeouts,
            "max_status_gap_s": round(max_status_gap, 1),
            "log": log_scan,
            "last": samples[-3:],
        })
        failures = []
        for token in FORBIDDEN_LOG_LINES:
            if log_scan.get(token):
                failures.append("%s x%d" % (token, log_scan[token]))
        if log_scan.get("recording_backpressure"):
            failures.append("recording backpressure x%d" % log_scan["recording_backpressure"])
        if switch_failures:
            failures.append("task/layout switch failed x%d: %s" % (switch_failures, switch_errors[-2:]))
        if args.switch_count and switches < args.switch_count:
            failures.append("only %d/%d switches completed" % (switches, args.switch_count))
        if status_timeouts:
            failures.append("status timed out x%d (max gap %.1fs)" % (status_timeouts, max_status_gap))
        if max_status_gap > 10:
            failures.append("no fresh status for %.1fs" % max_status_gap)
        if drift_info and drift_info["fraction"] is not None and \
                drift_info["fraction"] < -abs(args.max_drift_fraction):
            failures.append("control rate drifted %.1f%% (limit %.0f%%)" % (
                100 * drift_info["fraction"], 100 * args.max_drift_fraction))
        start_rss = perf.get("rss_baseline_mb") or perf.get("rss_start_mb")
        peak_rss = perf.get("rss_peak_mb")
        if start_rss and peak_rss and peak_rss - start_rss > args.max_rss_growth_mb:
            failures.append("RSS grew %.0f MB (limit %.0f)" % (
                peak_rss - start_rss, args.max_rss_growth_mb))
        if failures:
            return result.fail("; ".join(failures)).done()
        return result.pass_("soak stayed stable for %.0fs" % args.soak_duration).done()
    except Exception as exc:
        return result.fail("%s: %s" % (type(exc).__name__, exc)).done()
    finally:
        for handle_obj in (input_handle, handle):
            try:
                if handle_obj is not None:
                    handle_obj.close()
            except Exception:
                pass
        if input_proc is not None and input_proc.poll() is None:
            try:
                input_proc.terminate()
                input_proc.wait(timeout=10)
            except Exception:
                pass
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=10)
            except Exception:
                pass
        if "rdvr-dev-" + run_name in active_sim_containers():
            stop_sim(run_name)
        restore_input_if_needed(restart_input, result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gates", default="static,unit",
                        help="comma list: static,unit,mock,live,soak,all (default static,unit)")
    parser.add_argument("--run", default=None, help="run name prefix (default vr_loop_<timestamp>)")
    parser.add_argument("--task", default="stack_bowls")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--layouts", default="0")
    parser.add_argument("--report-dir", default=None)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--mock-duration", type=float, default=10)
    parser.add_argument("--soak-duration", type=float, default=300)
    parser.add_argument("--sample-interval", type=float, default=5)
    parser.add_argument("--switch-count", type=int, default=0,
                        help="task/layout switches during soak (20 for a freeze check)")
    parser.add_argument("--switch-tasks", default="",
                        help="comma list of tasks to select during soak (default: next layout)")
    parser.add_argument("--switch-interval", type=float, default=60,
                        help="seconds between soak switches")
    parser.add_argument("--switch-timeout", type=float, default=180,
                        help="timeout for one next/reset command")
    parser.add_argument("--startup-timeout", type=float, default=300)
    parser.add_argument("--unit-timeout", type=float, default=300)
    parser.add_argument("--min-hz", type=float, default=0,
                        help="fail the mock gate below this control rate (0 = report only)")
    parser.add_argument("--max-rss-growth-mb", type=float, default=4096)
    parser.add_argument("--max-drift-fraction", type=float, default=0.2)
    parser.add_argument("--strict", action="store_true", help="a skipped gate is a failure")
    parser.add_argument("--take-over-input", action="store_true",
                        help="live gate may stop and restart logs/teleop-input.pid")
    args = parser.parse_args(argv)
    if args.run is None:
        args.run = "vr_loop_" + time.strftime("%Y%m%d_%H%M%S")
    args.report_dir = Path(args.report_dir or (ROOT / "reports" / "validate-loop" / args.run))
    selected = [name.strip() for name in args.gates.split(",") if name.strip()]
    if "all" in selected:
        selected = ["static", "unit", "mock", "live", "soak"]
    known = {
        "static": gate_static,
        "unit": gate_unit,
        "mock": gate_mock,
        "live": gate_live,
        "soak": gate_soak,
    }
    unknown = [name for name in selected if name not in known]
    if unknown:
        parser.error("unknown gates: %s" % ", ".join(unknown))
    started = datetime.now().isoformat(timespec="seconds")
    results = []
    for name in selected:
        print("[validate] %s ..." % name, flush=True)
        result = known[name](args)
        results.append(result)
        print("[validate] %-6s %-4s %6.1fs %s" % (name, result.status, result.seconds, result.reason), flush=True)
    payload = write_report(args.report_dir, results, args, started)
    print("\n%-8s %-5s %-7s %s" % ("gate", "state", "seconds", "detail"))
    for item in payload["gates"]:
        print("%-8s %-5s %7.1f  %s" % (item["gate"], item["status"], item["seconds"], item["reason"][:110]))
    print("\nreport: %s" % (args.report_dir / "REPORT.md"))
    failures = [item for item in results if item.status == "fail"]
    skips = [item for item in results if item.status == "skip"]
    if failures:
        return 1
    if skips and args.strict:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
