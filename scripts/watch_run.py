"""Bounded host-side resource sampling; never starts or stops the simulator."""
import argparse
import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def command(args, timeout=3):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return {"returncode": result.returncode, "stdout": result.stdout[-12000:],
                "stderr": result.stderr[-2000:]}
    except subprocess.TimeoutExpired:
        return {"timeout": True, "command": args[0]}
    except OSError as exc:
        return {"error": str(exc), "command": args[0]}


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError as exc:
        return "unavailable: " + str(exc)


def memory_info(text):
    return {key: int(value.split()[0]) for line in text.splitlines() if ":" in line
            for key, value in [line.split(":", 1)]
            if key in ("MemAvailable", "MemTotal", "SwapTotal", "SwapFree")}


def heartbeat_status(path, now_ns):
    try:
        value = json.loads(Path(path).read_text())
        progress = value.get("main_progress_monotonic_ns", value["monotonic_ns"])
        age = (now_ns - progress) / 1e9
        expected = max([15] + [entry.get("timeout_s", 30)
                       for stack in value.get("active", {}).values() for entry in stack])
        return {"age_s": age, "stalled": age > expected, "data": value}
    except (OSError, ValueError, KeyError) as exc:
        return {"unavailable": str(exc)}


def process_info(pid):
    result = {}
    path = Path("/proc") / str(pid)
    status = read(path / "status")
    result["status"] = [line for line in status.splitlines()
                        if line.startswith(("State:", "VmRSS:", "VmHWM:", "Threads:"))]
    group = read(path / "cgroup")
    for line in group.splitlines():
        if line.startswith("0::"):
            directory = Path("/sys/fs/cgroup") / line[3:].lstrip("/")
            result["cgroup"] = {name: read(directory / name) for name in (
                "memory.current", "memory.peak", "memory.events", "memory.swap.current", "memory.stat")}
    return result


def snapshot(container, run):
    inspect = command(["docker", "inspect", "--format", "{{json .State}}", container])
    row = {"time": datetime.datetime.now().astimezone().isoformat(),
           "monotonic_ns": time.monotonic_ns(), "boot_id": read("/proc/sys/kernel/random/boot_id"),
           "memory_kib": memory_info(read("/proc/meminfo")),
           "pressure": {name: read("/proc/pressure/" + name) for name in ("cpu", "memory", "io")},
           "container": inspect,
           "heartbeat": heartbeat_status(run / "diagnostics/heartbeat.json", time.monotonic_ns()),
           "gpu": command(["nvidia-smi", "--query-gpu=memory.used,memory.total,temperature.gpu,power.draw,utilization.gpu",
                           "--format=csv,noheader,nounits"])}
    if inspect.get("returncode") == 0:
        try:
            state = json.loads(inspect["stdout"])
            row["state"] = state
            if state["Pid"]:
                row.update(process_info(state["Pid"]))
        except (KeyError, ValueError) as exc:
            row["state_error"] = str(exc)
    return row


def stall_evidence(row, container):
    evidence = {"time": row["time"], "heartbeat": row["heartbeat"],
                "kernel": command(["journalctl", "-k", "--since", "-3min", "-n", "80", "--no-pager"]),
                "processes": command(["docker", "top", container, "-eo", "pid,ppid,stat,comm"])}
    pid = row.get("state", {}).get("Pid")
    if pid:
        tasks = Path(f"/proc/{pid}/task")
        try:
            evidence["threads"] = [{"tid": p.name, "comm": read(p / "comm"),
                                     "wchan": read(p / "wchan"), "stack": read(p / "stack")}
                                    for p in list(tasks.iterdir())[:256]]
        except OSError as exc:
            evidence["threads_error"] = str(exc)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--container", required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=900)
    parser.add_argument("--interval", type=float, default=2)
    args = parser.parse_args()
    if not 0 < args.interval <= 60 or not 0 < args.duration <= 7200:
        parser.error("interval must be 0..60 and duration 0..7200 seconds")
    args.report_dir.mkdir(parents=True, exist_ok=True)
    tag = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = args.report_dir / ("resources_" + tag + ".jsonl")
    stop = [False]
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.__setitem__(0, True))
    started, seen, captured = time.monotonic(), False, False
    print(str(path), flush=True)
    with path.open("x") as stream:
        while not stop[0] and time.monotonic() - started < args.duration:
            tick = time.monotonic()
            row = snapshot(args.container, args.run_dir)
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            if row.get("state", {}).get("Running"):
                seen = True
            elif seen and row["container"].get("returncode") is not None:
                break
            if row["heartbeat"].get("stalled") and not captured:
                evidence = args.report_dir / ("stall_" + tag + ".json")
                with evidence.open("x") as f:
                    json.dump(stall_evidence(row, args.container), f, indent=2)
                    f.flush()
                    os.fsync(f.fileno())
                captured = True
                print("Stall evidence: " + str(evidence), flush=True)
            time.sleep(max(0, args.interval - (time.monotonic() - tick)))


if __name__ == "__main__":
    main()
