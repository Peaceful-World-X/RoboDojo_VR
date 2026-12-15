#!/usr/bin/env python3
"""Repeatable host verification; starts only host services and stops its children."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import socket
import subprocess
import time


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def stop_process(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def run(command, log_path, cwd=None, timeout=30):
    with log_path.open("w") as output:
        process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT,
                                   cwd=cwd, start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            stop_process(process)
            raise RuntimeError(f"Timed out; inspect {log_path}")
    if code:
        raise RuntimeError(f"Command failed ({code}); inspect {log_path}")


def wait_port(port, process):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Service exited with {process.returncode}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise RuntimeError(f"Port {port} did not become ready")


def events(path):
    result = []
    decoder = json.JSONDecoder()
    for line in path.read_text().splitlines():
        start = line.find('{"event":')
        if start >= 0:
            try:
                result.append(decoder.raw_decode(line[start:])[0])
            except json.JSONDecodeError:
                continue
    return result


def verify(root):
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    python = str(root / "envs/xrbt-input/bin/python")
    component = Path(__file__).resolve().parent
    sdk = component.parent / "host_source/XRoboToolkit-Teleop-Sample-Python/dependencies/XRoboToolkit-PC-Service-Pybind-src"
    run([python, "-m", "unittest", "discover", "-s", str(component / "tests"), "-v"],
        logs / "python-tests.log", component)
    test_directories = list((sdk / "build").rglob("CTestTestfile.cmake"))
    if len(test_directories) != 1:
        raise RuntimeError("Expected one SDK CTest build directory")
    run(["ctest", "--test-dir", str(test_directories[0].parent), "--output-on-failure"], logs / "native-parser-tests.log")
    run([python, str(component / "tests/native_sdk_check.py"), str(root / "build/pc-service/sdk_fixture")],
        logs / "native-callback-tests.log")
    for port in (60061, 60062):
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", port))
            except OSError as exc:
                raise RuntimeError(f"Port {port} is already in use; stop your host VR session before verification") from exc
    with (logs / "pc-service-live.log").open("w") as output:
        process = subprocess.Popen([str(root / "vr_host.sh"), "service"], stdout=output,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            wait_port(60061, process)
            run([str(root / "vr_host.sh"), "monitor", "--duration", "3"], logs / "real-sdk-monitor.log")
        finally:
            stop_process(process)
    capture = logs / "mock-inputs.jsonl"
    if capture.exists():
        capture.unlink()
    with (logs / "mock-receiver.log").open("w") as output:
        process = subprocess.Popen([str(root / "vr_host.sh"), "mock", "--host", "127.0.0.1", "--port", "60062", "--capture", str(capture),
                                    "--reset-every", "0.8"], stdout=output,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            wait_port(60062, process)
            run([str(root / "vr_host.sh"), "bridge", "--host", "127.0.0.1", "--port", "60062", "--source", "mock", "--duration", "3"], logs / "mock-bridge.log")
        finally:
            stop_process(process)
    packets = [json.loads(line) for line in capture.read_text().splitlines()]
    if len(packets) < 100 or not all(packet["source"] == "mock" for packet in packets):
        raise RuntimeError("Synthetic CLI chain did not deliver enough correctly labeled frames")
    summaries = [event for event in events(logs / "mock-bridge.log") if event["event"] == "input_summary"]
    if len(summaries) != 1 or summaries[0]["accepted"] < 100 or summaries[0]["robot_actions_executed"] != 0:
        raise RuntimeError("Missing valid CLI summary")
    monitor = [event for event in events(logs / "real-sdk-monitor.log") if event["event"] == "input_status"]
    if not monitor:
        raise RuntimeError("Real SDK monitor did not report state")
    import xrobotoolkit_sdk
    from importlib.metadata import version
    dependency_checks = {}
    for path in (root / "pc-service/RoboticsServiceProcess", Path(xrobotoolkit_sdk._native.__file__)):
        result = subprocess.run(["ldd", str(path)], capture_output=True, text=True, check=True)
        if "not found" in result.stdout:
            raise RuntimeError(f"Missing native dependency: {path}")
        dependency_checks[str(path)] = result.stdout
    (logs / "dynamic-dependencies.json").write_text(json.dumps(dependency_checks, indent=2))
    delays = sorted((packet["mock_received_monotonic_ns"] - packet["received_monotonic_ns"]) / 1e6 for packet in packets)
    report = {
        "scope": "host_vr_phase_one", "architecture": platform.machine(),
        "python": platform.python_version(), "sdk_version": version("xrobotoolkit_sdk"),
        "input_version": version("robodojo-vr-input"),
        "python_tests": "passed", "native_parser_tests": "passed", "native_callback_tests": "passed",
        "real_pc_service_sdk_connection": "passed", "synthetic_cli_chain": "passed",
        "synthetic_packets": len(packets), "synthetic_episodes": len({packet["episode_id"] for packet in packets}),
        "synthetic_sdk_to_mock_p95_ms": round(delays[min(len(delays) - 1, int(len(delays) * 0.95))], 3),
        "device_connected_observed": any(event["connected"] for event in monitor),
        "real_headset_verified": False, "real_headset_status": "pending_operator_test",
        "robot_actions_executed": 0, "simulation_latency_verified": False,
        "native_dependencies": "resolved", "boot_autostart_configured": False,
        "artifacts": {path.name: digest(path) for path in sorted((root / "artifacts").glob("*.whl"))},
        "sdk_library_sha256": digest(root / "sdk/libPXREARobotSDK.so"),
        "installer_sha256": {path.name: digest(path) for path in (root / "downloads").glob("Miniconda*.sh")},
        "build_versions": subprocess.check_output(["pkg-config", "--modversion", "Qt6Core", "grpc++", "protobuf"], text=True).splitlines(),
        "source_files_sha256": {str(path.relative_to(component)): digest(path)
                                for path in sorted(component.rglob("*"))
                                if path.is_file() and (path.suffix in (".py", ".sh", ".cpp", ".toml") or path.name == "CMakeLists.txt")
                                and "__pycache__" not in path.parts and "build" not in path.parts},
    }
    baseline = root / "artifacts/expected_simulation_hashes.json"
    if baseline.exists():
        expected = json.loads(baseline.read_text())
        report["simulation_source_unchanged"] = all(digest(path) == value for path, value in expected.items())
        if not report["simulation_source_unchanged"]:
            raise RuntimeError("Simulation source differs from the supplied review baseline")
    provenance = root / "artifacts/source_provenance.json"
    if provenance.exists():
        report["source_provenance"] = json.loads(provenance.read_text())
    destination = root / "artifacts/host_verification.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    verify(parser.parse_args().root.resolve())
