"""Start the private PC-Service, or report the configured existing service."""
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def host_command(binary):
    """Ubuntu 20.04 cannot load the headset libraries. Use the bundled loader."""
    loader = ROOT / "host-noble-libs" / "ld-linux-x86-64.so.2"
    if not loader.is_file():
        return [str(binary)]
    version = subprocess.check_output(["ldd", "--version"], text=True).splitlines()[0].split()[-1]
    parts = tuple(int(piece) for piece in version.split("."))
    if parts >= (2, 38):
        return [str(binary)]
    library_path = os.pathsep.join((
        str(ROOT / "host-noble-libs" / "lib"),
        str(ROOT / "host-env" / "lib"),
    ))
    return [str(loader), "--library-path", library_path, str(binary)]


def main():
    config = json.loads((ROOT / "config/deployment.json").read_text())
    private = (ROOT / "host-runtime/pc-service/RoboticsServiceProcess").resolve()
    allowed = {private}
    existing = config.get("existing_pc_service_executable")
    if existing:
        allowed.add(Path(existing).resolve())
    try:
        with socket.create_connection(("127.0.0.1", 60061), timeout=0.5):
            pass
    except OSError:
        pass
    else:
        listeners = subprocess.check_output(
            ["ss", "-lntp", "sport = :60061"], text=True)
        pids = set(re.findall(r"pid=(\d+)", listeners))
        paths = set()
        for pid in pids:
            try:
                paths.add(Path(f"/proc/{pid}/exe").resolve(strict=True))
            except OSError:
                continue
        if not paths or not paths.issubset(allowed):
            raise RuntimeError("Port 60061 is occupied by an unrecognized service; leave it running and inspect it")
        print(json.dumps({"event": "pc_service_reused", "address": "127.0.0.1:60061",
                          "pids": sorted(pids), "executables": sorted(map(str, paths)),
                          "note": "Only one SDK input or monitor may subscribe at a time"}), flush=True)
        return
    if not private.is_file():
        raise RuntimeError("Private PC-Service is missing")
    os.environ["XDG_DATA_HOME"] = str(ROOT / "host-runtime/state")
    (ROOT / "host-runtime/state/PICOBusinessSuitData").mkdir(parents=True, exist_ok=True)
    os.chdir(private.parent)
    argv = host_command(private)
    os.execv(argv[0], argv)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(2)
