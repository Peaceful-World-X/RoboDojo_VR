"""Resolve and validate the SAME native library for CMake and wheel packaging."""

import os
import platform
import struct
from pathlib import Path


def validate_library(path, machine=None):
    path = Path(path).resolve()
    machine = (machine or platform.machine()).lower()
    expected = {"x86_64": 62, "amd64": 62, "aarch64": 183, "arm64": 183}.get(machine)
    if expected is None:
        raise RuntimeError(f"Unsupported SDK architecture: {machine}")
    with path.open("rb") as stream:
        header = stream.read(20)
    if len(header) < 20 or header[:4] != b"\x7fELF" or header[4] != 2 or header[5] not in (1, 2):
        raise RuntimeError(f"Not a 64-bit ELF SDK library: {path}")
    actual = struct.unpack("<H" if header[5] == 1 else ">H", header[18:20])[0]
    if actual != expected:
        raise RuntimeError(f"SDK architecture mismatch: {path} has ELF machine {actual}, expected {expected}")
    return path


def find_runtime_library(source_root, machine=None):
    machine = (machine or platform.machine()).lower()
    explicit = os.environ.get("XRBT_SDK_LIBRARY")
    if explicit:
        return validate_library(Path(explicit).expanduser(), machine)
    source_root = Path(source_root)
    sdk_root = Path(os.environ.get("XRBT_SDK_ROOT", "/opt/apps/roboticsservice/SDK")).expanduser()
    if machine in ("aarch64", "arm64"):
        candidates = [source_root / "lib/aarch64/libPXREARobotSDK.so", sdk_root / "arm64/libPXREARobotSDK.so"]
    else:
        candidates = [source_root / "lib/libPXREARobotSDK.so", sdk_root / "libPXREARobotSDK.so"]
    for candidate in candidates:
        if candidate.is_file():
            return validate_library(candidate, machine)
    raise RuntimeError(f"No native SDK library for {machine}; set XRBT_SDK_ROOT or XRBT_SDK_LIBRARY")
