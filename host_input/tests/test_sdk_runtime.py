import importlib.util
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SDK = Path(__file__).resolve().parents[2] / "host_source/XRoboToolkit-Teleop-Sample-Python/dependencies/XRoboToolkit-PC-Service-Pybind-src"
spec = importlib.util.spec_from_file_location("sdk_runtime", SDK / "sdk_runtime.py")
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


def elf(path, machine):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = bytearray(20)
    header[:6] = b"\x7fELF\x02\x01"
    header[18:20] = struct.pack("<H", machine)
    path.write_bytes(header)
    return path


class RuntimeTests(unittest.TestCase):
    def test_library_selection_is_arch_specific(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {}, clear=True):
            root = Path(folder)
            x64 = elf(root / "lib/libPXREARobotSDK.so", 62)
            arm = elf(root / "lib/aarch64/libPXREARobotSDK.so", 183)
            self.assertEqual(runtime.find_runtime_library(root, "x86_64"), x64)
            self.assertEqual(runtime.find_runtime_library(root, "aarch64"), arm)

    def test_explicit_wrong_arch_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            arm = elf(Path(folder) / "arm.so", 183)
            with patch.dict(os.environ, {"XRBT_SDK_LIBRARY": str(arm)}):
                with self.assertRaisesRegex(RuntimeError, "mismatch"):
                    runtime.find_runtime_library(Path(folder), "x86_64")

    def test_invalid_elf_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.so"
            path.write_bytes(b"not a library")
            with self.assertRaisesRegex(RuntimeError, "64-bit ELF"):
                runtime.validate_library(path, "x86_64")


if __name__ == "__main__":
    unittest.main()
