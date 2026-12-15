"""Receive input outside Kit's Python interpreter, using a bounded latest slot.

The child runs only the standard-library network server. Scene/IK/control APIs
stay on the parent's main thread. POSIX record locks protect the shared slot;
the local socket carries commands and replies, never a pose history.
"""
import argparse
import collections
import fcntl
import json
import mmap
import os
from pathlib import Path
import select
import socket
import struct
import subprocess
import sys
import tempfile
import time

from .protocol import JsonLines, encode
from .server import InputServer

SLOT_BYTES = 131072
IPC_BYTES = 262144


class ProcessInputServer:
    def __init__(self, episode_id, host="0.0.0.0", port=60062):
        self.episode_id, self.host, self.port = episode_id, host, port
        self.process = None
        self.reader = JsonLines()
        self.output = bytearray()
        self.commands = collections.deque()
        self.counter = 0
        self.failed = None

    def start(self):
        self.slot_file = None
        if hasattr(os, "memfd_create"):
            self.fd = os.memfd_create("rdvr-latest-input")
        else:
            # Some Conda Python builds omit memfd_create. An anonymous tmpfs
            # file provides the same bounded RAM-backed IPC on this host.
            self.slot_file = tempfile.TemporaryFile(prefix="rdvr-", dir="/dev/shm")
            self.fd = self.slot_file.fileno()
        os.ftruncate(self.fd, SLOT_BYTES)
        self.slot = mmap.mmap(self.fd, SLOT_BYTES)
        self.ipc, child = socket.socketpair()
        self.ipc.setblocking(False)
        environment = os.environ.copy()
        module_root = str(Path(__file__).resolve().parents[1])
        environment["PYTHONPATH"] = module_root + os.pathsep + environment.get("PYTHONPATH", "")
        try:
            self.process = subprocess.Popen([
                sys.executable, "-m", "robodojo_vr.process_server",
                "--ipc-fd", str(child.fileno()), "--snapshot-fd", str(self.fd),
                "--episode", self.episode_id, "--host", self.host, "--port", str(self.port)],
                pass_fds=(child.fileno(), self.fd), env=environment)
        except BaseException:
            self.ipc.close()
            self.slot.close()
            if self.slot_file is not None:
                self.slot_file.close()
            else:
                os.close(self.fd)
            raise
        finally:
            child.close()
        self.ready = False
        deadline = time.monotonic() + 5
        while not self.ready and time.monotonic() < deadline:
            self._pump()
            if self.failed:
                self.close()
                raise RuntimeError(self.failed)
            select.select([self.ipc], [], [], .01)
        if not self.ready:
            self.close()
            raise TimeoutError("Input receiver process did not become ready")

    def _send(self, kind, **values):
        if self.failed:
            return
        self.output.extend(encode({"version": 1, "type": kind, **values}))
        if len(self.output) > IPC_BYTES:
            raise RuntimeError("Input receiver IPC queue full")
        self._pump()

    def _pump(self):
        if self.failed or self.process is None:
            return
        try:
            if self.output:
                try:
                    count = self.ipc.send(self.output)
                    del self.output[:count]
                except BlockingIOError:
                    pass
            while True:
                try:
                    data = self.ipc.recv(65536)
                except BlockingIOError:
                    break
                if not data:
                    self.failed = "receiver_process_disconnected"
                    break
                for value in self.reader.feed(data):
                    if value["type"] == "ready":
                        self.ready, self.port = True, value["port"]
                    elif value["type"] == "command":
                        if len(self.commands) >= 16:
                            raise RuntimeError("Input receiver command queue full")
                        self.commands.append((value["token"], value["message"]))
                    else:
                        raise RuntimeError("Unknown receiver IPC message")
        except (OSError, ValueError) as exc:
            self.failed = f"receiver_ipc_error:{type(exc).__name__}:{exc}"
        if self.process.poll() is not None:
            self.failed = "receiver_process_exited"

    def snapshot(self):
        self._pump()
        if not self.failed:
            fcntl.lockf(self.fd, fcntl.LOCK_SH, SLOT_BYTES, 0)
            try:
                length = struct.unpack_from("<I", self.slot)[0]
                value = json.loads(self.slot[4:4+length]) if 0 < length <= SLOT_BYTES-4 else None
            finally:
                fcntl.lockf(self.fd, fcntl.LOCK_UN, SLOT_BYTES, 0)
            if value:
                self.counter = max(self.counter, value["counter"])
                if time.monotonic_ns() - value["written_monotonic_ns"] > 200_000_000:
                    self.failed = "receiver_process_unresponsive"
                elif value["episode_id"] == self.episode_id:
                    return value["latest"], value["connected"], value["fault"], value["counter"]
        return None, False, self.failed or "receiver_episode_pending", self.counter + bool(self.failed)

    def drain_commands(self):
        self._pump()
        result = list(self.commands)
        self.commands.clear()
        return result

    def reply(self, client, request_id, **values):
        self._send("reply", token=client, request_id=request_id, values=values)

    def publish_state(self, **values):
        self._send("state", values=values)

    def new_episode(self, episode_id):
        self.episode_id = episode_id
        self._send("episode", episode_id=episode_id)

    def close(self):
        if self.process is None:
            return
        try:
            if self.process.poll() is None:
                self._send("shutdown")
                deadline = time.monotonic() + 1
                while self.output and not self.failed and time.monotonic() < deadline:
                    self._pump()
                    select.select([], [self.ipc], [], .01)
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=2)
        finally:
            self.ipc.close()
            self.slot.close()
            if self.slot_file is not None:
                self.slot_file.close()
            else:
                os.close(self.fd)
            self.process = None


def worker(args):
    ipc = socket.socket(fileno=args.ipc_fd)
    ipc.setblocking(False)
    slot = mmap.mmap(args.snapshot_fd, SLOT_BYTES)
    reader, output, pending = JsonLines(), bytearray(), {}
    server = InputServer(args.episode, args.host, args.port)
    token, previous, written = 0, None, 0
    try:
        server.start()
        output.extend(encode({"version": 1, "type": "ready", "port": server.port}))
        stop = False
        while not stop:
            readable, writable, _ = select.select([ipc], [ipc] if output else [], [], .005)
            if ipc in writable:
                count = ipc.send(output)
                del output[:count]
            if ipc in readable:
                data = ipc.recv(65536)
                if not data:
                    break
                for value in reader.feed(data):
                    kind = value["type"]
                    if kind == "reply":
                        target = pending.pop(value["token"], None)
                        if target is not None:
                            server.reply(target, value["request_id"], **value["values"])
                    elif kind == "state":
                        server.publish_state(**value["values"])
                    elif kind == "episode":
                        server.new_episode(value["episode_id"])
                    elif kind == "shutdown":
                        stop = True
                    else:
                        raise RuntimeError("Unknown parent IPC message")
            for client, message in server.drain_commands():
                if len(pending) >= 16:
                    if client is not None:
                        server.reply(client, message["request_id"], ok=False, reason="Operator command queue full")
                    continue
                token += 1
                pending[token] = client
                message = {"request_id": "vr-button-" + str(token), **message}
                output.extend(encode({"version": 1, "type": "command", "token": token, "message": message}))
                if len(output) > IPC_BYTES:
                    raise RuntimeError("Receiver IPC queue full")
            latest, connected, fault, counter = server.snapshot()
            now = time.monotonic_ns()
            key = (server.episode_id, connected, counter, latest.get("sequence") if latest else None)
            if key != previous or now - written > 50_000_000:
                value = {"episode_id": server.episode_id, "latest": latest, "connected": connected,
                         "fault": fault, "counter": counter, "written_monotonic_ns": now}
                raw = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
                if len(raw) > SLOT_BYTES - 4:
                    raise RuntimeError("Latest input exceeds shared slot")
                fcntl.lockf(args.snapshot_fd, fcntl.LOCK_EX, SLOT_BYTES, 0)
                try:
                    slot[4:4+len(raw)] = raw
                    struct.pack_into("<I", slot, 0, len(raw))
                finally:
                    fcntl.lockf(args.snapshot_fd, fcntl.LOCK_UN, SLOT_BYTES, 0)
                previous, written = key, now
    finally:
        server.close()
        slot.close()
        ipc.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ipc-fd", type=int, required=True)
    parser.add_argument("--snapshot-fd", type=int, required=True)
    parser.add_argument("--episode", required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    worker(parser.parse_args())
