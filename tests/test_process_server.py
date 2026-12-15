import ctypes
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vr"))
from robodojo_vr.process_server import ProcessInputServer
from robodojo_vr.protocol import JsonLines, encode
from test_control import frame


class ProcessServerTests(unittest.TestCase):
    def setUp(self):
        self.server = ProcessInputServer("episode", "127.0.0.1", 0)
        self.server.start()
        self.sock = socket.create_connection(("127.0.0.1", self.server.port))
        self.sock.settimeout(2)
        self.reader = JsonLines()

    def tearDown(self):
        self.sock.close()
        self.server.close()

    def receive(self, kind, episode=None):
        while True:
            for value in self.reader.feed(self.sock.recv(8192)):
                if value["type"] == kind and (episode is None or value["episode_id"] == episode):
                    return value

    def wait_snapshot(self, episode="episode"):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            value = self.server.snapshot()
            if value[0] and value[0]["episode_id"] == episode:
                return value
            time.sleep(.005)
        self.fail("No current input snapshot")

    def hello(self):
        self.sock.sendall(encode({"version": 1, "type": "hello", "stream_id": "stream", "source": "mock",
                                  "position_unit": "m", "quaternion_order": "wxyz", "pose_frame": "vr_tracking_origin"}))
        self.receive("capabilities")

    def test_native_gil_stall_does_not_block_input_and_repeated_ipc_reads_do_not_refresh_pose(self):
        # A separate sender continues sending while PyDLL holds this interpreter's
        # GIL. This reproduces the Kit/native-call failure of a local Python thread.
        sender_code = '''
import json,socket,sys,time
packet=json.loads(sys.stdin.readline())
s=socket.create_connection(("127.0.0.1",int(sys.argv[1])))
s.sendall((json.dumps({"version":1,"type":"hello","stream_id":"stream","source":"mock","position_unit":"m","quaternion_order":"wxyz","pose_frame":"vr_tracking_origin"})+"\\n").encode())
s.recv(8192)
s.setblocking(False)
for sequence in range(1,201):
 now=time.monotonic_ns()
 packet.update(sequence=sequence,received_monotonic_ns=now,sent_monotonic_ns=now,source_time_ns=now)
 s.sendall((json.dumps(packet)+"\\n").encode())
 try:s.recv(65536)
 except BlockingIOError:pass
 time.sleep(.01)
s.close()
'''
        sender = subprocess.Popen([sys.executable, "-c", sender_code, str(self.server.port)], stdin=subprocess.PIPE)
        try:
            sender.stdin.write((json.dumps(frame()) + "\n").encode())
            sender.stdin.close()
            before = self.wait_snapshot()
            stalled_at = time.monotonic_ns()
            ctypes.PyDLL(None).usleep(400_000)
            current = self.server.snapshot()
            self.assertTrue(current[1])
            self.assertEqual(current[3], before[3])
            self.assertGreater(current[0]["received_monotonic_ns"], stalled_at + 300_000_000)
            self.assertLess(time.monotonic_ns() - current[0]["received_monotonic_ns"], 100_000_000)
        finally:
            sender.terminate()
            sender.wait(timeout=2)
        # Use our own connection to check the slot heartbeat is not a pose clock.
        deadline = time.monotonic() + 2
        while self.server.snapshot()[1] and time.monotonic() < deadline:
            time.sleep(.01)
        self.hello()
        self.sock.sendall(encode(frame(sequence=300)))
        self.receive("ack")
        original = self.wait_snapshot()[0]["received_monotonic_ns"]
        time.sleep(.23)
        self.assertEqual(self.server.snapshot()[0]["received_monotonic_ns"], original)

    def test_operator_reply_is_delivered_before_child_cleanup(self):
        self.sock.sendall(encode({"version": 1, "type": "operator_hello"}))
        self.receive("capabilities")
        self.sock.sendall(encode({"version": 1, "type": "command", "command": "quit",
                                  "episode_id": "episode", "request_id": "exit"}))
        deadline = time.monotonic() + 2
        commands = []
        while not commands and time.monotonic() < deadline:
            commands = self.server.drain_commands()
            time.sleep(.005)
        self.assertEqual(len(commands), 1)
        token, message = commands[0]
        child = self.server.process
        self.server.reply(token, message["request_id"], ok=True)
        self.server.close()
        self.assertTrue(self.receive("command_result")["ok"])
        self.assertEqual(child.returncode, 0)

    def test_child_failure_clears_pose_and_is_latched(self):
        self.hello()
        self.sock.sendall(encode(frame()))
        self.receive("ack")
        before = self.wait_snapshot()
        self.server.process.kill()
        self.server.process.wait(timeout=2)
        after = self.server.snapshot()
        self.assertIsNone(after[0])
        self.assertFalse(after[1])
        self.assertIn("receiver_process", after[2])
        self.assertGreater(after[3], before[3])
        self.assertEqual(self.server.snapshot()[3], after[3])

    def test_new_episode_handshake_rejects_old_input(self):
        self.hello()
        self.sock.sendall(encode(frame()))
        self.receive("ack")
        self.wait_snapshot()
        self.server.new_episode("new")
        self.receive("capabilities", "new")
        self.sock.sendall(encode(frame(sequence=2)))
        self.assertIn("Old episode", self.receive("error")["reason"])
        self.sock.sendall(encode(frame("new", sequence=3)))
        self.receive("ack")
        self.assertEqual(self.wait_snapshot("new")[0]["sequence"], 3)


if __name__ == "__main__":
    unittest.main()
