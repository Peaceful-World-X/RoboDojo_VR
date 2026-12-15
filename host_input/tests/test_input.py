import copy
import math
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path

from robodojo_vr_input.bridge import Mailbox, Transport, run_source
from robodojo_vr_input.mock import Receiver
from robodojo_vr_input.protocol import JsonLines, ProtocolError, STALE_NS, canonical_hand, encode, make_input, validate_input
from robodojo_vr_input.sources import MockSource


def quiet(*args, **kwargs):
    pass


def wait_for(predicate, timeout=3):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("Condition timed out")


def snapshot(sequence=1, generation=1, received=None):
    value = MockSource().snapshot()
    value.update(frame_sequence=sequence, connection_generation=generation,
                 received_monotonic_ns=received or time.monotonic_ns())
    return value


def receive_one(connection):
    reader = JsonLines()
    while True:
        data = connection.recv(8192)
        if not data:
            raise AssertionError("Peer closed")
        messages = reader.feed(data)
        if messages:
            return messages[0]


class ProtocolTests(unittest.TestCase):
    def test_xyzw_to_wxyz_and_unknown_tracking(self):
        hand = snapshot()["left"]
        angle = math.pi / 6
        hand["pose"] = [1, 2, 3, math.sin(angle), 0, 0, math.cos(angle)]
        result = canonical_hand(hand)
        self.assertTrue(result["valid"])
        self.assertEqual(result["pose"][:3], [1, 2, 3])
        self.assertAlmostEqual(result["pose"][3], math.cos(angle))
        self.assertAlmostEqual(result["pose"][4], math.sin(angle))
        self.assertIsNone(result["tracking_valid"])

    def test_invalid_pose_and_tracking_loss(self):
        for pose in (None, [0] * 6, [0] * 8, [0] * 7,
                     [float("nan"), 0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0, float("inf")]):
            with self.subTest(pose=pose):
                hand = {**snapshot()["left"], "pose": pose}
                self.assertFalse(canonical_hand(hand)["valid"])
                self.assertIsNone(canonical_hand(hand)["pose"])
        hand = {**snapshot()["left"], "tracking_valid": False}
        self.assertTrue(canonical_hand(hand)["pose_valid"])
        self.assertFalse(canonical_hand(hand)["valid"])
        self.assertFalse(canonical_hand({**hand, "trigger": float("nan")})["valid"])
        encode(make_input({**snapshot(), "left": {**hand, "trigger": float("nan")}}, "s", "e", "mock", time.monotonic_ns()))

    def test_fragmentation_and_multiple_lines(self):
        packet = encode({"version": 1, "type": "hello"})
        reader = JsonLines()
        self.assertEqual(reader.feed(packet[:5]), [])
        self.assertEqual(len(reader.feed(packet[5:] + packet)), 2)

    def test_bad_json_versions_and_size(self):
        for data in (b'{"version":1,"type":"input","x":NaN}\n', b'{"version":1,"type":"input","x":1e400}\n', b'[]\n', b'{"version":true,"type":"x"}\n', b'{"version":2,"type":"x"}\n', b'bad\n', b'\xff\n', b'x' * 65537):
            with self.subTest(data=data[:80]):
                with self.assertRaises(ProtocolError):
                    JsonLines().feed(data)

    def test_stale_wrong_episode_and_bad_controls(self):
        packet = make_input(snapshot(), "s", "e", "mock", time.monotonic_ns())
        validate_input(packet, "e", time.monotonic_ns())
        with self.assertRaises(ProtocolError):
            validate_input(packet, "old", time.monotonic_ns())
        stale = {**packet, "received_monotonic_ns": time.monotonic_ns() - 900_000_000}
        with self.assertRaises(ProtocolError):
            validate_input(stale, "e", time.monotonic_ns())
        for change in ({"trigger": 2}, {"axis": [0, float("nan")]}, {"tracking_valid": "yes"}, {"buttons": {}}):
            bad = copy.deepcopy(packet)
            bad["left"].update(change)
            with self.assertRaises(ProtocolError):
                validate_input(bad, "e", time.monotonic_ns())


class TransportTests(unittest.TestCase):
    def test_bad_handshake_also_backs_off(self):
        stop = threading.Event()
        retries = []
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(0.1)
        def reject():
            while not stop.is_set():
                try:
                    connection, _ = listener.accept()
                except socket.timeout:
                    continue
                with connection:
                    connection.recv(4096)
                    connection.sendall(encode({"version": 1, "type": "capabilities", "episode_id": "bad",
                                               "position_unit": "m", "quaternion_order": "xyzw"}))
        def record(event, **values):
            if event == "receiver_unavailable":
                retries.append(values["retry_s"])
        thread = threading.Thread(target=reject, daemon=True)
        thread.start()
        transport = Transport(Mailbox(), "mock", "127.0.0.1", listener.getsockname()[1], stop, record)
        transport.start()
        try:
            wait_for(lambda: len(retries) >= 2)
            self.assertEqual(retries[:2], [0.5, 1.0])
        finally:
            stop.set()
            transport.join()
            thread.join(timeout=1)
            listener.close()

    def test_no_duplicate_refresh_and_disconnect(self):
        box = Mailbox()
        stop = threading.Event()
        with Receiver(port=0, logger=quiet) as receiver:
            transport = Transport(box, "mock", receiver.host, receiver.port, stop, quiet)
            transport.start()
            try:
                wait_for(lambda: transport.episode_id is not None)
                box.publish(snapshot())
                wait_for(lambda: receiver.accepted == 1)
                time.sleep(STALE_NS / 1e9 + .05)
                self.assertEqual(receiver.accepted, 1)
                self.assertTrue(receiver.state()["stale"])
                box.publish({**snapshot(2, 2), "connected": False, "received_monotonic_ns": 0})
                wait_for(lambda: receiver.state()["connected"] is False)
                self.assertEqual(receiver.accepted, 1)
                box.publish(snapshot(3, 3))
                wait_for(lambda: receiver.accepted == 2)
                self.assertIsNone(receiver.state()["applied_sequence"])
            finally:
                stop.set()
                transport.join()

    def test_reset_does_not_replay_cached_frame(self):
        box = Mailbox()
        stop = threading.Event()
        with Receiver(port=0, logger=quiet) as receiver:
            transport = Transport(box, "mock", receiver.host, receiver.port, stop, quiet)
            transport.start()
            try:
                wait_for(lambda: transport.episode_id is not None)
                box.publish(snapshot())
                wait_for(lambda: receiver.accepted == 1)
                new_episode = receiver.reset()
                wait_for(lambda: transport.episode_id == new_episode)
                time.sleep(0.05)
                self.assertEqual(receiver.accepted, 1)
                box.publish(snapshot(2))
                wait_for(lambda: receiver.accepted == 2)
                self.assertEqual(receiver.latest["episode_id"], new_episode)
            finally:
                stop.set()
                transport.join()

    def test_error_response_resyncs_to_the_receiver_episode(self):
        box = Mailbox()
        stop = threading.Event()
        with Receiver(port=0, logger=quiet) as receiver:
            transport = Transport(box, "mock", receiver.host, receiver.port, stop, quiet)
            transport.start()
            try:
                wait_for(lambda: transport.episode_id is not None)
                box.publish(snapshot(1))
                wait_for(lambda: receiver.accepted == 1)
                with receiver.lock:
                    receiver.episode_id = "mock-forced-new"
                box.publish(snapshot(2))
                wait_for(lambda: transport.rejected >= 1)
                wait_for(lambda: transport.episode_id == "mock-forced-new")
                box.publish(snapshot(3))
                wait_for(lambda: receiver.accepted == 2)
                self.assertEqual(receiver.latest["episode_id"], "mock-forced-new")
            finally:
                stop.set()
                transport.join()

    def test_receiver_restart_and_new_handshake(self):
        box = Mailbox()
        stop = threading.Event()
        first = Receiver(port=0, logger=quiet).start()
        port = first.port
        transport = Transport(box, "mock", first.host, port, stop, quiet)
        transport.start()
        second = None
        try:
            wait_for(lambda: transport.episode_id is not None)
            box.publish(snapshot())
            wait_for(lambda: first.accepted == 1)
            first.close()
            second = Receiver(port=port, logger=quiet).start()
            wait_for(lambda: transport.episode_id == second.episode_id)
            self.assertEqual(second.accepted, 0)
            box.publish(snapshot(2))
            wait_for(lambda: second.accepted == 1)
            self.assertGreaterEqual(transport.connections, 2)
        finally:
            stop.set()
            transport.join()
            if second:
                second.close()
            else:
                first.close()

    def test_old_episode_rejected_and_fragmented_hello(self):
        with Receiver(port=0, logger=quiet) as receiver:
            with socket.create_connection((receiver.host, receiver.port), timeout=1) as connection:
                hello = encode({"version": 1, "type": "hello", "source": "mock", "stream_id": "test",
                                "position_unit": "m", "quaternion_order": "wxyz"})
                connection.sendall(hello[:4])
                connection.sendall(hello[4:])
                self.assertEqual(receive_one(connection)["type"], "capabilities")
                packet = make_input(snapshot(), "test", "old-episode", "mock", time.monotonic_ns())
                connection.sendall(encode(packet))
                wait_for(lambda: receiver.rejected == 1)
                self.assertEqual(receiver.accepted, 0)

    def test_mock_end_to_end_and_capture(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "inputs.jsonl"
            with Receiver(port=0, capture=path, logger=quiet) as receiver:
                result = run_source(MockSource(), host=receiver.host, port=receiver.port,
                                    duration=0.5, logger=quiet)
                self.assertGreater(result["accepted"], 10)
                self.assertEqual(result["robot_actions_executed"], 0)
            lines = path.read_text().splitlines()
            self.assertGreater(len(lines), 10)
            self.assertTrue(all('"source":"mock"' in line for line in lines))

    def test_polling_continues_without_receiver_and_closes_source(self):
        class CountedSource(MockSource):
            def __init__(self):
                super().__init__()
                self.polls = 0
                self.closed = False
            def snapshot(self):
                self.polls += 1
                return super().snapshot()
            def close(self):
                self.closed = True
        with socket.socket() as socket_guard:
            socket_guard.bind(("127.0.0.1", 0))
            unavailable_port = socket_guard.getsockname()[1]
            source = CountedSource()
            run_source(source, port=unavailable_port, duration=0.3, logger=quiet)
            self.assertGreater(source.polls, 15)
            self.assertTrue(source.closed)


if __name__ == "__main__":
    unittest.main()
