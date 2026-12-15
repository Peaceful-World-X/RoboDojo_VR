import copy
import json
from pathlib import Path
import socket
import sys
import time
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vr"))
from robodojo_vr.mapping import ClutchMapping, angle, compose, guarded_joints, multiply
from robodojo_vr.protocol import JsonLines, encode
from robodojo_vr.server import InputServer
from robodojo_vr.session import STALE_NS, Session, fresh

CFG = json.loads((ROOT / "config/vr.json").read_text())


def frame(episode="episode", sequence=1, generation=1):
    now = time.monotonic_ns()
    hand = {"pose": [0.2, 1, 0, 1, 0, 0, 0], "pose_valid": True,
            "tracking_valid": None, "valid": True, "grip": 0.0, "trigger": 0.0,
            "axis": [0, 0], "buttons": {k: False for k in ("menu", "axis_click", "primary", "secondary")}}
    return {"version": 1, "type": "input", "stream_id": "stream", "episode_id": episode,
            "source": "mock", "device_id": "synthetic", "connection_generation": generation,
            "sequence": sequence, "source_time_ns": now, "received_monotonic_ns": now,
            "sent_monotonic_ns": now, "connected": True, "stale": False,
            "left": copy.deepcopy(hand), "right": copy.deepcopy(hand)}


class MappingTests(unittest.TestCase):
    def test_relative_mapping_and_tcp_roundtrip(self):
        m = ClutchMapping(CFG)
        link = [0.2, -0.3, 1, *multiply([np.sqrt(.5), 0, np.sqrt(.5), 0], [1, 0, 0, 0])]
        hand = frame()["left"]
        hand["grip"] = 1
        self.assertEqual(m.update(hand, link)[1], "release_required")
        hand["grip"] = 0
        self.assertEqual(m.update(hand, link)[1], "released")
        hand["grip"] = 1
        tcp, state = m.update(hand, link)
        self.assertEqual(state, "anchored")
        np.testing.assert_allclose(m.link_target(tcp), link, atol=1e-10)
        hand["pose"][1] += .1
        moved, state = m.update(hand, link)
        np.testing.assert_allclose(moved[:3]-tcp[:3], [0, 0, .07], atol=1e-10)
        m.reset()
        self.assertEqual(m.update(hand, link)[1], "release_required")

    def test_orientation_rotation_is_relative_and_sign_invariant(self):
        m = ClutchMapping(CFG)
        hand = frame()["left"]
        link = [0, 0, 1, 1, 0, 0, 0]
        m.update(hand, link)
        hand["grip"] = 1
        anchor, _ = m.update(hand, link)
        hand["pose"][3:] = [np.sqrt(.5), 0, np.sqrt(.5), 0]
        rotated, _ = m.update(hand, link)
        self.assertAlmostEqual(angle(anchor[3:], rotated[3:]), np.pi/2*CFG.get("rotation_scale",1))
        hand["pose"][3:] = [-v for v in hand["pose"][3:]]
        signed, _ = m.update(hand, link)
        self.assertAlmostEqual(angle(rotated[3:], signed[3:]), 0)

    def test_joint_guards_hold_bad_solutions_and_bound_speed(self):
        limits = (np.full(6, -1), np.full(6, 1))
        for solution, expected in [(np.full(6, np.nan), "nonfinite_ik"),
                                   (np.full(6, 2), "joint_limit"), (np.full(6, .8), "ik_branch_jump")]:
            result, status = guarded_joints(solution, np.zeros(6), limits, .04, CFG)
            np.testing.assert_array_equal(result, np.zeros(6))
            self.assertEqual(status, expected)
        result, status = guarded_joints(np.full(6, .5), np.zeros(6), limits, .04, CFG)
        self.assertEqual(status, "ok")
        self.assertLessEqual(np.max(result), CFG["joint_speed_rad_s"]*.04)

    def test_disabled_filter_tracks_small_changes_and_retains_speed_limit(self):
        config = {**CFG, "joint_filter_tau_s": 0.0}
        limits = (np.full(6,-1),np.full(6,1))
        step = config["joint_speed_rad_s"]*.04
        for delta, expected in ((.01,.01),(.2,step),(-.2,-step)):
            value, status = guarded_joints(np.full(6,delta),np.zeros(6),limits,.04,config)
            self.assertEqual(status,"ok")
            np.testing.assert_allclose(value,np.full(6,expected))
        config["joint_filter_tau_s"] = .06
        value, _ = guarded_joints(np.full(6,.01),np.zeros(6),limits,.04,config)
        self.assertLess(value[0],.01)

    def test_speed_limit_preserves_joint_motion_direction(self):
        solution = np.array([.4,.04,-.2,0,.1,0])
        limits=(np.full(6,-1),np.full(6,1))
        config={**CFG,"joint_filter_tau_s":0.0}
        value,status=guarded_joints(solution,np.zeros(6),limits,.04,config)
        self.assertEqual(status,"ok")
        factor=config["joint_speed_rad_s"]*.04/.4
        np.testing.assert_allclose(value,solution*factor)


class SessionTests(unittest.TestCase):
    def test_staleness_and_generation_require_manual_resume(self):
        s = Session()
        f = frame(s.episode_id)
        s.resume(f, f["received_monotonic_ns"])
        self.assertFalse(s.can_step(f, f["received_monotonic_ns"]))
        f = frame(s.episode_id, 2)
        self.assertTrue(s.can_step(f))
        f["received_monotonic_ns"] -= 400_000_000
        self.assertFalse(s.can_step(f))
        self.assertEqual(s.phase, "running")
        f["received_monotonic_ns"] -= 500_000_000
        self.assertFalse(s.can_step(f))
        self.assertEqual(s.phase, "paused")
        f = frame(s.episode_id, 3)
        self.assertFalse(s.can_step(f))
        s.resume(f)
        f = frame(s.episode_id, 4, generation=2)
        self.assertFalse(s.can_step(f))
        self.assertEqual(s.reason, "input_connection_changed")

    def test_official_end_and_failed_save_do_not_count(self):
        s = Session()
        s.ended(True, "official_success")
        self.assertFalse(s.can_step(frame(s.episode_id)))
        with self.assertRaises(ValueError):
            s.resume(frame(s.episode_id))
        self.assertFalse(s.saved({"saved": False}))
        self.assertEqual(s.saved_total, 0)
        self.assertTrue(s.saved({"saved": True}))
        self.assertEqual(s.saved_total, 1)
        old = s.episode_id
        s.new_episode()
        self.assertNotEqual(old, s.episode_id)
        self.assertEqual(s.phase, "paused")
        self.assertEqual(s.previous_episode_id, old)
        self.assertTrue(s.already_saved(old))
        self.assertFalse(s.already_saved(s.episode_id))


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.server = InputServer("episode", "127.0.0.1", 0)
        self.server.start()
        self.sock = socket.create_connection(("127.0.0.1", self.server.port))
        self.sock.settimeout(1)
        self.reader = JsonLines()

    def tearDown(self):
        self.sock.close()
        self.server.close()

    def receive(self, kind):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            for m in self.reader.feed(self.sock.recv(8192)):
                if m["type"] == kind:
                    return m
        self.fail("No response " + kind)

    def hello(self):
        data = encode({"version": 1, "type": "hello", "stream_id": "stream", "source": "mock",
                       "position_unit": "m", "quaternion_order": "wxyz", "pose_frame": "vr_tracking_origin"})
        self.sock.sendall(data[:13])
        self.sock.sendall(data[13:])
        self.assertEqual(self.receive("capabilities")["mode"], "simulation")

    def test_fragmentation_latest_only_ack_and_duplicate_rejection(self):
        self.hello()
        self.sock.sendall(encode(frame(sequence=1)) + encode(frame(sequence=2)))
        self.receive("ack")
        deadline = time.monotonic() + 1
        while self.server.snapshot()[0]["sequence"] != 2 and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertEqual(self.server.snapshot()[0]["sequence"], 2)
        self.sock.sendall(encode(frame(sequence=2)))
        self.assertIn("duplicate", self.receive("error")["reason"])
        self.assertIsNone(self.server.snapshot()[0])

    def test_heartbeat_does_not_refresh_input_and_old_episode_rejected(self):
        self.hello()
        self.sock.sendall(encode(frame()))
        self.receive("ack")
        original = self.server.snapshot()[0]["received_monotonic_ns"]
        self.sock.sendall(encode({"version": 1, "type": "heartbeat", "stream_id": "stream",
                                 "episode_id": "episode", "source": "mock", "connected": True, "stale": False}))
        time.sleep(STALE_NS / 1e9 + .05)
        self.assertEqual(self.server.snapshot()[0]["received_monotonic_ns"], original)
        self.assertFalse(fresh(self.server.snapshot()[0]))
        self.server.new_episode("new")
        self.receive("capabilities")
        self.sock.sendall(encode(frame("episode", sequence=2)))
        self.assertIn("Old episode", self.receive("error")["reason"])

    def test_old_episode_frame_is_a_transition_not_a_teleop_fault(self):
        self.hello()
        self.sock.sendall(encode(frame()))
        self.receive("ack")
        before = self.server.snapshot()[3]
        self.server.new_episode("new")
        self.receive("capabilities")
        self.sock.sendall(encode(frame("episode", sequence=2)))
        self.assertIn("Old episode", self.receive("error")["reason"])
        self.assertEqual(self.server.snapshot()[3], before)
        self.assertIsNone(self.server.snapshot()[0])
        # A real invalid hand still latches, so the exemption is narrow.
        self.sock.sendall(encode(frame("new", sequence=3)))
        self.receive("ack")
        bad = frame("new", sequence=4)
        bad["left"]["valid"] = False
        bad["left"]["tracking_valid"] = False
        self.sock.sendall(encode(bad))
        self.receive("ack")
        self.assertGreater(self.server.snapshot()[3], before)

    def test_disconnect_clears_pose_and_tracking_fault_is_latched(self):
        self.hello()
        before = self.server.snapshot()[3]
        bad = frame()
        bad["left"]["valid"] = False
        bad["left"]["tracking_valid"] = False
        self.sock.sendall(encode(bad))
        self.receive("ack")
        self.sock.sendall(encode(frame(sequence=2)))
        self.receive("ack")
        self.assertGreater(self.server.snapshot()[3], before)
        self.sock.close()
        deadline = time.monotonic() + 1
        while self.server.snapshot()[1] and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertIsNone(self.server.snapshot()[0])
        self.assertFalse(self.server.snapshot()[1])

    def test_operator_commands_bounded_and_episode_scoped(self):
        self.sock.sendall(encode({"version": 1, "type": "operator_hello"}))
        self.receive("capabilities")
        self.sock.sendall(encode({"version": 1, "type": "command", "request_id": "save",
                                 "command": "save", "episode_id": "episode", "human_accept": False}))
        deadline = time.monotonic() + 1
        commands = []
        while not commands and time.monotonic() < deadline:
            commands = self.server.drain_commands()
            time.sleep(.01)
        client, message = commands[0]
        self.assertFalse(message["human_accept"])
        self.server.reply(client, "save", ok=True, saved=True)
        self.assertTrue(self.receive("command_result")["saved"])
        self.sock.sendall(encode({"version": 1, "type": "command", "request_id": "reset",
                                 "command": "reset", "episode_id": "old"}))
        self.assertIn("Old episode", self.receive("error")["reason"])

    def test_exit_result_is_flushed_before_receiver_close(self):
        self.sock.sendall(encode({"version": 1, "type": "operator_hello"}))
        self.receive("capabilities")
        self.sock.sendall(encode({"version": 1, "type": "command", "request_id": "quit",
                                 "command": "quit", "episode_id": "episode"}))
        deadline = time.monotonic() + 1
        commands = []
        while not commands and time.monotonic() < deadline:
            commands = self.server.drain_commands()
            time.sleep(.01)
        self.server.reply(commands[0][0], "quit", ok=True)
        self.server.close()
        self.assertTrue(self.receive("command_result")["ok"])


if __name__ == "__main__":
    unittest.main()
