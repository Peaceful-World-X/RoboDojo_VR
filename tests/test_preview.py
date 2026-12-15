import ast
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vr"))
from robodojo_vr.preview import install
from robodojo_vr.session import Session


def environment():
    env = SimpleNamespace(num_envs=1, datagen=None, end_flag=[False], success=[True],
                          take_action_cnt=[0], step_lim=100, terminal_samples=0,
                          task_success=False)
    # Exercise the bundled RoboDojo termination method itself without importing
    # Isaac. Its success flag otherwise prevents every subsequent take_action.
    source = Path(__file__).resolve().parents[1] / "bundle/RoboDojo/src/eval_client/eval_env.py"
    tree = ast.parse(source.read_text())
    method = next(node for node in ast.walk(tree)
                  if isinstance(node, ast.FunctionDef) and node.name == "is_episode_end")
    namespace = {"deepcopy": deepcopy}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    env.reward_manager = SimpleNamespace(get_reward=lambda **_: [1.0 if env.task_success else 0.0])
    def observation(**_):
        env.terminal_samples += 1
    env.get_obs_batch = observation
    env.is_episode_end = lambda: namespace["is_episode_end"](env)
    def action():
        if env.end_flag[0]:
            return False
        env.take_action_cnt[0] += 1
        env.is_episode_end()
        return True
    env.take_action = action
    return env


class PreviewTests(unittest.TestCase):
    def test_success_allows_further_actions_without_reset_or_reclutch(self):
        env = environment(); session = Session(); session.phase = "running"
        observed = []
        def success():
            session.official_success = True
            observed.append(True)
        install(env, success)
        self.assertTrue(env.take_action())
        env.task_success = True
        for _ in range(25):
            self.assertTrue(env.take_action())
            self.assertFalse(env.end_flag[0])
            self.assertEqual(session.phase, "running")
        self.assertTrue(session.official_success)
        self.assertEqual(observed, [True])
        self.assertEqual(env.terminal_samples, 1)
        self.assertEqual(env.take_action_cnt[0], 26)

    def test_failure_and_timeout_still_stop_preview(self):
        for fail in ("explicit", "timeout"):
            env = environment(); install(env, lambda: None)
            env.task_success = True; env.take_action()
            env.task_success = False
            if fail == "explicit":
                env.success[0] = False
            else:
                env.take_action_cnt[0] = env.step_lim
            self.assertTrue(env.is_episode_end())
            self.assertFalse(env.take_action())

    def test_recording_keeps_official_terminal_behavior(self):
        env = environment(); env.datagen = object()
        with self.assertRaises(ValueError):
            install(env, lambda: None)
        env.task_success = True; env.take_action()
        self.assertTrue(env.end_flag[0])
        self.assertFalse(env.take_action())

    def test_success_at_step_limit_is_not_bypassed(self):
        env = environment(); install(env, lambda: None)
        env.task_success = True; env.take_action_cnt[0] = env.step_lim
        self.assertTrue(env.is_episode_end())
        self.assertTrue(env.end_flag[0])


class CollectionHorizonTests(unittest.TestCase):
    def test_recording_uses_the_frame_cap_not_the_eval_horizon(self):
        from robodojo_vr.catalog import collection_step_limit

        class Task:
            def __init__(self):
                self.step_lim = 800

        self.assertEqual(collection_step_limit(
            Task, benchmark=False, recording=True, max_frames=3000), 3000)
        self.assertEqual(collection_step_limit(
            Task, benchmark=True, recording=True, max_frames=3000), 10**9)
        self.assertEqual(collection_step_limit(
            Task, benchmark=False, recording=False, max_frames=3000), 800)


class OperatorNoticeTests(unittest.TestCase):
    def test_timeout_and_failures_explain_what_to_do_next(self):
        from robodojo_vr.preview import operator_notice
        self.assertIn("已超时", operator_notice("ended", "collection_timeout"))
        self.assertIn("丢弃", operator_notice("ended", "collection_timeout"))
        self.assertIn("重置", operator_notice("ended", "collection_timeout"))
        self.assertIn("评测未通过", operator_notice("ended", "task_failed"))
        self.assertIn("异常", operator_notice("error", "scene_reset_failed:missing bowl"))
        self.assertEqual(operator_notice("paused", "operator_resume_required"), "")


class PausedRedrawTests(unittest.TestCase):
    def test_ended_episode_pumps_the_interface_instead_of_rendering(self):
        from robodojo_vr.preview import paused_redraw
        self.assertEqual(paused_redraw(True), "interface")
        self.assertEqual(paused_redraw(False), "scene")


class OperatorHorizonTests(unittest.TestCase):
    def test_success_does_not_freeze_a_recording(self):
        from robodojo_vr.preview import install_operator_horizon, reset_operator_horizon
        env = environment()
        env.datagen = object()
        noted = []
        install_operator_horizon(env, lambda: noted.append(True))
        env.task_success = True
        self.assertFalse(env.is_episode_end())
        self.assertFalse(env.end_flag[0])
        self.assertEqual(noted, [True])
        self.assertFalse(env.is_episode_end())
        self.assertEqual(noted, [True])
        reset_operator_horizon(env)
        self.assertFalse(env.is_episode_end())
        self.assertEqual(noted, [True, True])

    def test_recording_cap_still_ends_the_episode(self):
        from robodojo_vr.preview import install_operator_horizon
        env = environment()
        install_operator_horizon(env)
        env.take_action_cnt[0] = env.step_lim
        self.assertTrue(env.is_episode_end())
        self.assertTrue(env.end_flag[0])

    def test_a_lift_failure_does_not_freeze_the_recording(self):
        from robodojo_vr.preview import install_operator_horizon
        env = environment()
        failed = []
        install_operator_horizon(env, on_failure=lambda: failed.append(True))
        env.reward_manager.query_list = [[[[], 0, 1]]]
        env.success[0] = False
        self.assertFalse(env.is_episode_end())
        self.assertFalse(env.end_flag[0])
        self.assertTrue(env.success[0])
        self.assertEqual(env.reward_manager.query_list[0][0][2], 0)
        self.assertEqual(failed, [True])
        self.assertTrue(env.take_action())
        self.assertEqual(failed, [True])


if __name__ == "__main__":
    unittest.main()
