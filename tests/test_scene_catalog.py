from pathlib import Path
import tempfile
import unittest

from robodojo_vr.catalog import (
    SceneCatalog, bind_running_task, live_grade, merge_object_config, refresh_task_checks, step_limit)


class StepLimitTests(unittest.TestCase):
    def test_reads_constructor_assignment(self):
        class Task:
            def __init__(self):
                self.step_lim = 550

        self.assertEqual(step_limit(Task), 550)


class RefreshChecksTests(unittest.TestCase):
    def test_scene_switch_reregisters_checks_cleared_by_reset(self):
        class Env:
            interact = True
            num_envs = 1
            _vr_bound_task_methods = ("get_score",)

            def __init__(self):
                self.checks = []
                self.scored = False
                self.support = 0

            def run_reward(self):
                self.checks.append("stack")

            def get_score(self):
                self.scored = True

            def query_support_arm_traj(self, env_idx=0):
                self.support += 1

        env = Env()
        env.checks.clear()
        refresh_task_checks(env)
        self.assertEqual(env.checks, ["stack"])
        self.assertTrue(env.scored)
        self.assertEqual(env.support, 1)


class LiveGradeTests(unittest.TestCase):
    def test_reads_cached_eval_score_and_clears_when_the_task_resets(self):
        class Manager:
            def __init__(self, score):
                self._gated_score_lst = score

            def reset(self):
                self._gated_score_lst = None

        class Env:
            def __init__(self):
                self.reward_manager = Manager([40.0])

        env = Env()
        self.assertEqual(live_grade(env), {"score": 40.0, "success": False})
        self.assertEqual(live_grade(env, official_success=True), {"score": 100.0, "success": True})
        env.reward_manager.reset()
        self.assertEqual(live_grade(env), {"score": 0.0, "success": False})

    def test_full_score_is_success_and_a_failed_episode_keeps_partial_credit(self):
        class Env:
            def __init__(self, score):
                self.reward_manager = type("Manager", (), {"_gated_score_lst": score})()

        self.assertEqual(live_grade(Env([100.0])), {"score": 100.0, "success": True})
        self.assertEqual(live_grade(Env([25.0]), official_success=False), {"score": 25.0, "success": False})

    def test_display_does_not_call_back_into_the_reward_manager(self):
        class Manager:
            _gated_score_lst = [15.0]

            def __getattr__(self, name):
                raise AssertionError(name)

        env = type("Env", (), {"reward_manager": Manager()})()
        self.assertEqual(live_grade(env), {"score": 15.0, "success": False})
        self.assertEqual(live_grade(type("Env", (), {"reward_manager": None})()), {"score": 0.0, "success": False})


class MergeTests(unittest.TestCase):
    def test_scene_fixtures_are_appended(self):
        merged = merge_object_config({"Rigid": [{"name": "bowl"}]}, {"Geometry": [{"name": "wall"}]})
        self.assertEqual(merged["Rigid"], [{"name": "bowl"}])
        self.assertEqual(merged["Geometry"], [{"name": "wall"}])


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        layout = self.root / "Assets" / "Eval_Layout" / "RoboDojo" / "arx_x5" / "100"
        layout.mkdir(parents=True)
        (layout / "stack_bowls_2.json").write_text("{}")
        (layout / "stack_bowls_0.json").write_text("{}")
        (layout / "hang_mugs_0.json").write_text("{}")
        other = self.root / "Assets" / "Eval_Layout" / "RoboDojo" / "arx_x5" / "7"
        other.mkdir()
        (other / "stack_bowls_1.json").write_text("{}")
        self.catalog = SceneCatalog(self.root, "arx_x5", {
            "common": {"scene_config": "default", "robot_config": "dual_x5", "camera_config": "camera_config"},
            "tasks": {
                "stack_bowls": {},
                "hang_mugs": {"data_source": "teleop"},
                "match_and_pick_from_conveyor": {"scene_config": "conveyor"},
            },
        })

    def tearDown(self):
        self.tmp.cleanup()

    def test_layouts_follow_filename_order_and_skip_other_scenes(self):
        self.assertEqual(self.catalog.layouts("stack_bowls", 100), [0, 1])
        self.assertEqual(self.catalog.seeds("stack_bowls"), [7, 100])
        self.assertEqual(self.catalog.switchable_tasks("stack_bowls"), ["hang_mugs", "stack_bowls"])
        self.assertFalse(self.catalog.compatible("match_and_pick_from_conveyor", "stack_bowls"))


class BindTests(unittest.TestCase):
    def test_rebinds_without_closing(self):
        class SeedManager:
            def __init__(self):
                self.config = {"task_name": "stack_bowls", "seed": 100}
                self.task_name = "stack_bowls"
                self.seed_info = {}

            def init_eval(self):
                self.seed_info = {0: {}, 1: {}}

        class Env:
            def __init__(self):
                self.eval_cfg = {}
                self.seed_manager = SeedManager()
                self.scene_manager = type("S", (), {"layout_manager": type("L", (), {"task_config": None})()})()
                self.obs_manager = type("O", (), {"task_name": "old"})()
                self.datagen = type("D", (), {"task_name": "old"})()
                self.closed = False

            def close(self):
                self.closed = True

            def reset(self):
                self.closed = True

            def run_reward(self):
                return "old"

            def get_score(self):
                return "old"

        class Task:
            def run_reward(self):
                return self._helper()

            def _helper(self):
                return "new"

            def get_score(self):
                return "new"

            def reset(self):
                raise AssertionError("environment reset must stay in place")

        env = Env()
        bind_running_task(env, "hang_mugs", 100, 1, Task, {"Rigid": []}, 700)
        self.assertFalse(env.closed)
        self.assertEqual(env.task_name, "hang_mugs")
        self.assertEqual(env.seed_manager.config["seed"], 100)
        self.assertEqual(env.run_reward(), "new")
        self.assertEqual(env.step_lim, 700)
        self.assertEqual(env.datagen.task_name, "hang_mugs")
        env.reset()
        self.assertTrue(env.closed)
        with self.assertRaises(ValueError):
            bind_running_task(env, "hang_mugs", 100, 9, Task, {"Rigid": []}, 700)

    def test_copies_task_constants_onto_the_live_env(self):
        class SeedManager:
            def __init__(self):
                self.config = {"task_name": "stack_bowls", "seed": 100}
                self.task_name = "stack_bowls"
                self.seed_info = {0: {}}

            def init_eval(self):
                return None

        class Env:
            def __init__(self):
                self.eval_cfg = {}
                self.seed_manager = SeedManager()
                self.scene_manager = type("S", (), {"layout_manager": type("L", (), {"task_config": None})()})()

        class Toast:
            BREAD_LABELS = ("bread_0", "bread_1")

            def __init__(self, config, app, **kwargs):
                self.step_lim = 10
                self.OPS = ["plus", "minus"]

            def run_reward(self):
                return (self.BREAD_LABELS, self.OPS)

        class Plain:
            def run_reward(self):
                return "plain"

        env = Env()
        bind_running_task(env, "make_toast", 0, 0, Toast, {"Rigid": []}, 300)
        self.assertEqual(env.run_reward(), (("bread_0", "bread_1"), ["plus", "minus"]))
        self.assertEqual(env.step_lim, 300)
        bind_running_task(env, "align_blocks", 0, 0, Plain, {"Rigid": []}, 400)
        self.assertFalse(hasattr(env, "BREAD_LABELS"))
        self.assertFalse(hasattr(env, "OPS"))
        self.assertEqual(env.run_reward(), "plain")


class PreviewTests(unittest.TestCase):
    def setUp(self):
        try:
            import numpy as np
            from robodojo_vr.preview_view import compose_views, observation_views
        except ModuleNotFoundError:
            self.skipTest("numpy is not installed in this interpreter")
        self.np = np
        self.compose_views = compose_views
        self.observation_views = observation_views

    def test_wrists_sit_under_the_head(self):
        np = self.np
        head = np.zeros((4, 4, 3), dtype=np.uint8)
        left = np.full((4, 4, 3), 1, dtype=np.uint8)
        right = np.full((2, 2, 3), 2, dtype=np.uint8)
        image = self.compose_views(head, left, right)
        self.assertEqual(image.shape, (6, 4, 3))
        self.assertEqual(int(image[4, 0, 0]), 1)
        self.assertEqual(int(image[4, 2, 0]), 2)

    def test_missing_wrist_keeps_the_head(self):
        observation = {"vision": {"cam_head": {"color": self.np.zeros((2, 2, 3), dtype=self.np.uint8)}}}
        self.assertEqual(self.observation_views(observation).shape, (2, 2, 3))

    def test_side_views_sit_beside_the_center(self):
        np = self.np
        from robodojo_vr.side_view import COMPOSITE_H, COMPOSITE_W, HEAD_H, HEAD_W, SIDE_W, look_at_wxyz
        head = np.zeros((8, 8, 3), dtype=np.uint8)
        left = np.full((8, 8, 3), 1, dtype=np.uint8)
        right = np.full((8, 8, 3), 2, dtype=np.uint8)
        from_left = np.full((8, 8, 3), 7, dtype=np.uint8)
        from_right = np.full((8, 8, 3), 8, dtype=np.uint8)
        image = self.compose_views(head, left, right, from_left=from_left, from_right=from_right)
        self.assertEqual(image.shape, (COMPOSITE_H, COMPOSITE_W, 3))
        self.assertEqual(int(image[0, 0, 0]), 7)
        self.assertEqual(int(image[0, SIDE_W + HEAD_W // 2, 0]), 0)
        self.assertEqual(int(image[0, -1, 0]), 8)
        self.assertEqual(int(image[HEAD_H + 4, SIDE_W + 4, 0]), 1)
        self.assertEqual(int(image[HEAD_H + 4, SIDE_W + HEAD_W - 4, 0]), 2)
        quat = look_at_wxyz((-1.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        self.assertAlmostEqual(float(np.linalg.norm(quat)), 1.0, places=6)
        forward = _rotate_wxyz(quat, np.array([0.0, 0.0, -1.0]))
        self.assertTrue(np.allclose(forward, [1.0, 0.0, 0.0], atol=1e-6))

    def test_side_cameras_look_across_the_table(self):
        np = self.np
        from robodojo_vr.side_view import LEFT_EYE, LOOK_TARGET, RIGHT_EYE, _rgb, look_at_wxyz
        left = _rotate_wxyz(look_at_wxyz(LEFT_EYE, LOOK_TARGET), np.array([0.0, 0.0, -1.0]))
        right = _rotate_wxyz(look_at_wxyz(RIGHT_EYE, LOOK_TARGET), np.array([0.0, 0.0, -1.0]))
        self.assertAlmostEqual(float(left[2]), 0.0, places=5)
        self.assertAlmostEqual(float(right[2]), 0.0, places=5)
        self.assertGreater(float(left[0]), 0.9)
        self.assertLess(float(right[0]), -0.9)
        self.assertAlmostEqual(LEFT_EYE[1], LOOK_TARGET[1])
        self.assertAlmostEqual(LEFT_EYE[2], LOOK_TARGET[2])
        self.assertLess(LOOK_TARGET[2], 0.9)

        class _Camera:
            def __init__(self, frame):
                self.frame = frame

            def get_rgba(self):
                return self.frame

        batched = np.zeros((1, 2, 2, 4), dtype=np.uint8)
        batched[0, 0, 0] = (9, 8, 7, 255)
        image = _rgb(_Camera(batched))
        self.assertEqual(image.shape, (2, 2, 3))
        self.assertEqual(int(image[0, 0, 0]), 9)
        linear = np.full((2, 2, 4), 0.2, dtype=np.float32)
        linear[0, 0, 0] = 0.5
        linear[0, 0, 1] = 0.25
        linear[0, 0, 2] = 0.0
        image = _rgb(_Camera(linear))
        self.assertEqual(image.dtype, np.uint8)
        self.assertEqual(int(image[0, 0, 0]), 127)
        self.assertEqual(int(image[0, 0, 1]), 63)
        self.assertGreater(int(image[1, 1, 0]), 40)
        mosaic = np.zeros((8, 8, 3), dtype=np.uint8)
        mosaic[:4, :4] = (10, 20, 30)
        mosaic[:4, 4:] = (200, 0, 0)
        mosaic[4:, :4] = (0, 200, 0)
        mosaic[4:, 4:] = (0, 0, 200)
        image = _rgb(_Camera(np.concatenate([mosaic, np.full(mosaic.shape[:2] + (1,), 255, dtype=np.uint8)], axis=2)))
        self.assertEqual(image.shape, (4, 4, 3))
        self.assertEqual(int(image[0, 0, 0]), 10)
        self.assertEqual(int(image[3, 3, 2]), 30)

    def test_side_cameras_drop_the_time_query(self):
        from robodojo_vr.side_view import _stop_time_queries

        class _Subscription:
            def __init__(self):
                self.dropped = False

            def unsubscribe(self):
                self.dropped = True

        class _Camera:
            def __init__(self):
                self.paused = False
                self._timer_reset_callback = _Subscription()

            def pause(self):
                self.paused = True

            def resume(self):
                raise AssertionError("play must not rearm the time query")

        camera = _Camera()
        subscription = camera._timer_reset_callback
        _stop_time_queries(camera)
        self.assertTrue(camera.paused)
        self.assertTrue(subscription.dropped)
        self.assertIsNone(camera._timer_reset_callback)
        camera.resume()


def _rotate_wxyz(quat, vector):
    import numpy as np
    w, x, y, z = quat
    u = np.array([x, y, z])
    return 2 * np.dot(u, vector) * u + (w * w - np.dot(u, u)) * vector + 2 * w * np.cross(u, vector)


if __name__ == "__main__":
    unittest.main()
