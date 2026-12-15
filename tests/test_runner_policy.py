import ast
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class RunnerPolicyTests(unittest.TestCase):
    def test_paused_render_is_disabled_only_for_headless(self):
        source = (ROOT / "vr/runner.py").read_text()
        tree = ast.parse(source)
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "paused_render_enabled")
        namespace = {}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(ROOT / "vr/runner.py"), "exec"), namespace)
        self.assertFalse(namespace["paused_render_enabled"](True))
        self.assertTrue(namespace["paused_render_enabled"](False))

    def test_async_recorder_owns_video_stream(self):
        source = (ROOT / "vr/runner.py").read_text()
        tree = ast.parse(source)
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "configure_recording_video")
        namespace = {}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(ROOT / "vr/runner.py"), "exec"), namespace)

        class Recorder:
            save_videos = True
            worker = object()

        class Env:
            datagen_skip_video = False

        env = Env()
        namespace["configure_recording_video"](env, Recorder(), False)
        self.assertTrue(env.datagen_skip_video)

        class SyncRecorder:
            save_videos = True
            worker = None

        namespace["configure_recording_video"](env, SyncRecorder(), False)
        self.assertFalse(env.datagen_skip_video)


if __name__ == "__main__":
    unittest.main()
