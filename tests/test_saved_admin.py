import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "vr")]
from robodojo_vr import saved_admin


class SavedAdminTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.run = self.root / "vr_record_20261021_145622"
        self.run.mkdir()
        self.add("aaaa-1", frames=10)
        self.add("bbbb-2", frames=20, success=True)
        self.add("cccc-3", frames=30, interrupted=True)

    def tearDown(self):
        self.temp.cleanup()

    def add(self, episode_id, **fields):
        row = {"episode_id": episode_id, "task": "stack_bowls", "layout_id": 7,
               "frames": 10, "success": False, "interrupted": False,
               "scene_key": {"seed_dir": 0},
               "videos": {"cam_head": f"episodes/{episode_id}/cam_head.mp4"}}
        row.update(fields)
        folder = self.run / "episodes" / episode_id
        folder.mkdir(parents=True)
        (folder / "metadata.json").write_text("{}\n")
        index = self.run / ("interrupted.jsonl" if row["interrupted"] else "meta.jsonl")
        with index.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")

    def ids(self, name):
        path = self.run / name
        if not path.exists():
            return []
        return [json.loads(line)["episode_id"] for line in path.read_text().splitlines() if line.strip()]

    def test_drop_last_saved_keeps_the_rest(self):
        self.assertEqual(saved_admin.main(["--root", str(self.root), "drop"]), 0)
        self.assertEqual(self.ids("meta.jsonl"), ["aaaa-1"])
        self.assertEqual(self.ids("interrupted.jsonl"), ["cccc-3"])
        self.assertFalse((self.run / "episodes/bbbb-2").exists())
        self.assertTrue((self.run / "episodes/aaaa-1").is_dir())

    def test_drop_by_number_and_prefix(self):
        self.assertEqual(saved_admin.main(["--root", str(self.root), "drop", "1"]), 0)
        self.assertEqual(self.ids("meta.jsonl"), ["bbbb-2"])
        self.assertEqual(saved_admin.main(["--root", str(self.root), "drop", "cccc"]), 0)
        self.assertEqual(self.ids("interrupted.jsonl"), [])
        self.assertFalse((self.run / "episodes/cccc-3").exists())

    def test_saved_lists_numbers(self):
        from io import StringIO
        buf = StringIO()
        with mock.patch("sys.stdout", buf):
            self.assertEqual(saved_admin.main(["--root", str(self.root), "saved"]), 0)
        text = buf.getvalue()
        self.assertIn("1  失败  stack_bowls  种子 0  布局 7  10 帧", text)
        self.assertIn("2  成功  stack_bowls  种子 0  布局 7  20 帧", text)
        self.assertIn("3  中断  stack_bowls  种子 0  布局 7  30 帧", text)

    def test_watch_opens_the_head_video(self):
        from io import StringIO
        video = self.run / "episodes/bbbb-2/cam_head.mp4"
        video.write_bytes(b"video")
        buf = StringIO()
        with mock.patch.dict(os.environ, {"DISPLAY": ":1"}, clear=False), \
             mock.patch("robodojo_vr.saved_admin.shutil.which", return_value="/usr/bin/xdg-open"), \
             mock.patch("robodojo_vr.saved_admin.subprocess.Popen") as opened, \
             mock.patch("sys.stdout", buf):
            self.assertEqual(saved_admin.main(["--root", str(self.root), "watch", "2"]), 0)
        opened.assert_called_once()
        self.assertEqual(opened.call_args.args[0], ["xdg-open", str(video)])
        self.assertIn(str(video), buf.getvalue())
        self.assertIn("种子 0", buf.getvalue())

    def test_empty_run_does_not_delete_an_older_one(self):
        newer = self.root / "vr_record_20261021_150000"
        newer.mkdir()
        self.assertEqual(saved_admin.main(["--root", str(self.root), "drop"]), 1)
        self.assertEqual(self.ids("meta.jsonl"), ["aaaa-1", "bbbb-2"])

    def test_retire_renames_directory_and_log(self):
        log = self.root / f"{self.run.name}.log"
        log.write_text("log")
        with mock.patch.object(saved_admin, "container_running", return_value=False):
            self.assertEqual(saved_admin.main(["--root", str(self.root), "drop", "run"]), 0)
        self.assertFalse(self.run.exists())
        retired = self.root / f"{self.run.name}_作废"
        self.assertTrue((retired / "episodes/aaaa-1").is_dir())
        self.assertTrue((self.root / f"{retired.name}.log").is_file())
        self.assertFalse(log.exists())

    def test_retire_refuses_while_simulation_is_running(self):
        with mock.patch.object(saved_admin, "container_running", return_value=True):
            with self.assertRaises(SystemExit):
                saved_admin.main(["--root", str(self.root), "drop", "run"])
        self.assertTrue(self.run.is_dir())

    def test_drop_removes_a_row_committed_by_the_recorder(self):
        sys.path[:0] = [str(ROOT / "bundle/RoboDojo")]
        from robodojo_vr.recording import commit_index
        run = self.root / "vr_record_20261021_160000"
        run.mkdir()
        episode = run / "episodes" / "locked-1"
        episode.mkdir(parents=True)
        commit_index(run / "meta.jsonl", {"episode_id": "locked-1", "task": "stack_bowls",
                                          "layout_id": 1, "frames": 8, "success": False})
        self.assertEqual(saved_admin.main(["--root", str(self.root), "drop", "1", run.name]), 0)
        self.assertFalse(episode.exists())
        self.assertEqual((run / "meta.jsonl").read_text().strip(), "")

    def test_ambiguous_prefix_refuses(self):
        self.add("bbbb-9", frames=40)
        with self.assertRaises(SystemExit):
            saved_admin.main(["--root", str(self.root), "drop", "bbbb"])
        self.assertTrue((self.run / "episodes/bbbb-2").is_dir())
        self.assertTrue((self.run / "episodes/bbbb-9").is_dir())


if __name__ == "__main__":
    unittest.main()
