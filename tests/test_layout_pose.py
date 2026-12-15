import os
import json
import unittest
from pathlib import Path

from robodojo_vr.layout_pose import assign_saved_poses, labeled_poses, live_labeled_objects


class _Body:
    def __init__(self, label, pos, category=None, category_idx=None, scale=None):
        self.default_pos = tuple(pos)
        self.default_ori = (1.0, 0.0, 0.0, 0.0)
        self.model_name = category
        self.scale = scale
        self.instance_config = {
            "label": label, "category": category, "category_idx": category_idx,
            "default_pos": list(pos), "default_ori": [1, 0, 0, 0], "scale": scale,
        }


class _Named:
    def __init__(self, name):
        self.category_name = name


class _FixtureEnv:
    def __init__(self, room, table):
        self.scene_manager = type("Scene", (), {"_rooms": [_Named(room)], "_tables": [_Named(table)]})()


class _Scene:
    def __init__(self, objects):
        self._rigid_and_dynamic_objects = [{obj.instance_config["label"]: obj for obj in objects}]
        self._articulation_objects = [{}]
        self._garment_objects = [{}]
        self._geometry_objects = [{}]
        self._fluid_objects = [{}]


class _Env:
    def __init__(self, objects):
        self.scene_manager = _Scene(objects)


class LayoutPoseTests(unittest.TestCase):
    def test_same_labels_take_the_new_pose(self):
        live = live_labeled_objects(_Env([_Body("bowl0", (0, 0, 1)), _Body("bowl1", (1, 0, 1))]))
        layout = {"Rigid": {"bowl": [
            {"label": "bowl0", "default_pos": [0.2, -0.1, 0.79], "default_ori": [1, 0, 0, 0]},
            {"label": "bowl1", "default_pos": [-0.2, -0.2, 0.79], "default_ori": [0, 1, 0, 0]},
        ]}}
        self.assertTrue(assign_saved_poses(live, layout))
        self.assertEqual(live["bowl0"].default_pos, (0.2, -0.1, 0.79))
        self.assertEqual(live["bowl1"].default_ori, (0.0, 1.0, 0.0, 0.0))
        self.assertEqual(live["bowl0"].instance_config["default_pos"], [0.2, -0.1, 0.79])

    def test_different_object_set_is_left_alone(self):
        live = live_labeled_objects(_Env([_Body("bowl0", (0, 0, 1))]))
        layout = {"Rigid": {"bowl": [
            {"label": "bowl0", "default_pos": [0, 0, 1]},
            {"label": "cup0", "default_pos": [0, 0, 1]},
        ]}}
        self.assertFalse(assign_saved_poses(live, layout))
        self.assertEqual(live["bowl0"].default_pos, (0, 0, 1))

    def test_stack_bowls_layouts_share_labels(self):
        root = Path(os.environ.get("ROBODOJO_ASSETS", Path(__file__).resolve().parents[1] / "assets/Assets")) / ("Eval_Layout/RoboDojo/arx_x5/100")
        first = root / "stack_bowls_0.json"
        second = root / "stack_bowls_1.json"
        if not first.is_file() or not second.is_file():
            self.skipTest("stack_bowls layouts are not on this machine")
        layout0 = json.loads(first.read_text())
        layout1 = json.loads(second.read_text())
        poses0 = labeled_poses(layout0)
        poses1 = labeled_poses(layout1)
        self.assertEqual(set(poses0), set(poses1))
        self.assertNotEqual(poses0["bowl0"][0], poses1["bowl0"][0])
        live = live_labeled_objects(_Env([_Body(label, pose[0]) for label, pose in poses0.items()]))
        self.assertTrue(assign_saved_poses(live, layout1))
        self.assertEqual(live["bowl0"].default_pos, poses1["bowl0"][0])

    def test_fold_clothes_is_spawned_again(self):
        root = Path(os.environ.get("ROBODOJO_ASSETS", Path(__file__).resolve().parents[1] / "assets/Assets")) / ("Eval_Layout/RoboDojo/arx_x5/1")
        first = root / "fold_clothes_0.json"
        second = root / "fold_clothes_1.json"
        if not first.is_file() or not second.is_file():
            self.skipTest("fold_clothes layouts are not on this machine")
        layout0 = json.loads(first.read_text())
        layout1 = json.loads(second.read_text())
        shirt0 = layout0["Garment"]["Top_Long"][0]
        shirt1 = layout1["Garment"]["Top_Long"][0]
        self.assertNotEqual(shirt0["category_idx"], shirt1["category_idx"])
        live = live_labeled_objects(_Env([_Body("target", shirt0["default_pos"]), _Body("camera_stand", (0, 0, 0))]))
        self.assertFalse(assign_saved_poses(live, layout1))
        self.assertEqual(live["target"].default_pos, tuple(shirt0["default_pos"]))

    def test_different_model_is_spawned_again(self):
        live = {"mug": _Body("mug", (0, 0, 1), category="mug", category_idx=1)}
        layout = {"Rigid": {"mug": [
            {"label": "mug", "category_idx": 4, "default_pos": [0.2, 0, 1], "default_ori": [1, 0, 0, 0]},
        ]}}
        self.assertFalse(assign_saved_poses(live, layout))
        self.assertEqual(live["mug"].default_pos, (0, 0, 1))

    def test_different_room_is_spawned_again(self):
        live = {"bowl0": _Body("bowl0", (0, 0, 1), category="bowl", category_idx=10, scale=[1, 1, 1])}
        layout = {"Rigid": {"bowl": [
            {"label": "bowl0", "category_idx": 10, "scale": [1, 1, 1], "default_pos": [0.1, 0, 1], "default_ori": [1, 0, 0, 0]},
        ]}, "Room": {"default": "Simple_Room_red"}, "Table": {"default": "material_0122"}}
        env = _FixtureEnv("Simple_Room_green_0", "material_0122")
        self.assertFalse(assign_saved_poses(live, layout, env))
        same_room = _FixtureEnv("Simple_Room_red_0", "material_0122")
        self.assertTrue(assign_saved_poses(live, layout, same_room))
        self.assertEqual(live["bowl0"].default_pos, (0.1, 0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
