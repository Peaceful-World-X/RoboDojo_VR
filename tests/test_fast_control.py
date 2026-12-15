from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "vr"), str(ROOT / "bundle/RoboDojo")]
from env.robot_manager.control_manager import ControlManager, MetaControl
from robodojo_vr.fast_control import install


class Arm:
    device = "cpu"
    def __init__(self):
        self.data = SimpleNamespace(joint_pos=torch.zeros((1,8)))
        self.position = torch.zeros((1,8))
        self.velocity = torch.zeros((1,8))
    def set_joint_position_target(self, value, joint_ids, env_ids):
        self.position[:, joint_ids] = value
    def set_joint_velocity_target(self, value, joint_ids, env_ids):
        self.velocity[:, joint_ids] = value


def manager():
    rm = SimpleNamespace()
    rm.robot_list = [SimpleNamespace(arm_name=side+"_arm", gripper_name=side+"_ee", robot_type="arm",
                         arm_joint_indices=list(range(6)), gripper_joint_indices=[6,7],
                         ee_type="gripper", gripper_scale=[-.01,.044], gripper_move={"mimic":["joint8",1,0]})
                     for side in ("left","right")]
    rm.robot_key = [Arm(),Arm()]
    rm.process_name = lambda value: value + "_joint_state"
    rm.restore_name = lambda value: value.removesuffix("_joint_state")
    rm.get_robot_obs_name = lambda: [rm.process_name(name) for robot in rm.robot_list for name in (robot.arm_name, robot.gripper_name)]
    rm.get_robot_by_gripper_name = lambda name: next(r for r in rm.robot_list if r.gripper_name == name)
    rm.get_end_effector_real_val = lambda robot, env_idx_list=None: {0: rm.robot_key[rm.robot_list.index(robot)].data.joint_pos[0,6:].numpy().copy()}
    rm.control_manager = ControlManager(1,rm)
    for key in rm.get_robot_obs_name():
        rm.control_manager.prev_control[0][key] = {"position": [0,0] if "ee_joint" in key else [0]*6,"velocity":0}
    return rm


class FastControlTests(unittest.TestCase):
    def test_arm_limiter_matches_official_and_keeps_the_jaws_paired(self):
        reference, candidate = manager(), manager()
        install(SimpleNamespace(robot_manager=candidate,num_envs=1))
        generator = np.random.default_rng(12)
        for tick in range(40):
            controls = {}
            for i, robot in enumerate(reference.robot_list):
                actual = float(generator.uniform(-.01,.044))
                for rm in (reference, candidate):
                    rm.robot_key[i].data.joint_pos[0,6:] = actual
                if tick % 3 != 0:
                    controls[reference.process_name(robot.arm_name)] = {"position": generator.uniform(-.3,.3,6).tolist(),
                                                                       "velocity": generator.uniform(-.1,.1,6).tolist()}
                if tick % 5 != 0:
                    controls[reference.process_name(robot.gripper_name)] = {"position":[float(generator.uniform(-.01,.044))]*2}
            for rm in (reference, candidate):
                rm.control_manager.push([0], [[controls]])
            expected = reference.control_manager.pop([0])[0].get_action(reference,0)
            candidate.control_robot(candidate.control_manager.pop([0]))
            for i, robot in enumerate(reference.robot_list):
                q = expected[reference.process_name(robot.arm_name)]
                np.testing.assert_allclose(candidate.robot_key[i].position[0, :6].numpy(),
                                           np.asarray(q["position"]), atol=1e-6)
                np.testing.assert_allclose(candidate.robot_key[i].velocity[0, :6].numpy(),
                                           np.broadcast_to(q["velocity"], (6,)), atol=1e-6)
                # The fast path deliberately replaces the official 20%-of-scale
                # clamp with the paired jaw command. Both jaws share one target;
                # exact equality with the official gripper value is not wanted.
                jaws = candidate.robot_key[i].position[0, 6:].numpy()
                self.assertEqual(float(jaws[0]), float(jaws[1]))
                self.assertTrue(np.isfinite(jaws).all())
                self.assertTrue(np.isfinite(candidate.robot_key[i].velocity[0, 6:].numpy()).all())
                for name in reference.get_robot_obs_name():
                    np.testing.assert_allclose(candidate.control_manager.prev_control[0][name]["position"],
                                               reference.control_manager.prev_control[0][name]["position"],atol=1e-7)


if __name__ == "__main__":
    unittest.main()
