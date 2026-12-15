import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vr"))
from robodojo_vr.render_sync import bind_fabric_last_substep, bind_particle_usd_last_substep, bind_picture_sync, install, layout_switch_flushes, needs_particle_picture, set_fluid_surface, SETTINGS


class RenderSyncTests(unittest.TestCase):
    def test_disabled_gpu_transform_export_is_enabled_before_forward(self):
        values = {key: False for key in SETTINGS}
        def forward():
            self.assertTrue(all(values.values()))
        context = SimpleNamespace(device="cuda:0", cfg=SimpleNamespace(use_fabric=True),
                                  _fabric_iface=object(), forward=Mock(side_effect=forward))
        settings = SimpleNamespace(get=values.get, set_bool=lambda key, value: values.update({key: value}))
        carb = ModuleType("carb")
        module = ModuleType("carb.settings")
        module.get_settings = lambda: settings
        carb.settings = module
        extension = {"enabled": False}
        manager = SimpleNamespace(is_extension_enabled=lambda name: extension["enabled"],
                                  set_extension_enabled_immediate=lambda name, value: extension.update(enabled=value))
        app = ModuleType("omni.kit.app")
        app.get_app = lambda: SimpleNamespace(get_extension_manager=lambda: manager)
        omni = ModuleType("omni")
        kit = ModuleType("omni.kit")
        kit.app = app
        omni.kit = kit
        with patch.dict(sys.modules, {"carb": carb, "carb.settings": module,
                                     "omni": omni, "omni.kit": kit, "omni.kit.app": app}):
            report = install(SimpleNamespace(sim=SimpleNamespace(sim=context)))
        self.assertEqual(report["before"], {key: False for key in SETTINGS})
        self.assertFalse(report["extension_enabled_before"])
        self.assertTrue(report["extension_enabled_after"])
        context.forward.assert_called_once()

    def test_gpu_without_fabric_fails_instead_of_silently_showing_static_robots(self):
        for use_fabric, interface in ((False, object()), (True, None)):
            context = SimpleNamespace(device="cuda:0", cfg=SimpleNamespace(use_fabric=use_fabric),
                                      _fabric_iface=interface)
            with self.assertRaisesRegex(RuntimeError, "active Fabric"):
                install(SimpleNamespace(sim=SimpleNamespace(sim=context)))

    def test_cpu_does_not_require_a_fabric_interface(self):
        calls = []
        physx = ModuleType("omni.physx")
        physx.get_physx_interface = lambda: SimpleNamespace(
            update_transformations=lambda *args: calls.append(args))
        omni = ModuleType("omni")
        omni.physx = physx
        view = Mock()
        env = SimpleNamespace(
            sim=SimpleNamespace(sim=SimpleNamespace(device="cpu", physics_sim_view=view, is_playing=lambda: True)),
            scene_manager=SimpleNamespace(_fluid_objects=[{}], _garment_objects=[{}]),
            render=Mock(return_value="frame"))
        with patch.dict(sys.modules, {"omni": omni, "omni.physx": physx}):
            report = install(env)
            self.assertEqual(env.render(), "frame")
        self.assertFalse(report["required"])
        self.assertIn(report["picture"], ("usd", "fabric"))
        self.assertTrue(report["picture_sync"])
        view.update_articulations_kinematic.assert_called_once()
        self.assertEqual(calls, [(True, False, False)])
        self.assertFalse(install(env)["picture_sync"])

    def test_cloth_and_liquid_copy_particles_and_a_rigid_scene_does_not(self):
        self.assertFalse(needs_particle_picture(SimpleNamespace()))
        self.assertFalse(needs_particle_picture(SimpleNamespace(
            scene_manager=SimpleNamespace(_fluid_objects=[{}], _garment_objects=[{}]))))
        self.assertTrue(needs_particle_picture(SimpleNamespace(
            scene_manager=SimpleNamespace(_fluid_objects=[{"water": object()}], _garment_objects=[{}]))))
        self.assertTrue(needs_particle_picture(SimpleNamespace(
            scene_manager=SimpleNamespace(_fluid_objects=[{}], _garment_objects=[{"shirt": object()}]))))
        calls = []
        physx = ModuleType("omni.physx")
        physx.get_physx_interface = lambda: SimpleNamespace(
            update_transformations=lambda *args: calls.append(args))
        omni = ModuleType("omni")
        omni.physx = physx
        env = SimpleNamespace(
            scene_manager=SimpleNamespace(_fluid_objects=[{"water": object()}], _garment_objects=[{}]),
            render=Mock(return_value="frame"))
        with patch.dict(sys.modules, {"omni": omni, "omni.physx": physx}):
            self.assertTrue(bind_picture_sync(env))
            env.render()
        self.assertEqual(calls, [(True, False, True)])


class FabricDrawTests(unittest.TestCase):
    def test_flag_stays_on_while_the_frame_is_drawn(self):
        flags = []
        settings = SimpleNamespace(set_bool=lambda key, value: flags.append((key, value)))
        carb = ModuleType("carb")
        module = ModuleType("carb.settings")
        module.get_settings = lambda: settings
        carb.settings = module
        seen = {}

        def draw():
            seen["during"] = list(flags)
            return "frame"

        iface = SimpleNamespace(force_update=lambda *_args: flags.append(("update", True)))
        env = SimpleNamespace(
            _vr_fabric=iface,
            sim=SimpleNamespace(sim=SimpleNamespace(physics_sim_view=None, is_playing=lambda: True)),
            render=draw,
        )
        with patch.dict(sys.modules, {"carb": carb, "carb.settings": module}):
            self.assertTrue(bind_picture_sync(env))
            self.assertEqual(env.render(), "frame")
        self.assertEqual(seen["during"], [("/physics/fabricUpdateTransformations", True), ("update", True)])
        self.assertEqual(flags[-1], ("/physics/fabricUpdateTransformations", False))

    def test_paused_draw_does_not_call_force_update(self):
        flags = []
        settings = SimpleNamespace(set_bool=lambda key, value: flags.append((key, value)))
        carb = ModuleType("carb")
        module = ModuleType("carb.settings")
        module.get_settings = lambda: settings
        carb.settings = module
        iface = SimpleNamespace(force_update=lambda *_args: flags.append(("update", True)))
        env = SimpleNamespace(
            _vr_fabric=iface,
            sim=SimpleNamespace(sim=SimpleNamespace(physics_sim_view=None, is_playing=lambda: False)),
            render=lambda: "frame",
        )
        with patch.dict(sys.modules, {"carb": carb, "carb.settings": module}):
            self.assertTrue(bind_picture_sync(env))
            self.assertEqual(env.render(), "frame")
        self.assertEqual([item for item in flags if item[0] == "update"], [])
        self.assertEqual(flags[0], ("/physics/fabricUpdateTransformations", True))
        self.assertEqual(flags[-1], ("/physics/fabricUpdateTransformations", False))

    def test_layout_reset_flushes_while_paused(self):
        flags = []
        settings = SimpleNamespace(set_bool=lambda key, value: flags.append((key, value)))
        carb = ModuleType("carb")
        module = ModuleType("carb.settings")
        module.get_settings = lambda: settings
        carb.settings = module
        iface = SimpleNamespace(force_update=lambda *_args: flags.append(("update", True)))
        env = SimpleNamespace(
            _vr_fabric=iface,
            _vr_defer_fabric_flush=True,
            _vr_force_picture_flush=True,
            sim=SimpleNamespace(sim=SimpleNamespace(physics_sim_view=None, is_playing=lambda: False)),
            render=lambda: "frame",
        )
        with patch.dict(sys.modules, {"carb": carb, "carb.settings": module}):
            self.assertTrue(bind_picture_sync(env))
            self.assertEqual(env.render(), "frame")
        self.assertIn(("update", True), flags)


class LayoutSwitchTests(unittest.TestCase):
    def test_next_layout_pose_swap_flushes_and_a_rebuild_does_not(self):
        self.assertTrue(layout_switch_flushes(False))
        self.assertFalse(layout_switch_flushes(True))


class FabricSubstepTests(unittest.TestCase):
    def test_only_the_last_substep_copies_poses(self):
        flags = []
        settings = SimpleNamespace(set_bool=lambda key, value: flags.append(value))
        steps = []
        env = SimpleNamespace(sim_step=lambda: steps.append(len(flags)))
        self.assertTrue(bind_fabric_last_substep(env, settings, 4))
        for _ in range(8):
            env.sim_step()
        self.assertEqual(flags, [True, False, True, False])
        self.assertFalse(bind_fabric_last_substep(env, settings, 4))

    def test_liquid_particles_copy_on_the_drawn_substep_only(self):
        flags = []
        settings = SimpleNamespace(set_bool=lambda key, value: flags.append((key, value)))
        env = SimpleNamespace(
            sim_step=lambda: None,
            scene_manager=SimpleNamespace(_fluid_objects=(["wine"],), _garment_objects=()),
        )
        self.assertTrue(bind_fabric_last_substep(env, settings, 4))
        for _ in range(4):
            env.sim_step()
        particle = [item for item in flags if item[0] == "/physics/updateParticlesToUsd"]
        rigid = [item for item in flags if item[0] == "/physics/updateToUsd"]
        self.assertEqual(particle, [("/physics/updateParticlesToUsd", True), ("/physics/updateParticlesToUsd", False)])
        self.assertEqual(rigid, [("/physics/updateToUsd", True), ("/physics/updateToUsd", False)])

    def test_live_path_uploads_liquid_only_on_the_drawn_substep(self):
        flags = []
        settings = SimpleNamespace(set_bool=lambda key, value: flags.append((key, value)))
        env = SimpleNamespace(
            sim_step=lambda: None,
            scene_manager=SimpleNamespace(_fluid_objects=(["wine"],), _garment_objects=()),
        )
        self.assertTrue(bind_particle_usd_last_substep(env, settings, 4))
        for _ in range(4):
            env.sim_step()
        particle = [item for item in flags if item[0] == "/physics/updateParticlesToUsd"]
        self.assertEqual(particle, [
            ("/physics/updateParticlesToUsd", False),
            ("/physics/updateParticlesToUsd", False),
            ("/physics/updateParticlesToUsd", False),
            ("/physics/updateParticlesToUsd", True),
            ("/physics/updateParticlesToUsd", False),
        ])
        self.assertNotIn(("/physics/fabricUpdateTransformations", True), flags)

    def test_the_liquid_surface_is_built_only_on_the_drawn_substep(self):
        class Attr:
            def __init__(self):
                self.value = True
                self.sets = []

            def IsValid(self):
                return True

            def Get(self):
                return self.value

            def Set(self, value):
                self.value = value
                self.sets.append(value)

        class Prim:
            def __init__(self, attr):
                self.attr = attr

            def GetAttribute(self, name):
                return self.attr

        class System:
            def __init__(self, prim):
                self.prim = prim

            def GetPrim(self):
                return self.prim

        attr = Attr()
        env = SimpleNamespace(
            sim_step=lambda: None,
            scene_manager=SimpleNamespace(
                _fluid_objects=({"wine": SimpleNamespace(particle_system=System(Prim(attr)))},),
                _garment_objects=(),
            ),
        )
        settings = SimpleNamespace(set_bool=lambda key, value: None)
        self.assertTrue(bind_particle_usd_last_substep(env, settings, 4))
        seen = []
        for _ in range(4):
            env.sim_step()
            seen.append(attr.value)
        self.assertEqual(seen, [True, True, True, True])
        self.assertEqual(attr.sets, [])
        self.assertEqual(set_fluid_surface(env, False), 0)
        self.assertTrue(attr.value)

    def test_a_command_ends_with_the_liquid_still_on(self):
        class Attr:
            def __init__(self):
                self.value = True

            def IsValid(self):
                return True

            def Get(self):
                return self.value

            def Set(self, value):
                self.value = value

        attr = Attr()

        class Prim:
            def __init__(self):
                pass

            def GetAttribute(self, name):
                return attr

        class System:
            def GetPrim(self):
                return Prim()

        steps = []

        def sim_step(*args, **kwargs):
            steps.append(attr.value)

        def command():
            for _ in range(4):
                env.sim_step()

        env = SimpleNamespace(
            sim_step=sim_step,
            take_action=command,
            scene_manager=SimpleNamespace(
                _fluid_objects=({"wine": SimpleNamespace(particle_system=System())},),
                _garment_objects=(),
            ),
        )
        settings = SimpleNamespace(set_bool=lambda key, value: None)
        self.assertTrue(bind_particle_usd_last_substep(env, settings, 4))
        env.sim_step()
        env.sim_step()
        self.assertTrue(attr.value)
        env.take_action()
        self.assertTrue(attr.value)
        self.assertEqual(steps[-1], True)
        env._vr_ensure_fluid_surface()
        self.assertEqual(len(steps), 6)

    def test_a_rigid_task_does_not_touch_the_particle_flags(self):
        flags = []
        settings = SimpleNamespace(set_bool=lambda key, value: flags.append((key, value)))
        env = SimpleNamespace(sim_step=lambda: None, scene_manager=SimpleNamespace())
        self.assertTrue(bind_particle_usd_last_substep(env, settings, 4))
        for _ in range(4):
            env.sim_step()
        self.assertEqual(flags, [])
