"""Isolated lifecycle tests for tiled camera resources.

These tests replace Isaac Sim, Replicator, Torch, and Warp with small stdlib
fakes.  They exercise ownership and ordering without creating a simulator or a
GPU context.
"""

from copy import deepcopy
from contextlib import contextmanager
import gc
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
import threading
import unittest
from unittest.mock import Mock


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "bundle" / "RoboDojo"
VR = ROOT / "vr"
if str(BUNDLE) not in sys.path:
    sys.path.insert(0, str(BUNDLE))
if str(VR) not in sys.path:
    sys.path.insert(0, str(VR))


class FakeBuffer:
    def __init__(self, shape=None):
        self.shape = shape
        self.release_calls = 0

    def release(self):
        self.release_calls += 1


class FakeRenderProduct:
    def __init__(self, state, path):
        self.state = state
        self.path = path
        self.destroy_calls = 0

    def destroy(self):
        self.destroy_calls += 1
        self.state.events.append(("destroy", self.path))
        if self.state.fail_destroy:
            raise RuntimeError("destroy failed")


class FakeAnnotator:
    def __init__(self, state, name):
        self.state = state
        self.name = name
        self.attach_calls = []
        self.detach_calls = []
        self.on_detach = None

    def attach(self, path):
        self.attach_calls.append(path)
        self.state.events.append(("attach", path))

    def detach(self, paths):
        self.detach_calls.append(list(paths))
        self.state.events.append(("detach", list(paths)))
        callback = self.on_detach
        if callback is not None:
            callback()
        if self.state.fail_detach:
            raise RuntimeError("detach failed")


class FakeIsaacState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.events = []
        self.products = []
        self.annotators = []
        self.fail_detach = False
        self.fail_destroy = False

    def create_render_product(self, cameras, tile_resolution, name):
        product = FakeRenderProduct(self, f"/Render/{name}/{len(self.products)}")
        self.products.append(product)
        return product

    def get_annotator(self, name, device, do_array_copy):
        annotator = FakeAnnotator(self, name)
        self.annotators.append(annotator)
        return annotator


STATE = FakeIsaacState()


_ORIGINAL_MODULES = {
    name: module for name, module in sys.modules.items()
    if name == "isaacsim" or name.startswith(("isaacsim.", "omni", "warp", "torch", "numpy", "omegaconf", "env"))
}
_FAKE_MODULES = {
    name: module for name, module in sys.modules.items()
    if name == "isaacsim" or name.startswith(("isaacsim.", "omni", "warp", "torch", "numpy", "omegaconf", "env"))
}


class FakeWarpArray:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class FakeXFormPrim:
    def __init__(self, prim_paths_expr=None, name="camera_prim_view", **kwargs):
        if isinstance(prim_paths_expr, str):
            paths = [prim_paths_expr]
        else:
            paths = list(prim_paths_expr or [])
        self.name = name
        self.prim_paths = paths
        self.prims = list(paths)

    def __del__(self):
        pass


class FakeCamera:
    def __init__(self, prim_path, resolution=(4, 2)):
        self.prim_path = prim_path
        self._resolution = resolution


class AttrConfig(dict):
    def __getattr__(self, name):
        try:
            value = self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc
        if isinstance(value, dict) and not isinstance(value, AttrConfig):
            value = AttrConfig({key: AttrConfig(item) if isinstance(item, dict) else item for key, item in value.items()})
            self[name] = value
        return value


class FakeOmegaConf:
    @staticmethod
    def to_container(value, resolve=True):
        if isinstance(value, AttrConfig):
            return deepcopy(dict(value))
        return deepcopy(value)

    @staticmethod
    def create(value):
        return AttrConfig(value)


def install_fake_dependencies():
    isaacsim = ModuleType("isaacsim")
    isaacsim.__path__ = []
    isaac_core = ModuleType("isaacsim.core")
    isaac_core.__path__ = []
    isaac_prims = ModuleType("isaacsim.core.prims")
    isaac_prims.XFormPrim = FakeXFormPrim
    isaac_prims.SingleGeometryPrim = FakeXFormPrim
    isaacsim.core = isaac_core
    isaac_core.prims = isaac_prims

    isaac_sensors = ModuleType("isaacsim.sensors")
    isaac_sensors.__path__ = []
    isaac_camera = ModuleType("isaacsim.sensors.camera")
    isaac_camera.Camera = FakeCamera
    isaac_sensors.camera = isaac_camera
    isaacsim.sensors = isaac_sensors

    omni = ModuleType("omni")
    omni.__path__ = []
    omni_replicator = ModuleType("omni.replicator")
    omni_replicator.__path__ = []
    omni_replicator_core = ModuleType("omni.replicator.core")
    omni_replicator_core.create = SimpleNamespace(render_product_tiled=STATE.create_render_product)
    omni_replicator_core.AnnotatorRegistry = SimpleNamespace(get_annotator=STATE.get_annotator)
    omni_replicator.core = omni_replicator_core
    omni.replicator = omni_replicator
    annotators_module = ModuleType("omni.replicator.core.scripts.annotators")
    annotators_module.Annotator = FakeAnnotator
    scripts_module = ModuleType("omni.replicator.core.scripts")
    scripts_module.__path__ = []
    scripts_module.annotators = annotators_module
    omni_replicator_core.scripts = scripts_module

    warp = ModuleType("warp")
    warp.array = FakeWarpArray
    warp.uint8 = "uint8"
    warp.uint32 = "uint32"
    warp.float32 = "float32"
    warp.kernel = lambda function: function
    warp.overload = lambda *args, **kwargs: None
    warp.zeros = lambda shape, dtype=None, device=None: FakeBuffer(shape)
    warp.clone = lambda value: value
    warp.copy = lambda destination, source: None
    warp.launch = lambda **kwargs: None

    torch = ModuleType("torch")
    torch.Tensor = object
    torch.device = object

    numpy = ModuleType("numpy")
    numpy.ndarray = object

    omegaconf = ModuleType("omegaconf")
    omegaconf.DictConfig = AttrConfig
    omegaconf.OmegaConf = FakeOmegaConf

    env = ModuleType("env")
    env.__path__ = [str(BUNDLE / "env")]
    env_camera_manager = ModuleType("env.camera_manager")
    env_camera_manager.__path__ = [str(BUNDLE / "env" / "camera_manager")]
    env_camera_manager_module = ModuleType("env.camera_manager.camera_manager")
    env_camera_manager_module.CameraManager = object
    env_camera_manager.camera_manager = env_camera_manager_module
    env_environment = ModuleType("env.environment")
    env_environment.__path__ = [str(BUNDLE / "env" / "environment")]
    env_environment_isaac = ModuleType("env.environment.isaac")
    env_environment_isaac.__path__ = [str(BUNDLE / "env" / "environment" / "isaac")]
    env_rl = ModuleType("env.environment.isaac.isaac_rl_env")
    env_rl.IsaacRLEnv = object
    env_environment_isaac.isaac_rl_env = env_rl
    env.environment = env_environment
    env_environment.isaac = env_environment_isaac
    env.camera_manager = env_camera_manager

    sys.modules.update(
        {
            "isaacsim": isaacsim,
            "isaacsim.core": isaac_core,
            "isaacsim.core.prims": isaac_prims,
            "isaacsim.sensors": isaac_sensors,
            "isaacsim.sensors.camera": isaac_camera,
            "omni": omni,
            "omni.replicator": omni_replicator,
            "omni.replicator.core": omni_replicator_core,
            "omni.replicator.core.scripts": scripts_module,
            "omni.replicator.core.scripts.annotators": annotators_module,
            "warp": warp,
            "torch": torch,
            "numpy": numpy,
            "omegaconf": omegaconf,
            "env": env,
            "env.camera_manager": env_camera_manager,
            "env.camera_manager.camera_manager": env_camera_manager_module,
            "env.environment": env_environment,
            "env.environment.isaac": env_environment_isaac,
            "env.environment.isaac.isaac_rl_env": env_rl,
        }
    )


install_fake_dependencies()

from env.camera_manager.capture.camera_view import CameraView
from env.camera_manager.capture.tiled_capture_manager import TiledCaptureManager
from robodojo_vr.cameras import install as install_vr_cameras

# Keep the imported targets bound to the controlled fakes above.  Restore the
# process-wide modules so unrelated tests see the real NumPy/Torch packages.
_FAKE_MODULES = {
    name: module for name, module in sys.modules.items()
    if name == "isaacsim" or name.startswith(("isaacsim.", "omni", "warp", "torch", "numpy", "omegaconf", "env"))
}

def _module_snapshot():
    return {
        name: module for name, module in sys.modules.items()
        if name == "isaacsim" or name.startswith(("isaacsim.", "omni", "warp", "torch", "numpy", "omegaconf", "env"))
    }


def _install_modules(snapshot):
    for name in list(sys.modules):
        if name == "isaacsim" or name.startswith(("isaacsim.", "omni", "warp", "torch", "numpy", "omegaconf", "env")):
            sys.modules.pop(name, None)
    sys.modules.update(snapshot)


@contextmanager
def fake_dependencies():
    original = _module_snapshot()
    _install_modules(_FAKE_MODULES)
    try:
        yield
    finally:
        _install_modules(original)

_install_modules(_ORIGINAL_MODULES)


class CameraViewLifecycleTests(unittest.TestCase):
    def setUp(self):
        STATE.reset()

    def test_close_detaches_before_destroy_and_is_idempotent(self):
        view = CameraView(["/World/Camera"], camera_resolution=(4, 2), output_annotators=["rgb"])
        product = STATE.products[-1]
        annotator = STATE.annotators[-1]

        view.close()
        view.close()

        self.assertEqual(annotator.detach_calls, [[product.path]])
        self.assertEqual(product.destroy_calls, 1)
        self.assertLess(STATE.events.index(("detach", [product.path])), STATE.events.index(("destroy", product.path)))
        self.assertIsNone(view._render_product)
        self.assertEqual(view._annotators, {})

    def test_reentrant_close_does_not_repeat_external_calls(self):
        view = CameraView(["/World/Camera"], output_annotators=["rgb"])
        annotator = STATE.annotators[-1]
        product = STATE.products[-1]
        annotator.on_detach = view.close

        view.close()

        self.assertEqual(len(annotator.detach_calls), 1)
        self.assertEqual(product.destroy_calls, 1)

    def test_partial_view_cleanup_and_failures_clear_ownership(self):
        product = FakeRenderProduct(STATE, "/Render/partial")
        annotator = FakeAnnotator(STATE, "rgb")
        view = CameraView.__new__(CameraView)
        view._render_product = product
        view._render_product_path = product.path
        view._annotators = {"rgba": annotator}
        view._cleanup_in_progress = False

        view.close()
        view.close()
        self.assertEqual(product.destroy_calls, 1)
        self.assertEqual(annotator.detach_calls, [[product.path]])

        for failure in ("detach", "destroy"):
            STATE.reset()
            STATE.fail_detach = failure == "detach"
            STATE.fail_destroy = failure == "destroy"
            failed_view = CameraView(["/World/Camera"], output_annotators=["rgb"])
            with self.assertRaisesRegex(RuntimeError, failure):
                failed_view.close()
            failed_view.close()
            self.assertEqual(STATE.products[0].destroy_calls, 1)
            self.assertEqual(len(STATE.annotators[0].detach_calls), 1)
            del failed_view
            gc.collect()

    def test_close_rejects_worker_thread(self):
        view = CameraView(["/World/Camera"], output_annotators=["rgb"])
        errors = []

        def close_from_worker():
            try:
                view.close()
            except Exception as exc:
                errors.append(exc)

        worker = threading.Thread(target=close_from_worker)
        worker.start()
        worker.join()

        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], RuntimeError)
        self.assertEqual(STATE.products[-1].destroy_calls, 0)
        view.close()


class ManagerLifecycleTests(unittest.TestCase):
    def setUp(self):
        STATE.reset()
        self.shared_cameras = [[FakeCamera("/World/Camera")]]
        self.shared_names = [["cam"]]
        self.camera_manager = SimpleNamespace(cameras=self.shared_cameras, camera_names=self.shared_names)
        self.manager = TiledCaptureManager(
            num_envs=1,
            config=AttrConfig({"annotator": {"common": {"enabled": False}}}),
            camera_manager=self.camera_manager,
            device="cpu",
        )

    def test_initialize_and_destroy_preserve_camera_manager_lists(self):
        view = SimpleNamespace(close=unittest.mock.Mock())
        buffer = FakeBuffer()
        self.manager.tiled_cameras.append(view)
        self.manager.tiled_render_products.append(object())
        self.manager._output_buffers[0] = {"rgb": buffer}

        self.manager.initialize(SimpleNamespace(name="first"))
        self.manager.initialize(SimpleNamespace(name="second"))
        self.manager.destroy()
        self.manager.destroy()

        view.close.assert_called_once_with()
        self.assertEqual(buffer.release_calls, 1)
        self.assertIs(self.manager.cameras, self.shared_cameras)
        self.assertIs(self.manager.camera_names, self.shared_names)
        self.assertEqual(self.shared_cameras, [[self.shared_cameras[0][0]]])
        self.assertEqual(self.shared_names, [["cam"]])
        self.assertEqual(self.manager.tiled_cameras, [])
        self.assertEqual(self.manager.tiled_render_products, [])
        self.assertEqual(self.manager._output_buffers, {})

    def test_manager_failure_still_releases_buffers_and_is_idempotent(self):
        calls = []

        class FailingView:
            def close(self):
                calls.append("close")
                raise RuntimeError("view close failed")

        buffer = FakeBuffer()
        self.manager.tiled_cameras.append(FailingView())
        self.manager._output_buffers[0] = {"rgb": buffer}

        with self.assertRaisesRegex(RuntimeError, "view close failed"):
            self.manager.destroy()
        self.manager.destroy()

        self.assertEqual(calls, ["close"])
        self.assertEqual(buffer.release_calls, 1)
        self.assertEqual(self.manager._output_buffers, {})

    def test_reset_rebuilds_one_live_view_without_resource_accumulation(self):
        self.manager.initialize(SimpleNamespace(name="sim"))
        self.manager.init_cameras()
        first_product = STATE.products[-1]
        self.manager.reset()
        second_product = STATE.products[-1]
        self.manager.reset()
        third_product = STATE.products[-1]

        self.assertEqual(first_product.destroy_calls, 1)
        self.assertEqual(second_product.destroy_calls, 1)
        self.assertEqual(third_product.destroy_calls, 0)
        self.assertEqual(len(self.manager.tiled_cameras), 1)
        self.assertEqual(len(self.manager.tiled_render_products), 1)
        self.assertEqual(len(STATE.products), 3)

        self.manager.destroy()
        self.assertEqual(third_product.destroy_calls, 1)
        self.assertEqual(self.shared_cameras, [[self.shared_cameras[0][0]]])


class VRCameraLifecycleTests(unittest.TestCase):
    def setUp(self):
        STATE.reset()
        cameras = [
            FakeCamera("/World/Head"),
            FakeCamera("/World/Left"),
            FakeCamera("/World/Right"),
        ]
        self.shared_cameras = [cameras]
        self.shared_names = [["cam_head", "cam_left", "cam_right"]]
        camera_manager = SimpleNamespace(cameras=self.shared_cameras, camera_names=self.shared_names)
        capture_manager = TiledCaptureManager(1, AttrConfig({}), camera_manager, "cpu")
        self.env = SimpleNamespace(
            num_envs=1,
            camera_manager=camera_manager,
            capture_manager=capture_manager,
        )
        self.capture_manager = capture_manager

    def test_repeated_vr_initialize_releases_previous_view_and_buffer(self):
        with fake_dependencies():
            install_vr_cameras(self.env, combined=True, resolution=(4, 2))

            self.capture_manager.init_cameras()
            first_product = STATE.products[-1]
            first_buffer = self.capture_manager._output_buffers[0]["rgb"]
            self.capture_manager.init_cameras()
            second_product = STATE.products[-1]
            second_buffer = self.capture_manager._output_buffers[0]["rgb"]

            self.assertEqual(first_product.destroy_calls, 1)
            self.assertEqual(first_buffer.release_calls, 1)
            self.assertEqual(second_product.destroy_calls, 0)
            self.assertEqual(second_buffer.release_calls, 0)
            self.assertEqual(len(self.capture_manager.tiled_cameras), 1)
            self.assertEqual(len(self.capture_manager.tiled_render_products), 1)
            self.assertEqual(self.shared_names, [["cam_head", "cam_left", "cam_right"]])
            self.assertEqual(len(self.shared_cameras[0]), 3)

            self.capture_manager.destroy()
            self.assertEqual(second_product.destroy_calls, 1)
            self.assertEqual(second_buffer.release_calls, 1)


if __name__ == "__main__":
    unittest.main()
