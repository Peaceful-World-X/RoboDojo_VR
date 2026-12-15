"""
Tiled capture manager: initializes tiled render products and annotators for eval.
"""

from copy import deepcopy
from typing import List

from isaacsim.sensors.camera import Camera
from omegaconf import DictConfig, OmegaConf
from omni.replicator.core.scripts.annotators import Annotator
import torch

from env.camera_manager.camera_manager import CameraManager
from env.camera_manager.capture.camera_view import CameraView, _require_main_thread
from env.environment.isaac.isaac_rl_env import IsaacRLEnv


class TiledCaptureManager:
    """
    Manages tiled camera capture: initializes cameras, render products, and annotators, and handles video recording.
    """

    def __init__(
        self,
        num_envs: int,
        config: DictConfig,
        camera_manager: CameraManager,
        device: torch.device,
    ):
        self.sim: IsaacRLEnv = None
        self.config = config
        self.camera_manager = camera_manager
        self.num_envs = num_envs
        self.device = device
        self.tiled_render_products: List[str] = []  # non-owning render-product references
        self.annotator: List[
            List[List[Annotator]]
        ] = []  # Defines the types and devices of annotator. See yaml for camera for more detail
        self.annotator_type: List[List[List[str]]] = []
        self.annotator_device: List[List[List[str]]] = []
        self.cameras: List[List[Camera]] = camera_manager.cameras
        self.camera_names: List[List[str]] = camera_manager.camera_names
        self.tiled_cameras: List[CameraView] = []
        self.camera_prim_paths: List[List[str]] = []
        # Pre-allocated output buffers for each camera and annotator to reduce memory allocation
        # Format: {cam_id: {annotator_name: wp.array}}
        self._output_buffers: dict = {}
        self._cleanup_in_progress = False

    def _release_buffer(self, buffer):
        """Release an optional explicit buffer handle, then drop our reference."""
        release = getattr(buffer, "release", None)
        if callable(release):
            release()

    def _cleanup_capture_resources(self):
        """Close views, then release output buffers, while preserving camera ownership."""
        _require_main_thread()
        if self._cleanup_in_progress:
            return
        self._cleanup_in_progress = True
        views = list(self.tiled_cameras)
        buffers = []
        seen_buffers = set()
        for per_camera in self._output_buffers.values():
            for buffer in per_camera.values():
                if buffer is not None and id(buffer) not in seen_buffers:
                    seen_buffers.add(id(buffer))
                    buffers.append(buffer)

        # Clear manager-owned containers before callbacks so re-entrant cleanup
        # cannot close or release the same resources a second time.
        self.tiled_cameras.clear()
        self.tiled_render_products.clear()
        self.annotator.clear()
        self.annotator_type.clear()
        self.annotator_device.clear()
        self.camera_prim_paths.clear()
        self._output_buffers.clear()

        errors = []
        try:
            seen_views = set()
            for view in views:
                if view is None or id(view) in seen_views:
                    continue
                seen_views.add(id(view))
                try:
                    view.close()
                except Exception as exc:
                    errors.append(exc)

            for buffer in buffers:
                try:
                    self._release_buffer(buffer)
                except Exception as exc:
                    errors.append(exc)
        finally:
            self._cleanup_in_progress = False

        if errors:
            raise errors[0]

    def initialize(self, sim: IsaacRLEnv):
        """
        Initialize the capture manager.
        This method should be called before the simulation context is created.
        """
        _require_main_thread()
        self._cleanup_capture_resources()
        self.cameras = self.camera_manager.cameras
        self.camera_names = self.camera_manager.camera_names
        self.num_cams = len(self.cameras[0]) if self.cameras else 0
        self.sim = sim

    def init_cameras(self):
        """
        Initialize cameras based on the configuration.
        1. Initialize the cameras
        2. Get all render_product control
        3. Attach Annotator
        """
        _require_main_thread()
        self._cleanup_capture_resources()
        try:
            self.camera_prim_paths.clear()
            for env_id in range(self.num_envs):
                self.camera_prim_paths.append([])
                for camera in self.cameras[env_id]:
                    self.camera_prim_paths[env_id].append(camera.prim_path)

            for cam_id in range(self.num_cams):
                self.annotator.append([])
                self.annotator_type.append([])
                self.annotator_device.append([])

            config = OmegaConf.to_container(self.config, resolve=True)
            if "colorize_depth" in config:
                self.colorize_depth = config["colorize_depth"]
                config.pop("colorize_depth")
            if "default_frequency" in config:
                config.pop("default_frequency")

            self.config = OmegaConf.create(config)
            annotator_config = OmegaConf.to_container(self.config.annotator, resolve=True)
            if annotator_config is None:
                print("[TiledCaptureManager] No annotator enabled in config. Please check your config file.")
                return
            for cam_id, camera_name in enumerate(self.camera_names[0]):
                if camera_name in annotator_config:
                    capture_config = annotator_config[camera_name]
                else:
                    capture_config = annotator_config.get("common", None)  # check if there is common annotator config

                if capture_config.get("enabled", False):
                    annotators = deepcopy(capture_config)
                    annotators.pop("enabled")
                    for annotator_name, annotator_setting in annotators.items():
                        type_annotator = annotator_setting["type"]
                        self.annotator_type[cam_id].append(type_annotator)
                prim_paths_by_cam_id = [row[cam_id] for row in self.camera_prim_paths]

                camera_resolution = self.cameras[0][cam_id]._resolution
                height, width = camera_resolution[1], camera_resolution[0]
                tiled_camera = CameraView(
                    prim_paths_by_cam_id,
                    camera_resolution=[width, height],
                    output_annotators=self.annotator_type[cam_id],
                )
                self.tiled_cameras.append(tiled_camera)
                self.tiled_render_products.append(tiled_camera._render_product)

                # Pre-allocate output buffers for this camera's annotators
                self._output_buffers[cam_id] = {}

                for annotator_name in self.annotator_type[cam_id]:
                    from env.camera_manager.capture.camera_view import ANNOTATOR_SPEC

                    spec = ANNOTATOR_SPEC.get(annotator_name)
                    if spec is None:
                        continue

                    channels = spec["channels"]
                    shape = (self.num_envs, height, width, channels)

                    # Pre-allocate warp array on CUDA to reuse memory
                    import warp as wp

                    self._output_buffers[cam_id][annotator_name] = wp.zeros(
                        shape, dtype=spec["dtype"], device="cuda:0"
                    )
        except BaseException:
            try:
                self._cleanup_capture_resources()
            except Exception:
                pass
            raise

    def step(self, env_ids: List[int] = None, cam_ids: List[int] = None) -> List[List[List[any]]]:
        """
        Step the annotator. When env_id and cam_id is given, use the given. Otherwise apply to all cameras.
        Args:
            env_ids: List[int] - list of environment IDs to process
            cam_ids: List[int] - list of camera IDs to process
        Returns:
            List[List[List[Any]]] : returns the required data from annotators for required env_ids and cam_ids
            Format: data[cam_id][annotator_name] = [env_0_data, env_1_data, ...]
            where each env_i_data is {data: numpy_array, info: dict}
        """

        if env_ids is None:
            env_ids = list(range(self.num_envs))
        if cam_ids is None:
            cam_ids = list(range(len(self.cameras[0])))

        data = []
        for cam_id in cam_ids:
            cam_data = {}
            annotator_names = self.annotator_type[cam_id]
            for annotator_name in annotator_names:
                pre_allocated_out = None
                if cam_id in self._output_buffers and annotator_name in self._output_buffers[cam_id]:
                    pre_allocated_out = self._output_buffers[cam_id][annotator_name]

                out, info = self.tiled_cameras[cam_id].get_data(annotator_name, out=pre_allocated_out)

                # Convert out to numpy if it's a warp array (only convert once, reuse buffer)
                if hasattr(out, "numpy"):
                    out_np = out.numpy()
                elif hasattr(out, "cpu"):
                    out_np = out.cpu().numpy()
                else:
                    out_np = out

                env_list = []
                for env_id in env_ids:
                    env_list.append({"data": out_np[env_id], "info": info})

                cam_data[annotator_name] = env_list
            data.append(cam_data)
        return data

    def reset(
        self,
    ):
        """
        Soft Reset do not need to reset the replicator writer and camera.
        Only Hard Reset need which means if we reset simulation backend we need to initialize camera again
        Since Render product change, we also need to attch a new writer maybe
        """
        self.init_cameras()

    def destroy(self):
        """Close views and release capture resources on the main thread."""
        _require_main_thread()
        self._cleanup_capture_resources()
        self.sim = None
        # These are aliases to CameraManager-owned lists.  Keep them intact;
        # CameraManager.destroy() owns their lifecycle.
        self.cameras = self.camera_manager.cameras
        self.camera_names = self.camera_manager.camera_names
