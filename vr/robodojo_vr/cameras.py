"""One tiled RGB render product for three cameras, with deterministic ordering."""


def install(env, combined=True, resolution=None):
    if env.num_envs != 1:
        raise ValueError("VR camera batching requires one environment")
    manager = env.capture_manager
    original_init = manager.init_cameras

    def clear_products():
        manager._cleanup_capture_resources()
        manager._vr_head_rgba = None
        manager._vr_camera_indices = []
        manager._vr_head_index = None

    def initialize():
        clear_products()
        manager.cameras = env.camera_manager.cameras
        manager.camera_names = env.camera_manager.camera_names
        if not combined:
            original_init()
            return
        import warp as wp
        from env.camera_manager.capture.camera_view import CameraView
        cameras = manager.cameras[0]
        camera_resolution = tuple(cameras[0]._resolution)
        if any(tuple(camera._resolution) != camera_resolution for camera in cameras):
            raise ValueError("Batched RGB cameras must have the same resolution")
        capture_resolution = tuple(resolution) if resolution is not None else camera_resolution
        if len(capture_resolution) != 2 or any(type(v) is not int or not 0 < v <= 8192 for v in capture_resolution):
            raise ValueError("Invalid preview resolution")
        paths = [camera.prim_path for camera in cameras]
        view = None
        try:
            view = CameraView(
                paths,
                name="vr_three_camera_view",
                camera_resolution=capture_resolution,
                output_annotators=["rgb"],
            )
            # Register ownership before validation/allocation so every failure
            # after construction follows the manager cleanup path.
            manager.tiled_cameras.append(view)
            manager.tiled_render_products.append(view._render_product)
            actual_order = list(view.prim_paths)
            if len(actual_order) != len(paths) or set(actual_order) != set(paths):
                raise ValueError("CameraView changed camera identity")
            manager._vr_camera_indices = [actual_order.index(path) for path in paths]
            manager._vr_head_index = manager._vr_camera_indices[manager.camera_names[0].index("cam_head")]
            manager.camera_prim_paths.append(paths)
            manager.annotator_type.extend([["rgb"] for _ in paths])
            manager._output_buffers[0] = {
                "rgb": wp.zeros(
                    (len(paths), capture_resolution[1], capture_resolution[0], 4),
                    dtype=wp.uint8,
                    device="cuda:0",
                )
            }
        except BaseException:
            try:
                manager._cleanup_capture_resources()
            except Exception:
                pass
            manager._vr_head_rgba = None
            manager._vr_camera_indices = []
            manager._vr_head_index = None
            raise

    def read(env_ids=None, cam_ids=None):
        env_ids = [0] if env_ids is None else list(env_ids)
        if env_ids != [0]:
            raise ValueError("VR cameras are single-environment")
        cam_ids = list(range(len(manager.cameras[0]))) if cam_ids is None else list(cam_ids)
        out, info = manager.tiled_cameras[0].get_data("rgb", out=manager._output_buffers[0]["rgb"])
        images = out.numpy()
        manager._vr_head_rgba = images[manager._vr_head_index]
        # Each camera gets its own view into one owned CPU readback. Recorder
        # and video writers copy/encode it before the next readback.
        return [{"rgb": [{"data": images[manager._vr_camera_indices[i]], "info": info}]} for i in cam_ids]

    manager.init_cameras = initialize
    if combined:
        manager.step = read
