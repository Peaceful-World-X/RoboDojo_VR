"""Display-only side cameras. Recorded observations stay head plus two wrists."""

import numpy as np

# Match the task cameras (640x480). Upscaling the head to 1024x768 and uploading
# a 2048x1152 frame cost about 16 ms on the control step, which is the difference
# between a 15 Hz arm and a 20 Hz one. The window is the display size; the
# widget stretches this 1280x720 buffer. The cameras are not re-rendered larger.
HEAD_W, HEAD_H = 640, 480
WRIST_W, WRIST_H = 320, 240
SIDE_W, SIDE_H = 320, HEAD_H + WRIST_H
COMPOSITE_W, COMPOSITE_H = SIDE_W + HEAD_W + SIDE_W, SIDE_H
# Same pixels as the side slot, so the display copy is not a second rescale.
SIDE_RESOLUTION = (SIDE_W, SIDE_H)
# Side views look across the tabletop, parallel to the table, so front-to-back
# separation of the objects is visible. Bowl centers sit near z=0.79, y=-0.14.
# Eyes stay just outside the table and on a horizontal line through the bowls:
# left looks toward +X, right toward -X.
LEFT_EYE = (-0.85, -0.14, 0.86)
RIGHT_EYE = (0.85, -0.14, 0.86)
LOOK_TARGET = (0.0, -0.14, 0.86)
# Stage-unit focal length. 2.5 with the default aperture is about a 45 degree
# horizontal view, wide enough to hold the bowl workspace from either side.
SIDE_FOCAL_LENGTH = 2.5
WINDOW_W, WINDOW_H = COMPOSITE_W + 8, COMPOSITE_H + 36


def screen_size():
    """Pixel size of the operator display.

    The camera buffer stays 1280x720. This size is only the window.
    """
    try:
        import ctypes
        lib = ctypes.CDLL("libX11.so.6")
        lib.XOpenDisplay.restype = ctypes.c_void_p
        lib.XDefaultScreen.argtypes = [ctypes.c_void_p]
        lib.XDefaultScreen.restype = ctypes.c_int
        lib.XDisplayWidth.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.XDisplayWidth.restype = ctypes.c_int
        lib.XDisplayHeight.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.XDisplayHeight.restype = ctypes.c_int
        lib.XCloseDisplay.argtypes = [ctypes.c_void_p]
        display = lib.XOpenDisplay(None)
        if display:
            screen = lib.XDefaultScreen(display)
            width = int(lib.XDisplayWidth(display, screen))
            height = int(lib.XDisplayHeight(display, screen))
            lib.XCloseDisplay(display)
            if width >= COMPOSITE_W and height >= COMPOSITE_H:
                return width, height
    except Exception:
        pass
    return WINDOW_W, WINDOW_H


def camera_window_box():
    """Fullscreen window, with the picture filling the client area."""
    width, height = screen_size()
    return 0, 0, width, height, max(COMPOSITE_W, width - 8), max(COMPOSITE_H, height - 36)


def _as_uint8(image):
    """Camera buffers are sometimes linear floats in 0..1.

    Writing those straight into an 8-bit window turns midtones into black and
    highlights into white.
    """
    image = np.asarray(image)
    if image.dtype == np.uint8:
        return image
    if np.issubdtype(image.dtype, np.floating):
        finite = image[np.isfinite(image)]
        peak = float(finite.max()) if finite.size else 0.0
        if peak <= 1.0 + 1e-3:
            image = np.clip(image, 0.0, 1.0) * 255.0
        else:
            image = np.clip(image, 0.0, 255.0)
        return image.astype(np.uint8)
    return np.clip(image, 0, 255).astype(np.uint8)


def _resize(image, height, width):
    image = _as_uint8(image)
    if image.shape[0] == height and image.shape[1] == width:
        return image
    # Fancy indexing copies the whole frame through a temporary. OpenCV's
    # nearest resize stays in a tight SIMD loop, which matters on slow memory.
    try:
        import cv2
        return cv2.resize(image, (width, height), interpolation=cv2.INTER_NEAREST)
    except Exception:
        source_height, source_width = image.shape[:2]
        rows = (np.arange(height) * source_height / height).astype(np.int64)
        cols = (np.arange(width) * source_width / width).astype(np.int64)
        return image[rows][:, cols]


def look_at_wxyz(eye, target, up=(0.0, 0.0, 1.0)):
    """USD camera quaternion, wxyz. The camera looks along local -Z."""
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    forward = target - eye
    norm = np.linalg.norm(forward)
    if norm < 1e-8:
        raise ValueError("Side camera target is on top of the eye")
    forward = forward / norm
    world_up = np.asarray(up, dtype=np.float64)
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1e-6:
        world_up = np.array([0.0, 1.0, 0.0])
        right = np.cross(forward, world_up)
    right = right / np.linalg.norm(right)
    camera_z = -forward
    camera_y = np.cross(camera_z, right)
    rotation = np.stack([right, camera_y, camera_z], axis=1)
    return _quat_wxyz(rotation)


def _quat_wxyz(rotation):
    m = rotation
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        scale = np.sqrt(trace + 1.0) * 2
        w = 0.25 * scale
        x = (m[2, 1] - m[1, 2]) / scale
        y = (m[0, 2] - m[2, 0]) / scale
        z = (m[1, 0] - m[0, 1]) / scale
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        scale = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w = (m[2, 1] - m[1, 2]) / scale
        x = 0.25 * scale
        y = (m[0, 1] + m[1, 0]) / scale
        z = (m[0, 2] + m[2, 0]) / scale
    elif m[1, 1] > m[2, 2]:
        scale = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w = (m[0, 2] - m[2, 0]) / scale
        x = (m[0, 1] + m[1, 0]) / scale
        y = 0.25 * scale
        z = (m[1, 2] + m[2, 1]) / scale
    else:
        scale = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w = (m[1, 0] - m[0, 1]) / scale
        x = (m[0, 2] + m[2, 0]) / scale
        y = (m[1, 2] + m[2, 1]) / scale
        z = 0.25 * scale
    quat = np.array([w, x, y, z], dtype=np.float64)
    return quat / np.linalg.norm(quat)


_COMPOSITE = {"rgb": None}


def _composite_canvas():
    """Reuse the operator canvas. Allocating it every frame showed up in the control step."""
    canvas = _COMPOSITE["rgb"]
    if canvas is None or canvas.shape != (COMPOSITE_H, COMPOSITE_W, 3):
        canvas = np.zeros((COMPOSITE_H, COMPOSITE_W, 3), dtype=np.uint8)
        _COMPOSITE["rgb"] = canvas
    return canvas


def compose_views(head, left=None, right=None, from_left=None, from_right=None):
    """Five fixed slots on a 2K canvas: side, head, side, with wrists under the head.

    Without the side views, the original head-over-wrists stack is returned so
    callers that only have the three task cameras keep their old shape.
    """
    head = np.asarray(head)[..., :3]
    if from_left is None and from_right is None:
        if left is None or right is None:
            return np.ascontiguousarray(head)
        left = np.asarray(left)[..., :3]
        right = np.asarray(right)[..., :3]
        half_height = max(1, head.shape[0] // 2)
        half_width = max(1, head.shape[1] // 2)
        left = _resize(left, half_height, half_width)
        right = _resize(right, half_height, head.shape[1] - half_width)
        return np.ascontiguousarray(np.concatenate(
            [head, np.concatenate([left, right], axis=1)], axis=0))
    canvas = _composite_canvas()
    canvas.fill(0)
    if from_left is not None:
        canvas[:, :SIDE_W] = _resize(np.asarray(from_left)[..., :3], SIDE_H, SIDE_W)
    if from_right is None:
        canvas[:, -SIDE_W:] = 0
    else:
        canvas[:, -SIDE_W:] = _resize(np.asarray(from_right)[..., :3], SIDE_H, SIDE_W)
    canvas[:HEAD_H, SIDE_W:SIDE_W + HEAD_W] = _resize(head, HEAD_H, HEAD_W)
    if left is not None:
        canvas[HEAD_H:, SIDE_W:SIDE_W + WRIST_W] = _resize(np.asarray(left)[..., :3], WRIST_H, WRIST_W)
    if right is not None:
        canvas[HEAD_H:, SIDE_W + WRIST_W:SIDE_W + HEAD_W] = _resize(
            np.asarray(right)[..., :3], WRIST_H, WRIST_W)
    return np.ascontiguousarray(canvas)


def observation_views(observation, from_left=None, from_right=None):
    vision = (observation or {}).get("vision") or {}

    def color(name):
        value = vision.get(name) or {}
        return value.get("color") if isinstance(value, dict) else None

    return compose_views(
        color("cam_head"), color("cam_left_wrist"), color("cam_right_wrist"),
        from_left=from_left, from_right=from_right)


def _sensor_frequency(env):
    """Match a camera that already initialized. Its rate divides the render rate."""
    try:
        sample = env.camera_manager.cameras[0][0]
        value = int(sample.get_frequency())
        if value > 0:
            return value
    except Exception:
        pass
    return 25


def _top_left_tile(image):
    """Keep one side view when Isaac packs four views into the left buffer.

    The requested view is the top-left tile. A normal frame has no hard cross
    through the exact center, so it stays whole.
    """
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[0] < 8 or image.shape[1] < 8:
        return image
    height, width = image.shape[:2]
    mid_y, mid_x = height // 2, width // 2
    # A packed 2x2 view has a hard edge on the center cross. Sample that cross
    # and one neighboring line instead of differencing every pixel.
    rgb = image[:, :, :3]
    vertical = float(np.abs(rgb[:, mid_x].astype(np.int16) - rgb[:, mid_x - 1].astype(np.int16)).mean())
    horizontal = float(np.abs(rgb[mid_y].astype(np.int16) - rgb[mid_y - 1].astype(np.int16)).mean())
    typical_x = float(np.abs(rgb[:, mid_x + 1].astype(np.int16) - rgb[:, mid_x + 2].astype(np.int16)).mean())
    typical_y = float(np.abs(rgb[mid_y + 1].astype(np.int16) - rgb[mid_y + 2].astype(np.int16)).mean())
    if vertical > max(30.0, typical_x * 8) and horizontal > max(30.0, typical_y * 8):
        return image[:mid_y, :mid_x]
    return image


def _rgb(camera):
    frame = camera.get_rgba()
    if frame is None:
        return None
    image = np.asarray(frame)
    while image.ndim > 3 and image.shape[0] == 1:
        image = image[0]
    if image.ndim == 3 and image.shape[-1] >= 3:
        return np.ascontiguousarray(_top_left_tile(_as_uint8(image[..., :3])))
    return None


def _stop_time_queries(camera):
    """Drop the per-frame simulation-time lookup.

    That lookup prints "No adjacent samples" whenever the rendered frame has
    no stored physics sample. ``timeline.play()`` rearms it, so the play
    subscription has to go as well. Color is read from the annotator directly.
    """
    camera.pause()
    camera.resume = lambda: None
    subscription = getattr(camera, "_timer_reset_callback", None)
    if subscription is not None:
        unsubscribe = getattr(subscription, "unsubscribe", None)
        if unsubscribe is not None:
            try:
                unsubscribe()
            except Exception:
                pass
        camera._timer_reset_callback = None


def open_side_views(env):
    """Create the two side cameras and return a reader of ``(left_rgb, right_rgb)``."""
    from isaacsim.sensors.camera import Camera

    width, height = SIDE_RESOLUTION
    frequency = _sensor_frequency(env)
    eyes = (LEFT_EYE, RIGHT_EYE)
    quats = [look_at_wxyz(eye, LOOK_TARGET) for eye in eyes]
    cameras = []
    for name, eye, quat in zip(("left", "right"), eyes, quats):
        camera = Camera(
            prim_path=f"/World/VRDisplay/{name}",
            resolution=(width, height),
            frequency=frequency,
        )
        camera.initialize()
        camera.set_focal_length(SIDE_FOCAL_LENGTH)
        camera.set_clipping_range(near_distance=0.05, far_distance=20.0)
        # look_at_wxyz is a USD camera (forward is local -Z). The default
        # "world" axes treat +X as forward and turn these views into the walls.
        camera.set_world_pose(
            np.asarray(eye, dtype=np.float32),
            np.asarray(quat, dtype=np.float32),
            camera_axes="usd",
        )
        _stop_time_queries(camera)
        cameras.append(camera)

    def read():
        images = [_rgb(camera) for camera in cameras]
        if any(image is None for image in images):
            raise RuntimeError("Side camera has no frame yet")
        return images[0], images[1]

    read.frequency = frequency
    read.cameras = cameras
    return read
