"""Keep the operator viewport on a live camera after a task rebuild."""


def choose_camera(paths):
    """Prefer the head camera. A task rebuild can recreate it at the same path."""
    names = [str(path) for path in paths if path]
    for path in names:
        if "cam_head" in path or path.endswith("robot0/camera"):
            return path
    if not names:
        return None
    return sorted(names)[0]


def picture_difference(before, after, threshold=12):
    """How much of the frame changed. A frozen window stays near zero."""
    import numpy as np
    first = np.asarray(before)
    second = np.asarray(after)
    if first.shape != second.shape or first.size == 0:
        return {"same_shape": False, "mean": None, "changed_fraction": None}
    delta = np.abs(first.astype(np.int16) - second.astype(np.int16))
    if delta.ndim == 3:
        delta = delta.max(axis=2)
    changed = delta > threshold
    return {"same_shape": True, "mean": float(delta.mean()),
            "changed_fraction": float(changed.mean())}


_VIEW_WRITE = {"busy": False}


def write_view_png(image, path):
    """Overwrite one PNG of the operator picture. Callers sample it at 1 Hz.

    Encoding a 2K frame on the control thread stalls the arm for a large
    fraction of a second. The copy is taken here; the encode runs beside it.
    """
    if image is None:
        return False
    import numpy as np
    import threading
    from PIL import Image
    from pathlib import Path
    rgb = np.asarray(image)
    if rgb.ndim != 3 or rgb.shape[-1] < 3 or rgb.shape[0] < 2:
        return False
    if _VIEW_WRITE["busy"]:
        return False
    snapshot = np.ascontiguousarray(rgb[:, :, :3]).copy()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    _VIEW_WRITE["busy"] = True

    def encode():
        try:
            temporary = target.with_name(target.name + ".writing.png")
            Image.fromarray(snapshot).save(temporary, format="PNG")
            temporary.replace(target)
        except Exception:
            pass
        finally:
            _VIEW_WRITE["busy"] = False

    threading.Thread(target=encode, daemon=True).start()
    return True


def picture_checksum(image):
    """Coarse sum of the displayed frame. A frozen picture keeps the same sum."""
    if image is None:
        return None
    try:
        import numpy as np
        sample = np.asarray(image)[::8, ::8]
    except Exception:
        return None
    if getattr(sample, "size", 0) == 0:
        return None
    return int(sample.sum())


def refresh_operator_view(resolution=None):
    """Point the active viewport at the current head camera.

    A task switch deletes the camera prim and creates a new one. The viewport
    keeps the old object, and the next present then fails inside GetCamera, so
    the window stays on the last frame while physics keeps moving.
    """
    import omni.usd
    import omni.kit.viewport.utility as viewport_util

    stage = omni.usd.get_context().get_stage()
    paths = [str(prim.GetPath()) for prim in stage.Traverse() if prim.GetTypeName() == "Camera"]
    selected = choose_camera(paths)
    if not selected:
        return {"ok": False, "valid": False, "reason": "no_camera"}
    active = viewport_util.get_active_viewport()
    if active is None:
        return {"ok": False, "valid": False, "camera": selected, "reason": "no_viewport"}
    active.set_active_camera(selected)
    if resolution:
        active.texture_resolution = tuple(int(value) for value in resolution)
    prim = stage.GetPrimAtPath(selected)
    valid = bool(prim and prim.IsValid() and prim.GetTypeName() == "Camera")
    return {"ok": valid, "valid": valid, "camera": selected}
