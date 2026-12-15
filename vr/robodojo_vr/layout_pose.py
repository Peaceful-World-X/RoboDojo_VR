"""Move an already-spawned layout onto another saved pose list.

Rebuilding rigid prims deletes them while a physics tensor view still holds
them. The robot then cannot read joint state, and the next layout command
fails. Layouts that use the same labeled objects only need a new default pose.
"""

SCENE_OBJECT_TYPES = ("Rigid", "Dynamic", "Geometry", "Articulation", "Garment", "Fluid")


def labeled_poses(layout):
    """Map label -> (position, orientation). ``None`` when a label is missing or repeated."""
    poses = {}
    if not isinstance(layout, dict):
        return None
    for type_name in SCENE_OBJECT_TYPES:
        block = layout.get(type_name) or {}
        if not isinstance(block, dict):
            continue
        for instances in block.values():
            for inst in instances:
                label = inst.get("label")
                pos = inst.get("default_pos")
                if not label or pos is None or label in poses:
                    return None
                ori = inst.get("default_ori", (1.0, 0.0, 0.0, 0.0))
                poses[label] = (
                    tuple(float(value) for value in pos),
                    tuple(float(value) for value in ori),
                )
    return poses


def live_labeled_objects(env):
    """Objects currently in the scene, keyed by layout label.

    Returns ``None`` when any body has no label or two bodies share one, so
    the caller keeps the full reset instead of moving the wrong object.
    """
    scene = env.scene_manager
    buckets = (
        scene._rigid_and_dynamic_objects[0],
        scene._articulation_objects[0],
        scene._garment_objects[0],
        scene._geometry_objects[0],
        scene._fluid_objects[0],
    )
    found = {}
    for bucket in buckets:
        for obj in bucket.values():
            cfg = getattr(obj, "instance_config", None)
            label = cfg.get("label") if cfg is not None and hasattr(cfg, "get") else None
            if not label or label in found:
                return None
            found[label] = obj
    return found


def _scale_key(scale):
    if scale is None:
        return None
    if isinstance(scale, (int, float)):
        return (round(float(scale), 4),)
    return tuple(round(float(value), 4) for value in scale)


def _layout_assets(layout):
    """Label to (category, index, scale). None when the layout must be spawned again."""
    if not isinstance(layout, dict):
        return None
    assets = {}
    for type_name in SCENE_OBJECT_TYPES:
        block = layout.get(type_name) or {}
        if not isinstance(block, dict):
            continue
        respawn = type_name in ("Garment", "Fluid")
        for category, instances in block.items():
            if not isinstance(instances, list) or not instances:
                continue
            if respawn:
                return None
            for inst in instances:
                label = inst.get("label")
                if not label or label in assets:
                    return None
                assets[label] = (category, inst.get("category_idx"), _scale_key(inst.get("scale")))
    return assets


def _live_asset(obj):
    cfg = getattr(obj, "instance_config", None)
    index = cfg.get("category_idx") if cfg is not None and hasattr(cfg, "get") else getattr(obj, "model_id", None)
    name = getattr(obj, "model_name", None)
    if name is None and cfg is not None and hasattr(cfg, "get"):
        name = cfg.get("category")
    scale = getattr(obj, "scale", None)
    if scale is None and cfg is not None and hasattr(cfg, "get"):
        scale = cfg.get("scale")
    return name, index, _scale_key(scale)


def _same_asset(live, wanted):
    live_name, live_index, live_scale = live
    want_name, want_index, want_scale = wanted
    if live_name is not None and want_name is not None and live_name != want_name:
        return False
    if live_index is not None and want_index is not None and live_index != want_index:
        return False
    if live_scale is not None and want_scale is not None and live_scale != want_scale:
        return False
    return True


def _fixture_name(obj):
    if obj is None:
        return None
    return getattr(obj, "category_name", None)


def _fixture_matches(live_name, wanted):
    if not wanted or live_name is None:
        return True
    live_name = str(live_name)
    wanted = str(wanted)
    return live_name == wanted or live_name.startswith(wanted + "_")


def fixtures_match(env, layout):
    """Room and table materials have to be reloaded when the official layout changes them."""
    scene = getattr(env, "scene_manager", None)
    if scene is None or not isinstance(layout, dict):
        return True
    rooms = getattr(scene, "_rooms", None) or []
    tables = getattr(scene, "_tables", None) or []
    room = rooms[0] if rooms else None
    table = tables[0] if tables else None
    want_room = layout.get("Room") if isinstance(layout.get("Room"), dict) else {}
    want_table = layout.get("Table") if isinstance(layout.get("Table"), dict) else {}
    if not _fixture_matches(_fixture_name(room), want_room.get("default")):
        return False
    if not _fixture_matches(_fixture_name(table), want_table.get("default")):
        return False
    return True


def assign_saved_poses(objects_by_label, layout, env=None):
    """Write the layout pose onto the matching live objects. False if the sets differ.

    Cloth, liquid, a different model, or a different room or table has to be
    spawned again. Moving the old object would keep the previous mesh.
    """
    assets = _layout_assets(layout)
    if assets is None or set(assets) != set(objects_by_label):
        return False
    if any(not _same_asset(_live_asset(objects_by_label[label]), spec) for label, spec in assets.items()):
        return False
    if env is not None and not fixtures_match(env, layout):
        return False
    wanted = labeled_poses(layout)
    if not wanted or set(wanted) != set(objects_by_label):
        return False
    for label, (pos, ori) in wanted.items():
        obj = objects_by_label[label]
        obj.default_pos = pos
        obj.default_ori = ori
        cfg = getattr(obj, "instance_config", None)
        if cfg is not None and hasattr(cfg, "__setitem__"):
            try:
                cfg["default_pos"] = list(pos)
                cfg["default_ori"] = list(ori)
            except Exception:
                pass
    return True
