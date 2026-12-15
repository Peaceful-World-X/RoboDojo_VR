"""Keep collision meshes on their visible surface without a decomposition cook."""

SDF_RESOLUTION = 128
# A solid tool only needs the surface, not a thin wall. 64 over a 16 cm
# hammer is a 2.5 mm voxel, still far closer than the 12.6 mm hull gap, and
# it keeps the per-switch cook short.
SOLID_SDF_RESOLUTION = 64
BOX_FLOOR_THICKNESS_M = 0.008
BOX_FLOOR_INSET_M = 0.004
CONTACT_OFFSET_M = 0.001
REST_OFFSET_M = 0.0
# A gold LEGO car ships a convex hull built from 1.4 million triangles.
# PhysX then walks that mesh while the gripper is near it, and the step
# grows the longer the jaws stay in contact. A hammer stays an SDF: a hull
# of the head leaves a 12.6 mm gap at the handle.
DENSE_COLLISION_FACES = 8000
COARSE_HULL_POINTS = 96
# Open containers keep an SDF. A cardboard box also gets a solid floor slab,
# because a paper shell has no volume at resolution 128 and a flat hammer
# falls through when another object lands on it.
CONTAINER_SEGMENTS = (
    "box",
    "bowl",
    "mug",
    "goblet",
    "cup",
    "cup_holder",
    "bottle",
    "wuliangye",
    "drawer",
    "toaster",
    "shelf",
    "basket",
    "dustbin",
    "vase",
    "toolbox",
)


def geometry_collision_enabled(value):
    """Match the official geometry loader: a missing flag does not add a collider.

    https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/scene_manager/objects/geometry.py
    The asset's own collision meshes stay. Turning the wrapper on invents a
    second shape, which is the air wall around brooms, headphones, and racks.
    """
    return False if value is None else bool(value)


def path_mentions(path, name):
    """True when a path segment is this category or one of its instances."""
    for segment in str(path).lower().replace("\\", "/").split("/"):
        if segment == name or segment.startswith(name + "_"):
            return True
    return False


def wants_cavity(path):
    """Bowls, boxes and drawers stay open. A hammer or a shoe does not."""
    return any(path_mentions(path, name) for name in CONTAINER_SEGMENTS)


def cavity_collision_mode(current, has_decomposition_api):
    """Authored collision is not rewritten. Official decomposition stays."""
    del current, has_decomposition_api
    return None


def runtime_approximation(path, current, has_decomposition_api):
    """Authored approximation stays, including convexDecomposition and sdf."""
    del path, current, has_decomposition_api
    return None


def dense_collision_should_coarsen(path, face_count, limit=DENSE_COLLISION_FACES):
    """Official assets keep their convex hull. Do not replace it with local hulls.

    A gold LEGO car is authored ``convexHull``. Swapping that for a handful of
    sampled hulls lets the jaws pass through the visible body, and the car
    slips out. The only rewrite is ``convexDecomposition`` to SDF, below,
    because that cook is what freezes the simulator.
    """
    del path, face_count, limit
    return False


def coarse_hull_selection(points, limit=COARSE_HULL_POINTS):
    """Vertex indices whose hull still reaches the mesh extents."""
    count = len(points)
    if count <= limit:
        return list(range(count))
    extremes = set()
    for axis in range(3):
        extremes.add(min(range(count), key=lambda index: float(points[index][axis])))
        extremes.add(max(range(count), key=lambda index: float(points[index][axis])))
    chosen = set(extremes)
    if len(chosen) < limit:
        step = max(1, (count - 1) // max(1, limit - len(chosen)))
        index = 0
        while len(chosen) < limit and index < count:
            chosen.add(index)
            index += step
    return sorted(chosen)


def coarse_hull_clusters(points, divisions=(4, 4, 4), per_cell=8):
    """Local vertex groups so a car is several small hulls, not one blob.

    One convex hull of the whole car is a smooth shell: the jaws pass through
    the visible bricks and the car slips out. A million-triangle mesh does the
    opposite and makes every later closed-gripper step slow. Each occupied
    cell keeps the vertices farthest from the object center.
    """
    count = len(points)
    if count == 0:
        return []
    step = max(1, count // 200000)
    indices = range(0, count, step)
    mins = [float("inf")] * 3
    maxs = [float("-inf")] * 3
    for index in indices:
        point = points[index]
        for axis in range(3):
            value = float(point[axis])
            if value < mins[axis]:
                mins[axis] = value
            if value > maxs[axis]:
                maxs[axis] = value
    spans = [max(maxs[axis] - mins[axis], 1e-9) for axis in range(3)]
    center = [(mins[axis] + maxs[axis]) * 0.5 for axis in range(3)]
    cells = {}
    for index in indices:
        point = points[index]
        key = []
        for axis in range(3):
            bin_index = int((float(point[axis]) - mins[axis]) / spans[axis] * divisions[axis])
            if bin_index >= divisions[axis]:
                bin_index = divisions[axis] - 1
            if bin_index < 0:
                bin_index = 0
            key.append(bin_index)
        radius = sum((float(point[axis]) - center[axis]) ** 2 for axis in range(3))
        bucket = cells.setdefault(tuple(key), [])
        if len(bucket) < per_cell:
            bucket.append((radius, index))
        else:
            nearest = min(range(per_cell), key=lambda item: bucket[item][0])
            if radius > bucket[nearest][0]:
                bucket[nearest] = (radius, index)
    clusters = []
    leftover = []
    for bucket in cells.values():
        chosen = [index for _radius, index in bucket]
        if len(chosen) >= 4:
            clusters.append([points[index] for index in chosen])
        else:
            leftover.extend(chosen)
    if len(leftover) >= 4:
        clusters.append([points[index] for index in leftover])
    return clusters


def box_floor_slab(minimum, maximum, thickness=BOX_FLOOR_THICKNESS_M, inset=BOX_FLOOR_INSET_M):
    """A solid floor inside the box, sitting on the visual bottom.

    The slab does not extend below the cardboard, so the box still rests on
    the table. Eight millimetres is enough that a flat hammer cannot find a
    hole when a shoe lands on it.
    """
    width = float(maximum[0]) - float(minimum[0]) - 2.0 * inset
    depth = float(maximum[1]) - float(minimum[1]) - 2.0 * inset
    if width <= 0.02 or depth <= 0.02:
        return None
    center = (
        (float(minimum[0]) + float(maximum[0])) * 0.5,
        (float(minimum[1]) + float(maximum[1])) * 0.5,
        float(minimum[2]) + thickness * 0.5,
    )
    return center, (width, depth, thickness)


def _add_box_floor(prim):
    """Analytic floor collider. The cardboard mesh itself is a zero-thickness shell."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    if not path_mentions(prim.GetPath(), "box") or path_mentions(prim.GetPath(), "toolbox"):
        return False
    floor_path = prim.GetPath().AppendChild("box_floor")
    stage = prim.GetStage()
    if stage.GetPrimAtPath(floor_path):
        return False
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    bound = cache.ComputeLocalBound(prim)
    range_ = bound.GetRange()
    if range_.IsEmpty():
        return False
    slab = box_floor_slab(range_.GetMin(), range_.GetMax())
    if slab is None:
        return False
    center, size = slab
    cube = UsdGeom.Cube.Define(stage, floor_path)
    cube.CreateSizeAttr(1.0)
    cube.AddScaleOp().Set(Gf.Vec3f(float(size[0]), float(size[1]), float(size[2])))
    cube.AddTranslateOp().Set(Gf.Vec3d(float(center[0]), float(center[1]), float(center[2])))
    UsdGeom.Imageable(cube.GetPrim()).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    print(
        f"box_floor prim={prim.GetPath()} size_m={size[0]:.3f},{size[1]:.3f},{size[2]:.3f}",
        flush=True,
    )
    return True


def _tight_offsets(child, physx_schema):
    """Generate contacts at the visible surface, not a centimetre away."""
    collision = physx_schema.PhysxCollisionAPI.Apply(child)
    contact = collision.GetContactOffsetAttr()
    if not contact.IsValid():
        contact = collision.CreateContactOffsetAttr()
    contact.Set(CONTACT_OFFSET_M)
    rest = collision.GetRestOffsetAttr()
    if not rest.IsValid():
        rest = collision.CreateRestOffsetAttr()
    rest.Set(REST_OFFSET_M)


def _rigid_root(prim):
    from pxr import UsdPhysics

    current = prim
    while current and current.IsValid() and current.GetPath() != "/":
        if current.HasAPI(UsdPhysics.RigidBodyAPI):
            return current
        current = current.GetParent()
    parent = prim.GetParent()
    return parent if parent and parent.IsValid() else prim


def _write_hull(stage, path, cluster, physx_schema):
    from pxr import Gf, UsdGeom, UsdPhysics

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(float(point[0]), float(point[1]), float(point[2])) for point in cluster])
    counts, indices = [], []
    for index in range(1, len(cluster) - 1):
        counts.append(3)
        indices.extend((0, index, index + 1))
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    UsdGeom.Imageable(mesh.GetPrim()).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    hull = UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim())
    hull.CreateApproximationAttr().Set("convexHull")
    _tight_offsets(mesh.GetPrim(), physx_schema)
    return mesh.GetPrim()


def _drop_dense_collision(child):
    """The original triangles must not stay in the cooker.

    A dedicated collision mesh can lose its vertices. A visual mesh that also
    had collision keeps its picture and only loses the collision APIs.
    """
    from pxr import PhysxSchema, UsdGeom, UsdPhysics

    if "/collision" in str(child.GetPath()).lower():
        mesh = UsdGeom.Mesh(child)
        mesh.GetPointsAttr().Set([])
        mesh.GetFaceVertexCountsAttr().Set([])
        mesh.GetFaceVertexIndicesAttr().Set([])
    for api in (UsdPhysics.MeshCollisionAPI, UsdPhysics.CollisionAPI,
                PhysxSchema.PhysxSDFMeshCollisionAPI, PhysxSchema.PhysxConvexDecompositionCollisionAPI):
        if child.HasAPI(api):
            child.RemoveAPI(api)


def _install_coarse_hull(child, points):
    """Replace a million-triangle collider with a few local hulls."""
    from pxr import PhysxSchema

    clusters = coarse_hull_clusters(points)
    if not clusters:
        return 0
    stage = child.GetStage()
    root = _rigid_root(child)
    marker = root.GetPath().AppendChild("coarse_hull_done")
    if stage.GetPrimAtPath(child.GetPath().AppendChild("coarse_ready")):
        return len(clusters)
    try:
        for index, cluster in enumerate(clusters):
            path = root.GetPath().AppendChild("coarse_hull_%d" % index)
            if stage.GetPrimAtPath(path):
                continue
            _write_hull(stage, path, cluster, PhysxSchema)
        _drop_dense_collision(child)
        stage.DefinePrim(child.GetPath().AppendChild("coarse_ready"))
    except Exception as exc:
        print("collision_coarse_failed prim=%s reason=%s: %s" % (child.GetPath(), type(exc).__name__, exc), flush=True)
        return 0
    return len(clusters)


def keep_cavity(prim, resolution=None):
    """Leave the asset's collision as authored. Official decomposition stays."""
    del prim, resolution
    return 0
