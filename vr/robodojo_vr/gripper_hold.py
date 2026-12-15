"""Keep the gripper jaws able to leave a contact and to hold force.

Both jaws share one opening. Separation is 1.2 m/s, the same as the close, so
a contact does not throw one jaw off the object. The squeeze itself comes from
the position preload in grip_pair, not from a velocity feed-forward.
"""

PHYSICS_DT_S = 0.004
FINGER_STROKE_M = 0.044
CONTACT_OFFSET_M = 0.0
REST_OFFSET_M = 0.0
SOLVER_POSITION_ITERS = 16
# 1.2 m/s closes the 44 mm stroke in about 0.04 s. Separation uses the same
# speed. A faster kick throws one jaw off the block and the two jaws swap.
GRIPPER_JOINT_VELOCITY_MPS = 1.2
GRIPPER_STIFFNESS = 2300.0
GRIPPER_DAMPING = 100.0
DEPENETRATION_MPS = 1.2
ARM_LINKS = ("link1", "link2", "link3", "link4", "link5", "link6")
ARM_DEPENETRATION_MPS = 0.5
FINGER_NAMES = ("link7", "link8")
CCD_NAMES = ("link6", "link7", "link8")


def _grip_report():
    """Constants that the live path actually uses."""
    return {
        "depenetration_mps": DEPENETRATION_MPS,
        "contact_offset_m": CONTACT_OFFSET_M,
        "velocity_mps": GRIPPER_JOINT_VELOCITY_MPS,
        "stiffness": GRIPPER_STIFFNESS,
        "damping": GRIPPER_DAMPING,
    }


def _is_robot(prim):
    path = str(prim.GetPath())
    return "/robot0" in path or "/robot1" in path


def _link_name(prim, names):
    path = str(prim.GetPath())
    return _is_robot(prim) and any(
        path.endswith(f"/{name}") or f"/{name}/" in path for name in names
    )


def _is_finger(prim):
    return _link_name(prim, FINGER_NAMES)


def _enable_ccd(prim, physx_schema):
    api = physx_schema.PhysxRigidBodyAPI(prim)
    ccd = api.GetEnableCCDAttr()
    if not ccd.IsValid():
        ccd = api.CreateEnableCCDAttr()
    ccd.Set(True)


def _set_separation(prim, physx_schema, speed):
    api = physx_schema.PhysxRigidBodyAPI(prim)
    attr = api.GetMaxDepenetrationVelocityAttr()
    if not attr.IsValid():
        attr = api.CreateMaxDepenetrationVelocityAttr()
    attr.Set(speed)


def _set_depenetration(prim, physx_schema, speed):
    api = physx_schema.PhysxRigidBodyAPI(prim)
    attr = api.GetMaxDepenetrationVelocityAttr()
    if not attr.IsValid():
        attr = api.CreateMaxDepenetrationVelocityAttr()
    attr.Set(speed)
    iters = api.GetSolverPositionIterationCountAttr()
    if not iters.IsValid():
        iters = api.CreateSolverPositionIterationCountAttr()
    iters.Set(SOLVER_POSITION_ITERS)
    _enable_ccd(prim, physx_schema)


def _filter_jaw_pair(stage):
    """The two jaws must not collide with each other.

    After a car slips out they close through one another. That overlap stays
    in the solver, so the closed gripper then moves slowly.
    """
    from pxr import UsdPhysics

    found = {}
    for prim in stage.Traverse():
        if prim.GetName() not in FINGER_NAMES or not _is_finger(prim):
            continue
        path = str(prim.GetPath())
        robot = "robot0" if "/robot0" in path else "robot1" if "/robot1" in path else None
        if robot is None:
            continue
        found.setdefault(robot, {})[prim.GetName()] = prim
    count = 0
    for pair in found.values():
        if "link7" not in pair or "link8" not in pair:
            continue
        api = UsdPhysics.FilteredPairsAPI.Apply(pair["link7"])
        relation = api.GetFilteredPairsRel()
        if not relation:
            relation = api.CreateFilteredPairsRel()
        relation.AddTarget(pair["link8"].GetPath())
        count += 1
    return count


def _tighten_finger_collision(prim, physx_schema):
    """Put finger contacts on the visible pad instead of a default offset away."""
    from pxr import Usd, UsdGeom, UsdPhysics

    for child in Usd.PrimRange(prim):
        if not (child.IsA(UsdGeom.Mesh) and child.HasAPI(UsdPhysics.CollisionAPI)):
            continue
        collision = physx_schema.PhysxCollisionAPI.Apply(child)
        for name, value in (("ContactOffset", CONTACT_OFFSET_M), ("RestOffset", REST_OFFSET_M)):
            attr = getattr(collision, f"Get{name}Attr")()
            if not attr.IsValid():
                attr = getattr(collision, f"Create{name}Attr")()
            attr.Set(value)


def _tune_stage(stage):
    from pxr import PhysxSchema
    fingers = objects = skins = 0
    for prim in stage.Traverse():
        finger = _is_finger(prim)
        arm = _link_name(prim, ARM_LINKS)
        if prim.HasAPI(PhysxSchema.PhysxRigidBodyAPI) and prim.GetName() in CCD_NAMES and _link_name(prim, CCD_NAMES):
            if finger:
                _set_depenetration(prim, PhysxSchema, DEPENETRATION_MPS)
                _tighten_finger_collision(prim, PhysxSchema)
                fingers += 1
            else:
                _enable_ccd(prim, PhysxSchema)
        # A 5 m/s separation on the arm launches the wrist backwards through
        # the table. Fingers keep the fast value so a grasp can still open.
        if prim.HasAPI(PhysxSchema.PhysxRigidBodyAPI) and arm and prim.GetName() in ARM_LINKS:
            _set_separation(prim, PhysxSchema, ARM_DEPENETRATION_MPS)
    _filter_jaw_pair(stage)
    return fingers, objects, skins


def _limit_gripper_joints(env):
    count = 0
    manager = env.robot_manager
    for robot, articulation in zip(manager.robot_list, manager.robot_key):
        if getattr(robot, "robot_type", None) != "arm":
            continue
        indices = [int(index) for index in robot.gripper_joint_indices]
        if not indices:
            continue
        articulation.write_joint_velocity_limit_to_sim(GRIPPER_JOINT_VELOCITY_MPS, joint_ids=indices)
        articulation.write_joint_stiffness_to_sim(GRIPPER_STIFFNESS, joint_ids=indices)
        articulation.write_joint_damping_to_sim(GRIPPER_DAMPING, joint_ids=indices)
        count += len(indices)
    return count


def _official_contact_report():
    """Finger and arm contact stay on the asset. Do not rewrite them."""
    return {"official_contact": True, "joints": 0, "fingers": 0, "objects": 0, "skins": 0}


def open_gripper_joint(scale, sign):
    """Joint position of an open jaw. Sign +1 opens toward the high stop."""
    low, high = float(scale[0]), float(scale[1])
    return high if float(sign) == 1.0 else low


def write_open_grippers(env):
    """Park every jaw on its open stop, leaving the arm at the authored home."""
    import torch
    opened = 0
    manager = env.robot_manager
    for robot, key in zip(manager.robot_list, manager.robot_key):
        if getattr(robot, "robot_type", None) != "arm" or getattr(robot, "ee_type", None) != "gripper":
            continue
        indices = [int(index) for index in getattr(robot, "gripper_joint_indices", ())]
        if not indices:
            continue
        opening = open_gripper_joint(robot.gripper_scale, robot.gripper_move["sign"])
        position = key.data.default_joint_pos.clone()
        velocity = torch.zeros_like(key.data.joint_vel)
        position[:, indices] = opening
        key.write_joint_state_to_sim(position, velocity)
        key.set_joint_position_target(position)
        key.set_joint_velocity_target(velocity)
        opened += len(indices)
    return opened


def refresh(env):
    """Drop a carried grip target after a scene change. Contact stays official."""
    memory = getattr(env.robot_manager, "_vr_grip_memory", None)
    if memory is not None:
        memory.clear()
    return _official_contact_report()


def install(env):
    env._vr_gripper_hold = True
    return _official_contact_report()
