"""Enable the Fabric transforms required to display CUDA physics motion."""

SETTINGS = ("/physics/fabricEnabled", "/physics/fabricUpdateTransformations", "/physics/fabricUseGPUInterop")


def configure():
    import omni.kit.app
    manager = omni.kit.app.get_app().get_extension_manager()
    extension_before = manager.is_extension_enabled("omni.physx.fabric")
    if not extension_before:
        manager.set_extension_enabled_immediate("omni.physx.fabric", True)
    extension_after = manager.is_extension_enabled("omni.physx.fabric")
    if not extension_after:
        raise RuntimeError("PhysX Fabric rendering extension is unavailable")
    import carb.settings
    settings = carb.settings.get_settings()
    before = {key: settings.get(key) for key in SETTINGS}
    for key in SETTINGS:
        settings.set_bool(key, True)
    after = {key: settings.get(key) for key in SETTINGS}
    if not all(after.values()):
        raise RuntimeError("Fabric transform updates could not be enabled")
    return {"before": before, "after": after,
            "extension_enabled_before": extension_before, "extension_enabled_after": extension_after}


def needs_particle_picture(env):
    """Cloth and liquid only. A rigid task must not copy particle state."""
    manager = getattr(env, "scene_manager", None)
    if manager is None:
        return False
    for name in ("_fluid_objects", "_garment_objects"):
        for group in getattr(manager, name, None) or ():
            if group:
                return True
    return False


def enable_render_fabric():
    """Attach the PhysX-to-renderer bridge without changing object spawning.

    ``use_fabric`` in the task config stays false, so cloth and drawers still
    spawn on the CPU. The bridge is only how the head camera sees link poses.
    GPU interop stays off: physics is on the CPU.
    """
    import carb.settings
    import omni.kit.app
    manager = omni.kit.app.get_app().get_extension_manager()
    # The module is inside the extension. Importing it before the extension
    # is enabled raises ModuleNotFoundError, and the cameras then stay on the
    # reset pose.
    if not manager.is_extension_enabled("omni.physx.fabric"):
        manager.set_extension_enabled_immediate("omni.physx.fabric", True)
    from omni.physxfabric import get_physx_fabric_interface
    settings = carb.settings.get_settings()
    settings.set_bool("/physics/fabricEnabled", True)
    # This flag copies every body into Fabric on every physics substep. At ten
    # substeps per command that alone dropped teleop from about 14 Hz to 6.6 Hz,
    # so the arm stepped. The explicit update below runs once per drawn frame.
    settings.set_bool("/physics/fabricUpdateTransformations", False)
    settings.set_bool("/physics/fabricUseGPUInterop", False)
    return get_physx_fabric_interface()


def _trace(env, step):
    if getattr(env, "_vr_render_trace", False):
        print('{"event": "render_mark", "step": "%s"}' % step, flush=True)


def layout_switch_flushes(rebuilt):
    """A pose swap must copy Fabric. A rebuilt scene must not.

    Double-tap X moves the same boxes onto the next layout. The paused
    present after that skips the copy, so the previous box stays on screen
    beside the new one. A present right after a task rebuild does not return
    from force_update, so that path still defers.
    """
    return not rebuilt


def sync_rendered_motion(env):
    """Push the current joint pose into the renderer before this frame is drawn.

    Writing USD alone leaves the camera on the pose from the last reset. The
    fabric bridge is what the render products sample. It is updated once per
    drawn frame, not on every physics substep.
    """
    if getattr(env, "_vr_skip_picture_sync", False):
        _trace(env, "sync_skipped")
        return None
    context = getattr(getattr(env, "sim", None), "sim", None)
    view = getattr(context, "physics_sim_view", None)
    playing = True
    is_playing = getattr(context, "is_playing", None)
    if is_playing is not None:
        try:
            playing = bool(is_playing())
        except Exception:
            playing = True
    # A present just after a task rebuild never returns from force_update.
    # timeline.pause() does not flip is_playing() until the next app update,
    # so the runner also sets _vr_defer_fabric_flush while the session is
    # paused. Teleop clears that flag before the next played frame.
    # A layout reset (double-tap Y) teleports poses while still paused. That
    # one present sets _vr_force_picture_flush so the cameras leave the old pose.
    forced = getattr(env, "_vr_force_picture_flush", False)
    defer = (not forced) and ((not playing) or getattr(env, "_vr_defer_fabric_flush", False))
    if not defer and view is not None:
        _trace(env, "kinematic_begin")
        view.update_articulations_kinematic()
        _trace(env, "kinematic_done")
    iface = getattr(env, "_vr_fabric", None)
    if iface is not None:
        import carb.settings
        settings = carb.settings.get_settings()
        # The flag has to stay on while the frame is drawn. The caller turns it
        # off afterwards so the other nine physics substeps do not copy.
        settings.set_bool(FABRIC_STEP, True)
        if defer:
            _trace(env, "fabric_paused")
            return "fabric"
        try:
            update = getattr(iface, "force_update", None) or iface.update
            _trace(env, "fabric_begin")
            update(0.0, 0.0)
            _trace(env, "fabric_done")
        except Exception:
            settings.set_bool(FABRIC_STEP, False)
            raise
        return "fabric"
    import omni.physx
    omni.physx.get_physx_interface().update_transformations(
        True, False, needs_particle_picture(env))
    return "usd"


FABRIC_STEP = "/physics/fabricUpdateTransformations"
# Fluid turns these on and leaves them on, so all ten substeps copy particles
# back to USD. pour_liquid_into_cup then spends about 112 ms in take_action.
# The drawn frame only needs the last substep.
PARTICLE_USD = ("/physics/updateToUsd", "/physics/updateParticlesToUsd")


def bind_fabric_last_substep(env, settings, interval):
    """Copy poses into Fabric on the last physics substep of a command.

    The copy is most of a CPU physics step when it runs on all ten substeps.
    The camera is drawn once per command, so only the final pose is visible.
    A liquid task also copies particles on that same substep, not on the
    other nine.
    """
    if getattr(env, "_vr_fabric_substep", False):
        return False
    original = getattr(env, "sim_step", None)
    if original is None:
        return False
    interval = max(1, int(interval or 1))
    state = {"i": 0}

    def sim_step(*args, **kwargs):
        state["i"] += 1
        copy = state["i"] % interval == 0
        particles = copy and needs_particle_picture(env)
        if copy:
            settings.set_bool(FABRIC_STEP, True)
        if particles:
            for key in PARTICLE_USD:
                settings.set_bool(key, True)
        try:
            return original(*args, **kwargs)
        finally:
            if copy:
                settings.set_bool(FABRIC_STEP, False)
            if particles:
                for key in PARTICLE_USD:
                    settings.set_bool(key, False)

    env.sim_step = sim_step
    env._vr_fabric_substep = True
    return True


def set_fluid_surface(env, enabled):
    """Keep the liquid surface on. The 2.5 cm particle skin stays.

    The particle spheres are hidden. Turning the surface off leaves the
    bottle empty, so a request to disable it is ignored.
    """
    if not enabled:
        return 0
    manager = getattr(env, "scene_manager", None)
    if manager is None:
        return 0
    changed = 0
    for group in getattr(manager, "_fluid_objects", None) or ():
        if not isinstance(group, dict):
            continue
        for obj in group.values():
            system = getattr(obj, "particle_system", None)
            prim = system.GetPrim() if system is not None and hasattr(system, "GetPrim") else None
            if prim is None:
                continue
            attr = prim.GetAttribute("physxParticleIsosurface:isosurfaceEnabled")
            if attr is None or not attr.IsValid():
                continue
            if attr.Get() is not True:
                attr.Set(True)
                changed += 1
    return changed


def bind_particle_usd_last_substep(env, settings, interval):
    """Upload liquid positions on the drawn substep. Leave the surface on.

    Switching the surface off made pour_by_language run near 10 Hz and left
    the bottles empty, because the spheres are hidden. The surface stays on.
    Copying every particle back to USD still happens only on the drawn
    substep. The 2.5 cm contact skin is unchanged.
    """
    if getattr(env, "_vr_particle_substep", False):
        return False
    original = getattr(env, "sim_step", None)
    if original is None:
        return False
    interval = max(1, int(interval or 1))
    state = {"i": 0, "on": False}

    def show_surface(copy):
        set_fluid_surface(env, True)
        for key in PARTICLE_USD:
            settings.set_bool(key, copy)
        state["on"] = True

    def sim_step(*args, **kwargs):
        state["i"] += 1
        has_particles = needs_particle_picture(env)
        copy = has_particles and state["i"] % interval == 0
        if has_particles:
            show_surface(copy)
        try:
            return original(*args, **kwargs)
        finally:
            if copy:
                for key in PARTICLE_USD:
                    settings.set_bool(key, False)

    def take_action(*args, **kwargs):
        # One command is collect_interval physics steps. Start at zero so
        # the last of those steps is the one that builds the liquid.
        state["i"] = 0
        return original_take(*args, **kwargs)

    def ensure():
        # A settle or a short step can finish with the surface off. The
        # spheres are hidden, so the bottle would be empty. Build it once
        # before the picture, and not again while it is already on.
        if state["on"] or not needs_particle_picture(env):
            return
        show_surface(True)
        try:
            original(render=False)
        finally:
            for key in PARTICLE_USD:
                settings.set_bool(key, False)
            state["on"] = True

    original_take = getattr(env, "take_action", None)
    env.sim_step = sim_step
    if original_take is not None:
        env.take_action = take_action
    env._vr_ensure_fluid_surface = ensure
    env._vr_particle_substep = True
    return True


def _bind_particle_picture(env):
    try:
        import carb.settings
    except ImportError:
        return False
    interval = getattr(getattr(env, "obs_manager", None), "collect_interval", 10)
    return bind_particle_usd_last_substep(env, carb.settings.get_settings(), interval)


def _bind_cpu_fabric_substep(env):
    import carb.settings
    interval = getattr(getattr(env, "obs_manager", None), "collect_interval", 10)
    return bind_fabric_last_substep(env, carb.settings.get_settings(), interval)


def bind_picture_sync(env):
    """Make later ``env.render`` calls show the pose physics has now."""
    if getattr(env, "_vr_picture_sync", False):
        return False
    original = getattr(env, "render", None)
    if original is None:
        return False

    def render(*args, **kwargs):
        mode = None
        _trace(env, "sync_begin")
        try:
            mode = sync_rendered_motion(env)
        except Exception as exc:
            if not getattr(env, "_vr_picture_sync_error", None):
                env._vr_picture_sync_error = "%s: %s" % (type(exc).__name__, exc)
                print('{"event": "picture_sync_failed", "reason": "%s"}' % env._vr_picture_sync_error, flush=True)
        _trace(env, "draw_begin")
        ensure = getattr(env, "_vr_ensure_fluid_surface", None)
        if ensure is not None:
            try:
                ensure()
            except Exception:
                pass
        try:
            return original(*args, **kwargs)
        finally:
            _trace(env, "draw_done")
            if mode == "fabric":
                try:
                    import carb.settings
                    carb.settings.get_settings().set_bool(FABRIC_STEP, False)
                except Exception:
                    pass

    env.render = render
    env._vr_picture_sync = True
    return True


def install(env):
    context = env.sim.sim
    if str(context.device).startswith("cuda"):
        if not context.cfg.use_fabric or context._fabric_iface is None:
            raise RuntimeError("CUDA robot rendering requires an active Fabric interface")
        result = configure()
        context.forward()
        return {"device": str(context.device), "required": True,
                "picture_sync": bind_picture_sync(env),
                "particle_picture": _bind_particle_picture(env), **result}
    try:
        env._vr_fabric = enable_render_fabric()
        mode = "fabric"
    except Exception as exc:
        mode = "usd"
        env._vr_picture_transport_error = "%s: %s" % (type(exc).__name__, exc)
    # Do not copy on a physics substep. On hang_mugs that copy of every mug
    # made one of the ten substeps dominate the command (about 8 ms average,
    # take_action p95 over 200 ms, 6.6 Hz on B). The playing frame already
    # force-updates Fabric once, which is what the cameras sample.
    return {"device": str(context.device), "required": False,
            "picture": mode, "picture_sync": bind_picture_sync(env),
            "particle_picture": _bind_particle_picture(env),
            "fabric_last_substep": False,
            "picture_transport_error": getattr(env, "_vr_picture_transport_error", None)}
