"""Official settle, then reset the scene instead of raising UnStableError.

The eval path rejects a layout that is still moving and raises. A teleop
switch has to return. Each failed check puts the objects back on their saved
poses and tries again. After the last try the poses are reset once more and
the switch continues.
"""

SETTLE_ATTEMPTS = 3


def settle_or_reset(attempt, attempts=SETTLE_ATTEMPTS):
    """Run an official stability check, resetting between failures.

    ``attempt`` returns ``(stable, unstable_envs)`` and is responsible for
    putting the scene back on its saved poses before it checks. The last
    failure still returns so the caller can reset once more and continue.
    """
    last = []
    for index in range(1, attempts + 1):
        stable, unstable = attempt()
        last = list(unstable)
        if stable:
            return {"stable": True, "attempts": index, "unstable": last}
    return {"stable": False, "attempts": attempts, "unstable": last}


def install(env):
    env.vr_fast_settle = False
    env.vr_collection_settle = False

    def setup_scene():
        progress = getattr(env, "vr_switch_progress", None)
        if progress is not None:
            progress(0.08)

        def attempt():
            env.vr_fast_settle = False
            env.vr_collection_settle = False
            for idx in range(env.num_envs):
                env.success[idx] = True
                env.end_flag[idx] = False
            env.scene_manager.apply_saved_poses(env_idx_list=list(range(env.num_envs)))
            env._align_layout_success()
            success, unstable_envs = env.scene_manager.layout_manager.check_layout_stability(
                env, render=False)
            unstable_envs = [idx for idx in set(unstable_envs) if idx < env.num_envs]
            return bool(success) and not unstable_envs, unstable_envs

        result = settle_or_reset(attempt)
        if not result["stable"]:
            for idx in range(env.num_envs):
                env.success[idx] = True
                env.end_flag[idx] = False
            env.scene_manager.apply_saved_poses(env_idx_list=list(range(env.num_envs)))
            print(
                "[vr] scene_reset_after_unstable attempts=%s unstable=%s"
                % (result["attempts"], result["unstable"]),
                flush=True,
            )
        else:
            print(
                "[vr] scene_settle_stable attempts=%s" % result["attempts"],
                flush=True,
            )
        env.episode_nums = env.num_envs
        env.unstable_nums = 0 if result["stable"] else len(result["unstable"])
        if progress is not None:
            progress(0.9)
        for _ in range(8):
            env.sim_step()
        if getattr(env, "physx_monitor_enabled", False):
            env._check_physx_broken_envs()
        if progress is not None:
            progress(0.96)

    env.setup_scene = setup_scene
