"""Keep diagnostic preview controllable after the official success signal."""


def install(env, on_success):
    if env.num_envs != 1 or env.datagen is not None:
        raise ValueError("Continuous preview requires one environment without recording")
    original = env.is_episode_end
    observed = False

    def is_episode_end():
        nonlocal observed
        # Success is latched for this preview. Continue checking explicit
        # environment failure and the step limit, without sampling another
        # terminal camera frame on every subsequent action.
        if (observed and env.success[0] and not env.end_flag[0]
                and env.take_action_cnt[0] < env.step_lim):
            return False
        ended = original()
        if (ended and env.end_flag[0] and env.success[0]
                and env.take_action_cnt[0] < env.step_lim):
            env.end_flag[0] = False
            if not observed:
                observed = True
                on_success()
            return False
        return ended

    env.is_episode_end = is_episode_end


def operator_notice(phase, reason):
    """Chinese explanation for a timeout or other stop, shown on the panel."""
    reason = "" if reason is None else str(reason)
    known = {
        "collection_timeout": "已超时：达到步数上限。可保存、丢弃或重置，然后重新采集",
        "recording_limit_save_required": "已录满。请保存或丢弃，再重置后重新采集",
        "task_failed": "评测未通过。可保存、丢弃或重置，然后重新采集",
        "official_timeout_or_failure": "这一条已结束。可保存、丢弃或重置，然后重新采集",
        "retry_save_or_discard": "保存失败。可重试保存，或丢弃后重置再采集",
    }
    if reason in known:
        return known[reason]
    if phase == "recording_error":
        return "录制异常：" + reason[:48]
    if phase == "error" or reason.startswith("scene_reset_failed") or reason.startswith("exception:"):
        detail = reason.split(":", 1)[-1].strip() if ":" in reason else reason
        return "异常：" + (detail or "未知")[:48]
    return ""


def paused_redraw(end_flag):
    """Choose how to refresh a paused window.

    ``env.render()`` does not return while an ended episode still has
    ``end_flag`` set, so save and discard never reach the handler. Pump the
    interface instead; render again only after that flag is cleared.
    """
    return "interface" if end_flag else "scene"


def release_failed_queries(env):
    """Drop a latched lift count so the next step can succeed again.

    align_blocks allows zero lifts. Pushing the set square pops a cube by
    about 7 mm, the count exceeds the aim, and every later step stays failed.
    """
    manager = getattr(env, "reward_manager", None)
    groups = getattr(manager, "query_list", None) if manager is not None else None
    if not groups:
        return
    for queries in groups:
        for query in queries:
            if len(query) >= 3 and query[2] > query[1]:
                query[2] = query[1]


def install_operator_horizon(env, on_success=None, on_failure=None):
    """Task success must not freeze teleop. The recording cap still ends the episode.

    A checker failure, such as a cube lifting while the set square pushes it,
    also used to set the episode ended. The arms then stop until the operator
    discards. Collection keeps stepping. The lifted cube still blocks a
    success score until it is back down.
    """
    if env.num_envs != 1:
        raise ValueError("Operator horizon requires one environment")
    state = getattr(env, "_vr_operator_horizon", None)
    if state is not None:
        return state
    original = env.is_episode_end
    state = {"noted": False, "fail_noted": False}

    def is_episode_end():
        under_cap = env.take_action_cnt[0] < env.step_lim
        if state["noted"] and env.success[0] and not env.end_flag[0] and under_cap:
            return False
        ended = original()
        if ended and env.end_flag[0] and under_cap:
            failed = not env.success[0]
            env.end_flag[0] = False
            if failed:
                env.success[0] = True
                release_failed_queries(env)
                if not state["fail_noted"]:
                    state["fail_noted"] = True
                    if on_failure is not None:
                        on_failure()
                return False
            if not state["noted"]:
                state["noted"] = True
                if on_success is not None:
                    on_success()
            return False
        return ended

    env.is_episode_end = is_episode_end
    env._vr_operator_horizon = state
    return state


def reset_operator_horizon(env):
    state = getattr(env, "_vr_operator_horizon", None)
    if state is not None:
        state["noted"] = False
        state["fail_noted"] = False
