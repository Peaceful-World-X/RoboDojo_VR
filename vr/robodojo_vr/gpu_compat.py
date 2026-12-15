"""Expose CUDA scene poses as NumPy to the unchanged official reward code."""


def cpu_value(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy().copy()
    return value


def install(env, can_cache=lambda: False):
    manager = env.scene_manager.layout_manager
    original = manager.get_instance_pose
    cache = {}
    last_step = [None]
    def get_instance_pose(*args, **kwargs):
        step = env.sim._sim_step_counter
        if step != last_step[0]:
            cache.clear()
            last_step[0] = step
        key = args, tuple(sorted(kwargs.items()))
        if not can_cache():
            return tuple(cpu_value(value) for value in original(*args, **kwargs))
        if key not in cache:
            cache[key] = tuple(cpu_value(value) for value in original(*args, **kwargs))
        return tuple(value.copy() if hasattr(value, "copy") else value for value in cache[key])
    manager.get_instance_pose = get_instance_pose
    for name in ("get_joint", "get_link_pose", "get_end_effector_real_val"):
        original_read = getattr(env.robot_manager, name)
        import inspect
        signature = inspect.signature(original_read)
        stored, counter = {}, [None]
        def read(*args, original_read=original_read, signature=signature, stored=stored, counter=counter, **kwargs):
            if not can_cache():
                return original_read(*args, **kwargs)
            step = env.sim._sim_step_counter
            if step != counter[0]:
                stored.clear()
                counter[0] = step
            def key_value(value):
                if isinstance(value, (list,tuple)):
                    return tuple(value)
                try:
                    hash(value)
                    return value
                except TypeError:
                    return id(value)
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            if bound.arguments.get("env_idx_list", [0]) is None:
                bound.arguments["env_idx_list"] = [0]
            key = tuple((k,key_value(v)) for k,v in sorted(bound.arguments.items()))
            if key not in stored:
                stored[key] = original_read(*args, **kwargs)
            return {k: v.copy() if hasattr(v,"copy") else v for k,v in stored[key].items()}
        setattr(env.robot_manager, name, read)
