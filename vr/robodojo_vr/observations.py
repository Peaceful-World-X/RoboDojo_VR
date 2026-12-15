"""Sample owned CPU observations once; the async recorder owns its image copies."""
import numpy as np


def install(env):
    def get_obs_batch(env_idx_list=None, last_frame=False):
        indices = [0] if env_idx_list is None else list(env_idx_list)
        if indices != [0]:
            raise ValueError("VR observations are single-environment")
        if env.physx_monitor_enabled:
            env._check_physx_broken_envs()
            env._check_endpose_finite(indices)
        env.render()
        data = env.obs_manager.get_obs(env_idx_list=indices)[0]
        for camera in data.get("vision",{}).values():
            if "color" in camera:
                camera["color"] = np.ascontiguousarray(camera["color"])
        if (not env.end_flag[0] or last_frame) and not env.datagen_skip_video:
            env._stream_vision(0,data)
        result = [{**data,"env_idx":0,"_owned_vision":True}]
        if env.datagen is not None:
            env.datagen.capture_batch(result)
        return result
    env.get_obs_batch = get_obs_batch
