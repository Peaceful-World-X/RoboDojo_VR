"""Task, seed, and layout choices that can be swapped inside one running simulator."""

import ast
import copy
import inspect
import re
import textwrap
import types
from pathlib import Path

OBJECT_KEYS = ("Rigid", "Dynamic", "Geometry", "Articulation", "Garment", "Fluid")
# These stay on the live environment. Binding them would call super() against
# the wrong class. Reward helpers defined beside run_reward must be bound.
_ENV_OWNED = {"__init__", "reset", "step", "close", "_setup_scene", "_post_setup_scene"}


def _task_methods(task_cls):
    """Functions a task defines before it reaches the shared environment base."""
    found = {}
    for cls in task_cls.__mro__:
        if cls.__name__ in {"TaskEnv", "EvalEnv", "object"}:
            break
        for name, value in cls.__dict__.items():
            if name in found or name in _ENV_OWNED or name.startswith("__"):
                continue
            if isinstance(value, types.FunctionType):
                found[name] = value
    return found


def _init_literals(init):
    """Constant ``self.name = ...`` assignments from a task constructor."""
    try:
        source = textwrap.dedent(inspect.getsource(init))
        tree = ast.parse(source)
    except (OSError, TypeError, SyntaxError):
        return {}
    function = tree.body[0]
    if not isinstance(function, ast.FunctionDef):
        return {}
    literals = {}
    for node in function.body:
        if not isinstance(node, ast.Assign):
            continue
        try:
            value = ast.literal_eval(node.value)
        except (ValueError, SyntaxError):
            continue
        for target in node.targets:
            if (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "self"
            ):
                literals[target.attr] = value
    return literals


def _task_constants(task_cls):
    """Class constants and constructor literals the bound methods still read.

    The live object stays an EvalEnv, so ``self.BREAD_LABELS`` and ``self.OPS``
    are not found unless they are copied onto that object.
    """
    chain = []
    for cls in task_cls.__mro__:
        if cls.__name__ in {"TaskEnv", "EvalEnv", "object"}:
            break
        chain.append(cls)
    values = {}
    for cls in reversed(chain):
        for name, value in cls.__dict__.items():
            if name.startswith("__") or name in _ENV_OWNED or callable(value):
                continue
            values[name] = value
        init = cls.__dict__.get("__init__")
        if isinstance(init, types.FunctionType):
            for name, value in _init_literals(init).items():
                values[name] = value
    values.pop("reward_manager", None)
    values.pop("step_lim", None)
    return values


def step_limit(task_cls, default=800):
    """Read the literal ``self.step_lim`` assigned by the task constructor."""
    for cls in task_cls.__mro__:
        init = cls.__dict__.get("__init__")
        if init is None:
            continue
        try:
            source = textwrap.dedent(inspect.getsource(init))
        except (OSError, TypeError):
            continue
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Constant):
                continue
            if type(node.value.value) is not int:
                continue
            for target in node.targets:
                if isinstance(target, ast.Attribute) and target.attr == "step_lim":
                    return node.value.value
    return default


def collection_step_limit(task_cls, *, benchmark, recording, max_frames):
    """Eval horizons stop a benchmark. A recording run stops at the recording cap."""
    if benchmark:
        return 10**9
    if recording:
        frames = int(max_frames)
        if frames < 30:
            raise ValueError("Recording cap is too small")
        return frames
    return step_limit(task_cls)


def merge_object_config(task_config, scene_config):
    """Combine a task yaml with the scene fixtures LayoutManager normally moves across."""
    task = copy.deepcopy(task_config)
    scene = copy.deepcopy(scene_config)
    for key in OBJECT_KEYS:
        if key not in scene:
            continue
        block = scene[key]
        if key not in task:
            task[key] = copy.deepcopy(block)
        else:
            task[key] = list(task[key]) + list(block)
    return task


def bind_running_task(env, task, seed, layout, task_cls, task_config, step_lim):
    """Point an existing environment at another task, seed, and layout index.

    This does not close or recreate the simulator. ``env.reset`` still has to
    run afterwards so the saved layout is loaded.
    """
    seed, layout = int(seed), int(layout)
    env.task_name = task
    env.eval_cfg["task_name"] = task
    env.eval_cfg["seed"] = seed
    if hasattr(env, "eval_seed"):
        env.eval_seed = seed
    manager = env.seed_manager
    manager.task_name = task
    manager.config["task_name"] = task
    manager.config["seed"] = seed
    try:
        manager.init_eval()
    except OSError as exc:
        raise ValueError(f"No layout directory for {task} seed {seed}") from exc
    if layout not in manager.seed_info:
        available = sorted(manager.seed_info)
        raise ValueError(f"Layout {layout} is not available for {task} seed {seed}; have {available}")
    env.scene_manager.layout_manager.task_config = task_config
    methods = _task_methods(task_cls)
    for name in getattr(env, "_vr_bound_task_methods", ()):
        if name not in methods:
            try:
                delattr(env, name)
            except AttributeError:
                pass
    for name, function in methods.items():
        setattr(env, name, types.MethodType(function, env))
    env._vr_bound_task_methods = tuple(methods)
    constants = _task_constants(task_cls)
    for name in getattr(env, "_vr_bound_task_attrs", ()):
        if name not in constants:
            try:
                delattr(env, name)
            except AttributeError:
                pass
    for name, value in constants.items():
        try:
            stored = copy.deepcopy(value)
        except Exception:
            stored = value
        setattr(env, name, stored)
    env._vr_bound_task_attrs = tuple(constants)
    if not hasattr(env, "gen_instruction"):
        env.gen_instruction = types.MethodType(lambda self, env_idx=0: None, env)
    env.step_lim = int(step_lim)
    if getattr(env, "obs_manager", None) is not None:
        env.obs_manager.task_name = task
    if getattr(env, "datagen", None) is not None:
        env.datagen.task_name = task
    return {"task": task, "seed": seed, "layout": layout}


def live_grade(env, official_success=None):
    """Score already produced by the eval reward step.

    ``env.success`` stays true while an episode is open, so it is not the
    success flag. A full score, or the horizon latching official success, is.
    ``RewardManager.reset`` clears the cached score, so a layout or task
    switch that resets the manager reports the new task from zero until its
    own checks run.
    """
    score = 0.0
    manager = getattr(env, "reward_manager", None)
    gated = getattr(manager, "_gated_score_lst", None) if manager is not None else None
    # Read the number only. Calling get_reward, step, or a pose check here runs
    # while a layout switch may already have dropped the physics view, and that
    # call does not return.
    if gated:
        try:
            value = float(gated[0])
        except Exception:
            value = 0.0
        if value == value:
            score = value
    score = min(100.0, max(0.0, score))
    # A failed episode must not keep the previous task's success latch.
    success = official_success is True or (official_success is not False and score >= 100.0 - 1e-3)
    if official_success is True:
        score = 100.0
    return {"score": score, "success": success}


def refresh_task_checks(env):
    """Re-register reward checks after reset.

    ``RewardManager.reset`` clears the check list, and an empty list is treated
    as immediate success. The first episode registers checks after reset; a
    scene switch has to do the same or teleop stops on the next action.
    """
    env.run_reward()
    # Only the task bound for this scene may register score checks. A previous
    # task's get_score looks up objects that are no longer in the layout.
    if "get_score" in getattr(env, "_vr_bound_task_methods", ()):
        env.get_score()
    if hasattr(env, "reward_manager"):
        env.success[0] = True
        env.reward_manager.init_state()
    if getattr(env, "interact", False):
        # Support-arm tasks create these lists in __init__/reset, which stay on
        # the original environment class. A switched-in task still needs them.
        count = int(env.num_envs)
        env.support_arm_action = [[] for _ in range(count)]
        env.query_support_times = [0 for _ in range(count)]
        env.pending_support_check = [None for _ in range(count)]
        if hasattr(env, "query_support_arm_traj"):
            env.query_support_arm_traj(env_idx=0)


class SceneCatalog:
    def __init__(self, root, config_name, index, benchmark="RoboDojo"):
        self.root = Path(root)
        self.config_name = config_name
        self.benchmark = benchmark
        self.index = index

    def profile(self, task):
        common = self.index.get("common", {})
        info = self.index.get("tasks", {}).get(task)
        if info is None:
            raise ValueError(f"Unknown task {task}")
        return {key: info.get(key, common.get(key))
                for key in ("scene_config", "robot_config", "camera_config")}

    def compatible(self, task, reference):
        return self.profile(task) == self.profile(reference)

    def layout_root(self):
        return self.root / "Assets" / "Eval_Layout" / self.benchmark / self.config_name

    def layouts(self, task, seed):
        directory = self.layout_root() / str(int(seed))
        if not directory.is_dir():
            return []
        pattern = re.compile(rf"{re.escape(task)}_\d+\.json$")
        files = [path for path in directory.iterdir() if pattern.fullmatch(path.name)]
        files.sort(key=lambda path: int(path.stem.rsplit("_", 1)[-1]))
        return list(range(len(files)))

    def seeds(self, task):
        root = self.layout_root()
        if not root.is_dir():
            return []
        found = []
        for path in root.iterdir():
            if path.is_dir() and path.name.isdigit() and self.layouts(task, int(path.name)):
                found.append(int(path.name))
        return sorted(found)

    def switchable_tasks(self, reference):
        names = []
        for name in sorted(self.index.get("tasks", {})):
            if self.compatible(name, reference) and self.seeds(name):
                names.append(name)
        return names
