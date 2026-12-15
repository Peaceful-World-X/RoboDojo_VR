"""Independent VR simulation loop. Only this thread calls Isaac/RoboDojo APIs."""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time

from isaaclab.app import AppLauncher
from robodojo_vr.diagnostics import RuntimeProbe

p = argparse.ArgumentParser(allow_abbrev=False)
p.add_argument("--repo", type=Path, required=True)
p.add_argument("--task", default="stack_bowls")
p.add_argument("--seed", type=int, default=100)
p.add_argument("--layouts", default="0")
p.add_argument("--output", type=Path, required=True)
p.add_argument("--vr-config", type=Path, default=Path("/opt/robodojo-vr/config/vr.json"))
p.add_argument("--listen-port", type=int, default=60062)
p.add_argument("--purpose", choices=("diagnostic", "training"), default="diagnostic")
p.add_argument("--seconds", type=float, default=0)
p.add_argument("--no-record", action="store_true")
p.add_argument("--diagnostics", action="store_true", help="Persist stage traces and dump thread stacks on stalls")
p.add_argument("--render-profile", choices=("quality", "performance", "balanced"))
p.add_argument("--benchmark", action="store_true", help="Diagnostic-only long-duration test; disables task step limit")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()


def report(event, **values):
    print(json.dumps({"event": event, **values}, ensure_ascii=False, allow_nan=False), flush=True)


def paused_render_enabled(headless):
    """GUI needs paused redraws; headless mode has no surface to refresh."""
    return not headless


def restore_arms_home(env, sides=None):
    """Put the requested arms back on their authored joint pose. Scene objects stay."""
    import torch
    for idx, robot in enumerate(env.robot_manager.robot_list):
        if getattr(robot, "robot_type", None) != "arm":
            continue
        arm_name = str(getattr(robot, "arm_name", ""))
        side = "left" if arm_name.startswith("left") else "right" if arm_name.startswith("right") else None
        if sides is not None and side not in sides:
            continue
        key = env.robot_manager.robot_key[idx]
        position = key.data.default_joint_pos.clone()
        velocity = torch.zeros_like(key.data.joint_vel)
        key.write_joint_state_to_sim(position, velocity)
        key.set_joint_position_target(position)
        key.set_joint_velocity_target(velocity)


def publish_teleport(env):
    """Copy teleported physics poses into the rendered picture.

    Physics moves immediately, but the render cache can keep the previous
    layout on screen as a ghost until both the USD transforms and the
    temporal filter are refreshed.
    """
    try:
        import omni.physx
        omni.physx.get_physx_interface().update_transformations(True, True, True)
    except Exception:
        pass
    try:
        env.sim.sim.forward()
    except Exception:
        pass
    try:
        import carb.settings
        settings = carb.settings.get_settings()
        key = "/rtx/post/aa/op"
        previous = settings.get(key)
        settings.set(key, 0)
        env.render()
        if previous is not None:
            settings.set(key, previous)
    except Exception:
        pass


def save_scene_picture(env, task):
    """Write the head-camera frame for the scene report. Materials stay as authored."""
    report("scene_picture_begin", task=task)
    try:
        import numpy as np
        from PIL import Image
        for _ in range(4):
            env.render()
        obs = env.obs_manager.get_obs(env_idx_list=[0])[0]
        from robodojo_vr.side_view import observation_views
        reader = getattr(env, "_vr_side_read", None)
        left = right = None
        if reader is not None:
            try:
                left, right = reader()
            except Exception:
                left = right = None
        image = observation_views(obs, from_left=left, from_right=right)
        if image is None:
            report("scene_picture_missing", task=task)
            return
        image = np.asarray(image)
        if image.ndim == 3 and image.shape[-1] == 4:
            image = image[:, :, :3]
        if image.dtype != np.uint8:
            peak = float(np.max(image)) if image.size else 0.0
            if peak <= 1.0:
                image = image * 255.0
            image = np.clip(image, 0, 255).astype(np.uint8)
        folder = Path("/output/scene-report")
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(folder / f"{task}.png")
        report("scene_picture", task=task, path=str(folder / f"{task}.png"))
    except Exception as exc:
        report("scene_picture_failed", task=task, reason=f"{type(exc).__name__}: {exc}")


def hold_timeline(timeline):
    """Keep redraws on the last physics sample.

    Each refresh asks Isaac for a simulation time at the player frame. If the
    player clock has walked past the stored samples, every frame prints
    "No adjacent samples" and the lighting history resets, so the picture
    stays gray. Pausing is not enough: app updates still advance the clock
    unless auto-update is off. Rewinding the clock every frame does the same
    damage, so this only freezes it.
    """
    try:
        timeline.set_auto_update(False)
    except Exception:
        pass
    timeline.pause()


def configure_recording_video(env, recorder, no_record):
    """Select exactly one video path: async worker or the main observation path."""
    env.datagen_skip_video = bool(no_record) or recorder.worker is not None or not recorder.save_videos


def main():
    if args.benchmark and args.purpose != "diagnostic":
        raise ValueError("Benchmark output must be diagnostic")
    config = json.loads(args.vr_config.read_text())
    if args.render_profile:
        config["render_profile"] = args.render_profile
    if config["version"] != 1 or config["control_hz"] != 25:
        raise ValueError("v1 simulation control/recording uses the official 25 Hz clock")
    import torch
    torch.set_num_threads(int(config.get("torch_cpu_threads",1)))
    torch.set_num_interop_threads(int(config.get("torch_cpu_threads",1)))
    import gc
    gc.disable()

    def rss_mb():
        """RSS is the only way to tell a leak from a one-off preparation peak."""
        try:
            with open("/proc/self/status") as handle:
                for line in handle:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) / 1024.0
        except OSError:
            pass
        return None

    stop = [False]
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.__setitem__(0, True))
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    probe = RuntimeProbe(args.output / "diagnostics" if args.diagnostics else None)
    os.chdir(args.output)
    app, env, server, recorder = None, None, None, None
    session = None
    stats = {"steps": 0, "latency_ms": [], "stage_ms": {}, "active_wall_s": 0.0, "processing_s": 0.0,
             "simulation_s": 0.0, "pauses": 0, "source": None,
             "rss_start_mb": rss_mb(), "rss_peak_mb": None, "rss_end_mb": None}
    exit_code, exit_reason = 0, "operator_exit"
    running_since = None

    def close_active():
        nonlocal running_since
        if running_since is not None:
            stats["active_wall_s"] += time.monotonic() - running_since
            running_since = None
    try:
        report("app_start", task=args.task, seed=args.seed, headless=args.headless,
               recording_enabled=not args.no_record, diagnostics=args.diagnostics)
        with probe.span("app.launch", critical=True, timeout_s=180):
            app = AppLauncher(args).app
        if config.get("disable_kit_rate_limit"):
            import carb.settings
            settings = carb.settings.get_settings()
            # Kit's present and rendering loops default to 60 Hz and vsync.
            # Each physics substep waits on that clock, so a 10-substep action
            # cannot return in under ~160 ms. RenderCfg rejects these keys.
            pacing = ("/app/vsync", "/app/runLoops/main/rateLimitEnabled",
                      "/app/runLoops/present/rateLimitEnabled",
                      "/app/runLoops/rendering_0/rateLimitEnabled",
                      "/app/runLoops/rendering_1/rateLimitEnabled")
            before = {key: settings.get(key) for key in pacing}
            for key in pacing:
                settings.set_bool(key, False)
            # One worker per performance core. Auto-detect on this kernel parks
            # PhysX on a single slow thread, and each of the 10 substeps then
            # costs about 10 ms.
            threads_before = settings.get("/physics/numThreads")
            settings.set_int("/physics/numThreads", 8)
            report("frame_pacing", before=before, after={key: settings.get(key) for key in pacing},
                   physx_threads_before=threads_before, physx_threads=settings.get("/physics/numThreads"))
        for name in tuple(sys.modules):
            if name == "utils" or name.startswith("utils."):
                del sys.modules[name]
        repo = args.repo.resolve()
        spec = importlib.util.spec_from_file_location("utils", repo / "utils/__init__.py",
                                                     submodule_search_locations=[str(repo / "utils")])
        module = importlib.util.module_from_spec(spec)
        sys.modules["utils"] = module
        spec.loader.exec_module(module)
        import numpy as np
        import omni.timeline
        from omegaconf import OmegaConf
        from utils.load_file import load_yaml
        from utils.pipeline_utils import process_config, process_randomization
        from src.eval_client.eval_env import create_eval_env
        from robodojo_vr.controller import X5Controller
        from robodojo_vr.recording import TeleopRecorder, durable_json
        from robodojo_vr.process_server import ProcessInputServer as InputServer
        from robodojo_vr.session import Session, pause_keeps_grasp
        from robodojo_vr.catalog import (
            SceneCatalog, bind_running_task, collection_step_limit, live_grade,
            merge_object_config, refresh_task_checks)
        from robodojo_vr.preview_view import observation_views
        from task.RoboDojo.task_registry import load_task_class

        create_eval_env = probe.wrap("environment.create", create_eval_env, critical=True, timeout_s=180)

        def attach_probes(env, recorder):
            for name, timeout in (("reset", 180), ("close", 60), ("render", 30),
                                  ("get_obs_batch", 30), ("take_action", 30)):
                setattr(env, name, probe.wrap("environment." + name, getattr(env, name),
                                             critical=name in ("reset", "close"), timeout_s=timeout))
            env.obs_manager.get_obs = probe.wrap("camera.readback", env.obs_manager.get_obs)
            env._stream_vision = probe.wrap("video.append", env._stream_vision)
            for name in ("save", "discard", "drain", "close_worker"):
                setattr(recorder, name, probe.wrap("recorder." + name, getattr(recorder, name),
                                                  critical=True, timeout_s=120 if name == "save" else 30))
            if recorder.worker is not None:
                recorder.worker.consume = probe.wrap("recorder.encode_video", recorder.worker.consume)

        continuous_preview = args.no_record and args.benchmark and args.purpose == "diagnostic"

        layouts = [int(x) for x in args.layouts.split(",")]
        layout_index, layout = 0, layouts[0]
        ev = load_yaml(str(repo / "env_cfg/arx_x5_xbrain_smoke.yml"))
        catalog = SceneCatalog(repo, ev["config_name"], load_yaml(str(repo / "task/RoboDojo/config/_task.yml")))
        reference_task = args.task
        ev.update(task_name=args.task, num_envs=1, device_id=int(args.device.split(":")[-1]),
                  eval_batch=False, policy_name="capture", additional_info="vr-dev", seed=args.seed,
                  physx_monitor_enabled=False,
                  # The VR runner owns TeleopRecorder. Keep the action source
                  # available for EvalEnv reset, but do not create a second recorder.
                  datagen={"enabled": True, "external_recorder": True, "action_source": "hold", "out_dir": str(args.output),
                           "save_videos": not args.no_record, "min_frames": config["min_frames"],
                           "recording_mode": config["recording_mode"], "recording_queue_frames": config["recording_queue_frames"]})
        cfg = OmegaConf.create({
            "sim": load_yaml(str(repo / "env_cfg/sim" / f"{ev['config']['sim']}.yml")),
            "scene": load_yaml(str(repo / "env_cfg/scene/default.yml")),
            "robot": load_yaml(str(repo / "env_cfg/robot/dual_x5.yml")),
            "camera": load_yaml(str(repo / "env_cfg/camera/camera_config.yml")),
            "task_env": load_yaml(str(repo / "task/RoboDojo/config" / f"{args.task}.yml")),
            "eval_cfg": ev, "deploy_cfg": {"policy_name": "capture", "port": 0}})
        cfg = process_randomization(cfg)
        cfg, _ = process_config(cfg, task_name=args.task)
        cfg.camera.default_frequency = 25
        cfg.sim.seed = [0]
        cfg.sim.scene.num_envs = 1
        cfg.sim.device = config.get("sim_device", "cpu")
        if config.get("render_profile", "quality") != "quality":
            cfg.sim.render = {"rendering_mode": config["render_profile"], "enable_translucency": None,
                              "enable_reflections": None, "enable_global_illumination": None,
                              "antialiasing_mode": None, "dlss_mode": None}
        if config.get("antialiasing_mode") is not None:
            if "render" not in cfg.sim:
                cfg.sim.render = {}
            cfg.sim.render.antialiasing_mode = config["antialiasing_mode"]
            cfg.sim.render.dlss_mode = config.get("dlss_mode", 2)
        cfg.sim.use_fabric = bool(config.get("use_fabric", False))
        if "physx" not in cfg.sim or cfg.sim.physx is None:
            cfg.sim.physx = {}
        cfg.sim.physx.enable_ccd = bool(config.get("enable_ccd", True))
        if config.get("disable_kit_rate_limit"):
            # Only this key is accepted by RenderCfg. The present and rendering
            # loops are uncapped through Kit launch arguments in scripts/dev.py.
            cfg.sim.frequency_settings = {"/app/runLoops/main/rateLimitEnabled": False}
        for robot in cfg.robot.robots:
            robot.need_planner = True
        from robodojo_vr.render_sync import configure as configure_render_sync, install as install_render_sync
        if str(cfg.sim.device).startswith("cuda"):
            report("render_sync_settings", **configure_render_sync())
        env = create_eval_env(cfg, app)
        from robodojo_vr.fast_settle import install as install_fast_settle
        install_fast_settle(env)
        env.scene_manager.reuse_hidden_objects = False
        env.vr_collection_settle = False
        timeline = omni.timeline.get_timeline_interface()
        session = Session()
        server = InputServer(session.episode_id, port=args.listen_port)

        def scene_key():
            # SeedManager records the actual sorted layout file selected by reset.
            file = env.seed_manager.seed_info[layout]["scene_layout"]
            path = Path(file).resolve()
            return {"logical_task": args.task.removesuffix("_random"), "config_task": args.task,
                    "variant": "random" if args.task.endswith("_random") else "base",
                    "seed_dir": args.seed, "layout_id": layout,
                    "layout_path": str(path), "layout_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

        recorder = TeleopRecorder(ev["datagen"], env, str(args.output), {}, config, args.purpose)
        env.datagen = recorder if not args.no_record else None
        configure_recording_video(env, recorder, args.no_record)
        controller = None
        from robodojo_vr.gpu_compat import install as install_gpu_compat
        install_gpu_compat(env, can_cache=lambda: session.phase == "running")
        from robodojo_vr.cameras import install as install_cameras
        preview_resolution = config.get("preview_resolution") if args.no_record else None
        install_cameras(env, combined=bool(config.get("combine_camera_render_products", False)), resolution=preview_resolution)
        from robodojo_vr.observations import install as install_observations
        install_observations(env)
        attach_probes(env, recorder)
        prepared = False

        def close_environment():
            # Suppress IsaacLab's STOP callback during explicit teardown.
            env.sim.sim._disable_app_control_on_stop_handle = True
            recorder.close_worker()
            if controller is not None:
                controller.close()
            env.robot_manager.ik_solver.clear()
            env.robot_manager.planner.clear()
            env.close()

        def prepare_episode():
            nonlocal controller, env, recorder, prepared
            timeline.play()
            try:
                from robodojo_vr.render_sync import enable_render_fabric
                try:
                    env._vr_fabric = enable_render_fabric()
                except Exception as exc:
                    report("render_fabric_unavailable", reason="%s: %s" % (type(exc).__name__, exc))
                env.reset(seed=[layout])
                report("render_sync", **install_render_sync(env))
                import carb.settings
                render_settings = carb.settings.get_settings()
                if config.get("rtx_denoiser") is False:
                    render_settings.set_bool("/rtx-transient/dldenoiser/enabled", False)
                if config.get("sampled_lighting") is False:
                    render_settings.set_bool("/rtx/directLighting/sampledLighting/enabled", False)
                report("render_quality", profile=config.get("render_profile"),
                       antialiasing_mode=config.get("antialiasing_mode"),
                       preview_resolution=preview_resolution,
                       recording_enabled=not args.no_record,
                       settings={key: render_settings.get(key) for key in (
                           "/rtx-transient/dldenoiser/enabled", "/rtx/post/aa/op",
                           "/rtx/post/dlss/execMode", "/rtx/directLighting/sampledLighting/enabled")})
                # Match run_eval's task-specific setup, including support-arm hooks.
                refresh_task_checks(env)
                _name, task_cls = load_task_class(args.task)
                env.step_lim = collection_step_limit(
                    task_cls, benchmark=args.benchmark, recording=not args.no_record,
                    max_frames=config.get("max_recording_frames", 3000))
                if not args.no_record:
                    from robodojo_vr.preview import install_operator_horizon

                    def collection_success():
                        session.official_success = True
                        recorder.event("task_success_continue", continues=True)
                        report("task_success_continue", episode_id=session.episode_id, continues=True)

                    def collection_failure():
                        recorder.event("task_failure_continue", continues=True)
                        report("task_failure_continue", episode_id=session.episode_id, continues=True)
                    install_operator_horizon(env, collection_success, collection_failure)
                    report("collection_horizon", step_lim=env.step_lim,
                           max_frames=int(config.get("max_recording_frames", 3000)))
                if continuous_preview:
                    from robodojo_vr.preview import install as install_preview
                    def preview_success():
                        session.official_success = True
                        recorder.event("preview_task_success", continues=True)
                        report("preview_task_success", episode_id=session.episode_id,
                               success=True, continues=True, recording_enabled=False)
                    install_preview(env, preview_success)
                with probe.span("controller.initialize", critical=True, timeout_s=120):
                    controller = X5Controller(env, config)
                    calibration = controller.verify_roundtrip()
                controller.action = probe.wrap("controller.action", controller.action)
                controller.close = probe.wrap("controller.close", controller.close, critical=True)
                key = scene_key()
                recorder.scene_key = key
                recorder.episode_id = session.episode_id
                recorder.event("episode_ready", scene_key=key, calibration=calibration)
                report("ik_calibration", episode_id=session.episode_id, **calibration)
                env.sim.sim._disable_app_control_on_stop_handle = True
                if prepared:
                    if config.get("optimized_control"):
                        from robodojo_vr.fast_control import install
                        install(env)
                    install_instruments()
                prepared = True
                # Freeze the player clock, then write a physics sample on that
                # frame. Later redraws stay there instead of walking past it.
                hold_timeline(timeline)
                timeline.play()
                env.sim.sim.step(render=False)
            finally:
                hold_timeline(timeline)

        prepare_episode()
        gc.collect()
        from robodojo_vr.gripper_hold import install as install_gripper_hold
        report("gripper_hold", **install_gripper_hold(env))
        if config.get("optimized_control"):
            from robodojo_vr.fast_control import install
            install(env)
        server.start()
        profile = {}
        def instrument(obj, attribute, name):
            original = getattr(obj, attribute)
            def measured(*a, **kw):
                start = time.monotonic_ns()
                active = session.phase == "running"
                try:
                    return original(*a, **kw)
                finally:
                    if active:
                        entry = profile.setdefault(name, {"calls": 0, "total_ms": 0.0})
                        entry["calls"] += 1
                        entry["total_ms"] += (time.monotonic_ns() - start) / 1e6
            setattr(obj, attribute, measured)
        def install_instruments():
            for obj, attribute, name in [(env, "render", "render"), (env, "sim_step", "physics_step"),
                                        (env.robot_manager, "control_robot", "control_robot"),
                                        (env.obs_manager, "get_obs", "observation_readback"),
                                        (recorder, "capture_batch", "jpeg_capture"),
                                        (env, "_stream_vision", "video_append")]:
                instrument(obj, attribute, name)
        install_instruments()
        pressed = []
        subscription, input_interface = None, None
        try:
            import carb.input
            import omni.appwindow
            input_interface = carb.input.acquire_input_interface()
            keyboard = omni.appwindow.get_default_app_window().get_keyboard()
            keys = {getattr(carb.input.KeyboardInput, key): value
                    for key, value in {"SPACE": "record_start", "P": "pause", "S": "record_end", "D": "discard",
                                       "R": "reset", "N": "next", "ESCAPE": "quit"}.items()}
            def on_key(event):
                if event.type == carb.input.KeyboardEventType.KEY_PRESS and event.input in keys:
                    pressed.append({"command": keys[event.input]})
                return True
            subscription = input_interface.subscribe_to_keyboard_events(keyboard, on_key)
        except Exception as exc:
            report("keyboard_unavailable", reason=str(exc))

        labels = {}
        head_labels = {}
        ui_hooks = {"refresh": lambda: None}
        image_provider = None
        display_rgba = [None]
        last_display = [0.0]
        display_hz = config["control_hz"] if args.no_record else config.get("display_hz", 10)
        side_views = {"read": None, "window": None, "image": None}
        view_state = {"ok": False, "valid": False, "camera": None}
        from robodojo_vr.viewport import picture_checksum, write_view_png

        def refresh_view():
            if args.headless:
                return
            from robodojo_vr.viewport import refresh_operator_view
            try:
                result = refresh_operator_view(config.get("viewport_resolution"))
            except Exception as exc:
                result = {"ok": False, "valid": False, "reason": "%s: %s" % (type(exc).__name__, exc)}
            view_state.clear()
            view_state.update(result)
            report("viewport_rebind", **{key: result.get(key) for key in ("ok", "camera", "reason")})
        def display_observation(observation):
            now = time.monotonic()
            if image_provider is None or not (args.no_record or now - last_display[0] >= 1 / display_hz):
                return
            started = time.monotonic_ns()
            blank = np.zeros((4, 4, 3), dtype=np.uint8)
            from_left, from_right = blank, blank
            reader = side_views["read"]
            read_started = time.monotonic_ns()
            if reader is not None:
                try:
                    from_left, from_right = reader()
                except Exception as exc:
                    if not side_views.get("read_error"):
                        side_views["read_error"] = str(exc)
                        report("side_view_failed", reason=str(exc))
            if session.phase == "running":
                read_entry = profile.setdefault("side_read", {"calls": 0, "total_ms": 0.0})
                read_entry["calls"] += 1
                read_entry["total_ms"] += (time.monotonic_ns() - read_started) / 1e6
            rgb = observation_views(observation, from_left=from_left, from_right=from_right)
            rgba = display_rgba[0]
            if rgba is None or rgba.shape != (*rgb.shape[:2], 4):
                rgba = np.empty((*rgb.shape[:2], 4), dtype=np.uint8)
                rgba[:, :, 3] = 255
                display_rgba[0] = rgba
            rgba[:, :, :3] = rgb[:, :, :3]
            image_provider.set_data_array(rgba.reshape(-1), [rgb.shape[1], rgb.shape[0]])
            last_display[0] = now
            if session.phase == "running":
                entry = profile.setdefault("gui_image", {"calls": 0, "total_ms": 0.0})
                entry["calls"] += 1
                entry["total_ms"] += (time.monotonic_ns() - started) / 1e6
        if not args.headless:
            try:
                import omni.ui as ui

                from PIL import Image, ImageDraw, ImageFont

                cjk_path = "/opt/robodojo-vr/fonts/collector-sc.ttf"
                latin_path = "/opt/robodojo-vr/fonts/OpenSans-SemiBold.ttf"
                plates = []
                ui_hooks["plates"] = plates
                canvas = (30, 30, 32, 255)
                tones = {
                    "wait": (214, 170, 78, 255),
                    "live": (78, 186, 122, 255),
                    "pause": (168, 168, 172, 255),
                    "save": (96, 156, 224, 255),
                    "done": (126, 196, 150, 255),
                    "bad": (214, 112, 104, 255),
                }

                class TextPlate:
                    """Draw text with real fonts. Kit's UI font cannot show Chinese."""

                    def __init__(self, text, width, height, size=16, fill=(232, 232, 232, 255),
                                 bg=canvas, radius=0, action=None, center=False, tone=None, top=False):
                        self.width = int(width)
                        self.height = int(height)
                        self.fill = fill
                        self.bg = bg
                        self.radius = radius
                        self.center = center
                        self.top = top
                        self._tone = tone
                        self._action = action
                        self._line = size + 6
                        self._cjk = ImageFont.truetype(cjk_path, size)
                        self._latin = ImageFont.truetype(latin_path, size)
                        self._pixels = None
                        self.provider = ui.ByteImageProvider()
                        kwargs = {
                            "width": self.width,
                            "height": self.height,
                            "fill_policy": ui.IwpFillPolicy.IWP_STRETCH,
                        }
                        if action is not None:
                            kwargs["mouse_pressed_fn"] = self._pressed(action)
                        self.image = ui.ImageWithProvider(self.provider, **kwargs)
                        plates.append(self)
                        self.text = text

                    def show(self, text, tone=None):
                        if tone is not None:
                            self._tone = tone
                        self.text = text

                    def _font_for(self, char):
                        return self._latin if ord(char) < 128 else self._cjk

                    def _width_of(self, text):
                        return sum(self._font_for(char).getlength(char) for char in text)

                    def _pressed(self, _action):
                        def handler(_x, _y, button, _modifier):
                            if button == 0 and self._action is not None:
                                self._action()
                        return handler

                    def retarget(self, text, action, bg):
                        self._action = action
                        if getattr(self, "_text", None) == str(text) and self.bg == bg:
                            return
                        self.bg = bg
                        self.text = text

                    def _draw(self, draw, origin, text):
                        x, y = origin
                        for char in text:
                            font = self._font_for(char)
                            draw.text((x, y), char, font=font, fill=self.fill)
                            x += font.getlength(char)

                    @property
                    def text(self):
                        return self._text

                    @text.setter
                    def text(self, value):
                        new = "" if value is None else str(value)
                        signature = (new, self.fill, self.bg, self._tone, self.radius)
                        if signature == getattr(self, "_drawn", None):
                            self._text = new
                            return
                        self._text = new
                        image = Image.new("RGBA", (self.width, self.height), canvas if self.radius else self.bg)
                        draw = ImageDraw.Draw(image)
                        if self.radius:
                            draw.rounded_rectangle(
                                (0, 0, self.width - 1, self.height - 1), radius=self.radius, fill=self.bg)
                        indent = 4
                        if self._tone and not self.center:
                            dot = tones.get(self._tone, (180, 180, 180, 255))
                            cy = self.height / 2
                            draw.ellipse((2, cy - 4, 10, cy + 4), fill=dot)
                            indent = 20
                        lines, current = [], ""
                        limit = self.width - indent - 8
                        for paragraph in self._text.split("\n"):
                            current = ""
                            for char in paragraph:
                                trial = current + char
                                if self._width_of(trial) > limit and current:
                                    lines.append(current)
                                    current = char
                                else:
                                    current = trial
                            lines.append(current)
                        line_h = self._line
                        max_lines = max(1, (self.height - 4) // line_h)
                        if len(lines) > max_lines:
                            lines = lines[:max_lines]
                            last = lines[-1]
                            while last and self._width_of(last + "…") > limit:
                                last = last[:-1]
                            lines[-1] = (last + "…") if last else "…"
                        block_h = line_h * max(1, len(lines))
                        y = 2 if self.top else max(0, (self.height - block_h) / 2)
                        for line in lines:
                            line_w = self._width_of(line)
                            x = max(indent, (self.width - line_w) / 2) if self.center else indent
                            self._draw(draw, (x, y), line)
                            y += line_h
                        self._pixels = np.ascontiguousarray(image, dtype=np.uint8)
                        self.provider.set_data_array(self._pixels.reshape(-1), [self.width, self.height])
                        self._drawn = (self._text, self.fill, self.bg, self._tone, self.radius)

                def run(command):
                    return lambda command=command: pressed.append({"command": command})

                float_flags = ui.WINDOW_FLAGS_NO_DOCKING | ui.WINDOW_FLAGS_NO_SAVED_SETTINGS
                panel = ui.Window(
                    "RoboDojo VR", width=420, height=670, flags=float_flags,
                    raster_policy=ui.RasterPolicy.NEVER, position_x=24, position_y=48,
                    padding_x=16, padding_y=14,
                )
                quiet = (154, 154, 158, 255)
                ink = (236, 236, 238, 255)
                with panel.frame:
                    with ui.ZStack():
                        ui.Rectangle(style={"background_color": 0xFF201E1E})
                        with ui.VStack(spacing=2):
                            labels["state"] = TextPlate("等待开始", 388, 36, size=20, fill=(255, 255, 255, 255), tone="wait")
                            labels["instruction"] = TextPlate(
                                str(env.obs_manager.instruction[0]), 388, 92, size=15, fill=ink, top=True)
                            labels["task"] = TextPlate(f"{args.task}    {args.seed} / {layout}", 388, 22, size=14, fill=ink)
                            labels["grade"] = TextPlate("得分 0    未成功", 388, 22, size=14, fill=(214, 170, 78, 255))
                            labels["source"] = TextPlate("未连接    0 帧    已存 0", 388, 20, size=13, fill=quiet)
                            labels["hands"] = TextPlate("左 0.00     右 0.00", 388, 20, size=13, fill=quiet)
                            labels["result"] = TextPlate("", 388, 40, size=13, fill=(196, 164, 140, 255), top=True)
                            ui.Spacer(height=12)
                            labels["record"] = TextPlate(
                                "开始录制", 388, 44, size=17, fill=(255, 255, 255, 255),
                                bg=(36, 122, 84, 255), radius=8, center=True, action=run("record_start"))
                            ui.Spacer(height=6)
                            with ui.HStack(height=36, spacing=8):
                                if not args.no_record:
                                    TextPlate("保存", 190, 36, size=15, fill=(255, 255, 255, 255),
                                              bg=(42, 96, 168, 255), radius=8, center=True, action=run("record_end"))
                                TextPlate("丢弃", 190 if not args.no_record else 388, 36, size=15,
                                          fill=(255, 255, 255, 255), bg=(150, 70, 66, 255), radius=8, center=True,
                                          action=run("discard"))
                            ui.Spacer(height=16)
                            TextPlate("场景", 388, 18, size=13, fill=quiet)
                            scene_frame = ui.Frame(height=156)
                    choice = {"task": args.task, "seed": args.seed, "layout": layout}
                    rebuilding = [0]

                    def push_select():
                        task_name, seed_value, layout_id = choice["task"], int(choice["seed"]), int(choice["layout"])
                        if (task_name, seed_value, layout_id) == (args.task, int(args.seed), int(layout)):
                            return
                        pressed.append({"command": "select", "task": task_name,
                                        "seed": seed_value, "layout": layout_id})

                    def build_scene_controls():
                        rebuilding[0] += 1
                        try:
                            tasks = catalog.switchable_tasks(args.task) or [args.task]
                            if choice["task"] not in tasks:
                                tasks = [choice["task"], *tasks]
                            seeds = catalog.seeds(choice["task"]) or [args.seed]
                            if int(choice["seed"]) not in seeds:
                                seeds = [int(choice["seed"]), *seeds]
                            layouts_now = catalog.layouts(choice["task"], choice["seed"]) or [layout]
                            if int(choice["layout"]) not in layouts_now:
                                layouts_now = [int(choice["layout"]), *layouts_now]

                            def selected(combo, values):
                                index = combo.model.get_item_value_model().as_int
                                return values[max(0, min(index, len(values) - 1))]

                            with ui.VStack(spacing=8):
                                with ui.HStack(height=30, spacing=8):
                                    TextPlate("任务", 44, 30, size=14, fill=(154, 154, 158, 255))
                                    task_combo = ui.ComboBox(tasks.index(choice["task"]), *[str(item) for item in tasks])
                                with ui.HStack(height=30, spacing=8):
                                    TextPlate("种子", 44, 30, size=14, fill=(154, 154, 158, 255))
                                    seed_combo = ui.ComboBox(seeds.index(int(choice["seed"])), *[str(item) for item in seeds])
                                    TextPlate("布局", 44, 30, size=14, fill=(154, 154, 158, 255))
                                    layout_combo = ui.ComboBox(layouts_now.index(int(choice["layout"])),
                                                               *[str(item) for item in layouts_now])

                                def on_task(_model, _item):
                                    if rebuilding[0]:
                                        return
                                    picked = selected(task_combo, tasks)
                                    if picked == choice["task"]:
                                        return
                                    choice["task"] = picked
                                    choice["seed"] = (catalog.seeds(picked) or [choice["seed"]])[0]
                                    choice["layout"] = (catalog.layouts(picked, choice["seed"]) or [0])[0]
                                    rebuilding[0] += 1
                                    try:
                                        scene_frame.rebuild()
                                    finally:
                                        rebuilding[0] -= 1
                                    push_select()

                                def on_seed(_model, _item):
                                    if rebuilding[0]:
                                        return
                                    picked = int(selected(seed_combo, seeds))
                                    if picked == int(choice["seed"]):
                                        return
                                    choice["seed"] = picked
                                    choice["layout"] = (catalog.layouts(choice["task"], picked) or [0])[0]
                                    rebuilding[0] += 1
                                    try:
                                        scene_frame.rebuild()
                                    finally:
                                        rebuilding[0] -= 1
                                    push_select()

                                def on_layout(_model, _item):
                                    if rebuilding[0]:
                                        return
                                    picked = int(selected(layout_combo, layouts_now))
                                    if picked == int(choice["layout"]):
                                        return
                                    choice["layout"] = picked
                                    push_select()

                                task_combo.model.add_item_changed_fn(on_task)
                                seed_combo.model.add_item_changed_fn(on_seed)
                                layout_combo.model.add_item_changed_fn(on_layout)
                                with ui.HStack(height=34, spacing=8):
                                    TextPlate("下一布局", 160, 34, size=14, fill=(236, 236, 238, 255),
                                              bg=(48, 48, 52, 255), radius=8, center=True, action=run("next"))
                                    TextPlate("重置", 124, 34, size=14, fill=(236, 236, 238, 255),
                                              bg=(48, 48, 52, 255), radius=8, center=True, action=run("reset"))
                                TextPlate("左摇杆复位左臂，右摇杆复位右臂，物体不动", 388, 28, size=13,
                                          fill=(214, 170, 78, 255), center=True)
                        finally:
                            rebuilding[0] -= 1

                    def rebuild_scene_controls():
                        rebuilding[0] += 1
                        try:
                            choice["task"], choice["seed"], choice["layout"] = args.task, args.seed, layout
                            scene_frame.set_build_fn(build_scene_controls)
                            scene_frame.rebuild()
                        finally:
                            rebuilding[0] -= 1

                    try:
                        scene_frame.set_build_fn(build_scene_controls)
                        rebuild_scene_controls()
                        ui_hooks["refresh"] = rebuild_scene_controls
                    except Exception as exc:
                        report("scene_selector_unavailable", reason=str(exc))
                if config.get("display_recording_camera", False):
                    from robodojo_vr.side_view import camera_window_box
                    cam_x, cam_y, cam_w, cam_h, pic_w, pic_h = camera_window_box()
                    image_provider = ui.ByteImageProvider()
                    camera_flags = float_flags | getattr(ui, "WINDOW_FLAGS_NO_RESIZE", 0)
                    camera_panel = ui.Window(
                        "RoboDojo Cameras", width=cam_w, height=cam_h, flags=camera_flags,
                        raster_policy=ui.RasterPolicy.NEVER,
                        position_x=cam_x, position_y=cam_y, padding_x=4, padding_y=4,
                    )
                    try:
                        camera_panel.auto_resize = False
                    except Exception:
                        pass
                    with camera_panel.frame:
                        # The provider is still filled with the 1280x720 buffer.
                        # Stretch only changes how many screen pixels show it.
                        side_views["image"] = ui.ImageWithProvider(
                            image_provider, width=pic_w, height=pic_h,
                            fill_policy=ui.IwpFillPolicy.IWP_STRETCH)
                    side_views["window"] = camera_panel
                    report("camera_window", window=[cam_w, cam_h], picture=[pic_w, pic_h])
                # lock=True keeps each window at the size chosen here. The camera
                # window fills the display; the uploaded frame stays 1280x720.
                floaters = []
                if config.get("display_recording_camera", False):
                    from robodojo_vr.side_view import camera_window_box
                    cam_x, cam_y, cam_w, cam_h, _pic_w, _pic_h = camera_window_box()
                    floaters.append((camera_panel, cam_x, cam_y, cam_w, cam_h, True))
                floaters.append((panel, 16, 48, 420, 580, True))

                def float_windows(_event, remaining=[90]):
                    remaining[0] -= 1
                    if remaining[0] == 89:
                        for window, _x, _y, _width, _height, _lock in floaters:
                            try:
                                window.detachable = True
                                moved = window.move_to_new_os_window()
                                report("window_os", title=str(window.title), moved=bool(moved), docked=bool(window.docked))
                            except Exception as exc:
                                report("window_os_failed", title=str(getattr(window, "title", "")), reason=str(exc))
                        for plate in plates:
                            plate.text = plate.text
                    for window, x, y, width, height, lock in floaters:
                        try:
                            if window.docked:
                                window.undock()
                            window.visible = True
                            if lock or remaining[0] == 89:
                                window.position_x, window.position_y = x, y
                                window.width, window.height = width, height
                        except Exception as exc:
                            report("window_float_failed", reason=str(exc))
                    if remaining[0] <= 0 and ui_hooks.get("float_windows") is not None:
                        ui_hooks["float_windows"].unsubscribe()
                        ui_hooks["float_windows"] = None

                import omni.kit.app
                ui_hooks["float_windows"] = (
                    omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
                        float_windows, name="robodojo_float_windows"))
            except Exception as exc:
                labels = {}
                image_provider = None
                report("operator_panel_error", reason=str(exc))

        # Display the existing head camera without changing the recording cameras.
        if not args.headless:
            try:
                refresh_view()
                report("viewport_ready", camera=view_state.get("camera"),
                       valid=bool(view_state.get("valid")),
                       resolution=list(config.get("viewport_resolution") or []))
                if image_provider is not None:
                    try:
                        from robodojo_vr.side_view import SIDE_RESOLUTION, open_side_views
                        side_views["read"] = open_side_views(env)
                        env._vr_side_read = side_views["read"]
                        report("side_views_ready", resolution=list(SIDE_RESOLUTION),
                               frequency=getattr(side_views["read"], "frequency", None))
                    except Exception as exc:
                        report("side_views_unavailable", reason=f"{type(exc).__name__}: {exc}")
                    env.sim.sim.set_render_mode(env.sim.sim.RenderMode.FULL_RENDERING)
                    env.render()
                    initial = env.obs_manager.get_obs(env_idx_list=[0])[0]
                    display_observation(initial)
            except Exception as exc:
                report("viewport_camera_error", reason=str(exc))
        else:
            try:
                from robodojo_vr.side_view import SIDE_RESOLUTION, open_side_views
                env._vr_side_read = open_side_views(env)
                env.sim.sim.set_render_mode(env.sim.sim.RenderMode.FULL_RENDERING)
                report("side_views_ready", resolution=list(SIDE_RESOLUTION),
                       frequency=getattr(env._vr_side_read, "frequency", None))
            except Exception as exc:
                report("side_views_unavailable", reason=f"{type(exc).__name__}: {exc}")
        save_scene_picture(env, args.task)
        # Preparation allocates most of the steady-state memory. Measure the
        # leak baseline after the scene is ready, not from process start.
        stats["rss_baseline_mb"] = rss_mb()
        report("scene_ready", task=args.task, seed=args.seed, layout=layout,
               episode_id=session.episode_id, phase=session.phase, listen_port=server.port,
               instruction="Scene instruction is sampled when controls start",
               rss_baseline_mb=stats["rss_baseline_mb"])
        started, next_tick, next_report, next_ui = time.monotonic(), time.monotonic(), 0, 0
        last_fault = server.snapshot()[3]
        last_applied, last_input_key = None, None
        last_command_result = None
        last_episode_note = [""]
        last_diagnostic = {}
        terminal_observed = False
        period = 1 / config["control_hz"]

        def official_result():
            reward = float(np.asarray(env.reward_manager.get_reward(final_check=True)).reshape(-1)[0])
            success = reward > 1 - 1e-3
            score = 1.0 if success else 0.0
            if not success and hasattr(env, "get_score"):
                score = float(np.asarray(env.reward_manager.get_score()).reshape(-1)[0]) / 100
            if not np.isfinite(score):
                raise ValueError("Nonfinite official score")
            return success, score

        def terminal_frame():
            nonlocal terminal_observed
            if not terminal_observed and not args.no_record:
                env.get_obs_batch(env_idx_list=[0], last_frame=True)
            terminal_observed = True

        def scene_object_digest():
            """Sum of scene-object positions. A layout reset moves this; an arm return does not."""
            manager = env.scene_manager.layout_manager
            total = np.zeros(3)
            count = 0
            for kind in ("Rigid", "Articulation", "Garment"):
                try:
                    records = manager.get_layout_records(0, kind)
                except Exception:
                    continue
                for obj in records:
                    try:
                        pos, _rot = manager.get_instance_pose(env_idx=0, inst_name=obj["inst_name"])
                    except Exception:
                        continue
                    if pos is None:
                        continue
                    point = np.asarray(pos, dtype=float).reshape(-1)[:3]
                    if point.shape != (3,) or not np.isfinite(point).all():
                        continue
                    total += point
                    count += 1
            return {"count": count, "sum": [round(float(value), 5) for value in total]}

        def scene_object_poses():
            manager = env.scene_manager.layout_manager
            rows = []
            for kind in ("Rigid", "Articulation"):
                try:
                    records = manager.get_layout_records(0, kind)
                except Exception:
                    continue
                for obj in records:
                    try:
                        pos, _rot = manager.get_instance_pose(env_idx=0, inst_name=obj["inst_name"])
                    except Exception:
                        continue
                    if pos is None:
                        continue
                    point = np.asarray(pos, dtype=float).reshape(-1)[:3]
                    if point.shape != (3,) or not np.isfinite(point).all():
                        continue
                    rows.append({"kind": kind, "name": obj.get("inst_name"), "label": obj.get("label"),
                                 "pos": [round(float(value), 5) for value in point]})
            return rows

        def actual_state():
            try:
                values = {}
                for side in ("left", "right"):
                    q, grip, link, fingers = controller.actual(side)
                    values[side] = {"joint": q.tolist(), "grip": grip, "link6": link.tolist(), "fingers": fingers.tolist()}
                values["simulation_time_s"] = float(env.sim.sim.current_time)
                return values
            except Exception as exc:
                return {"error": f"{type(exc).__name__}: {exc}"}

        def recent_timing():
            active = stats["active_wall_s"] + (time.monotonic() - running_since if running_since is not None else 0)
            actions = stats.get("action_latency_ms", [])[-100:]
            frames = stats["latency_ms"][-100:]
            return {"wall_control_hz": stats["steps"] / active if active > 0 else 0,
                    "action_latency_p95_ms": float(np.percentile(actions,95)) if actions else None,
                    "frame_latency_p95_ms": float(np.percentile(frames,95)) if frames else None,
                    "stage_recent_mean_ms": {name:float(np.mean(rows[-100:])) for name,rows in stats["stage_ms"].items() if rows}}

        switch_pump = {"at": 0.0}

        def show_switch(fraction, label):
            fraction = max(0.0, min(1.0, float(fraction)))
            slots = 16
            filled = int(round(fraction * slots))
            bar = "#" * filled + "-" * (slots - filled)
            if labels.get("state") is not None:
                labels["state"].show("正在切换", "wait")
            if labels.get("result") is not None:
                labels["result"].fill = (214, 170, 78, 255)
                labels["result"].text = f"{label}  {bar}"
            now_ui = time.monotonic()
            if now_ui - switch_pump["at"] < 0.12:
                return
            switch_pump["at"] = now_ui
            try:
                import omni.kit.app
                omni.kit.app.get_app().update()
            except Exception:
                pass

        def show_grade():
            try:
                grade = live_grade(env, session.official_success)
            except Exception:
                grade = {"score": 0.0, "success": False}
            plate = labels.get("grade")
            if plate is None:
                return grade
            try:
                shown = int(grade["score"]) if abs(grade["score"] - round(grade["score"])) < 1e-6 else round(grade["score"], 1)
                text = f"得分 {shown}    {'成功' if grade['success'] else '未成功'}"
                fill = (120, 186, 140, 255) if grade["success"] else (214, 170, 78, 255)
                if plate.text == text and plate.fill == fill:
                    return grade
                plate.fill = fill
                plate.text = text
            except Exception:
                pass
            return grade

        def change_scene(task_name=None, seed_value=None, layout_id=None):
            nonlocal layout_index, layout, last_fault, terminal_observed, last_applied, last_diagnostic
            if session.phase == "ended":
                abandon_ended_episode()
            frames = len(recorder.episodes[0].states) if 0 in recorder.episodes else 0
            if frames and session.phase not in ("saved", "discarded"):
                raise ValueError("Save or discard this episode before changing task, seed, or layout")
            env.end_flag[0] = False
            env.take_action_cnt[0] = 0
            task_name = task_name or args.task
            seed_value = args.seed if seed_value is None else int(seed_value)
            if not catalog.compatible(task_name, reference_task):
                profile = catalog.profile(task_name)
                raise ValueError(
                    f"{task_name} needs scene {profile['scene_config']} and robot {profile['robot_config']}; "
                    "restart the simulator for that combination")
            available = catalog.layouts(task_name, seed_value)
            if not available:
                raise ValueError(f"No layouts for {task_name} seed {seed_value}")
            if layout_id is None:
                layout_id = layout if task_name == args.task and seed_value == args.seed and layout in available else available[0]
            layout_id = int(layout_id)
            if layout_id not in available:
                raise ValueError(f"Layout {layout_id} is not available for {task_name} seed {seed_value}; have {available}")
            _name, task_cls = load_task_class(task_name)
            scene_name = catalog.profile(task_name)["scene_config"]
            merged = OmegaConf.create(merge_object_config(
                load_yaml(str(repo / "task/RoboDojo/config" / f"{task_name}.yml")),
                load_yaml(str(repo / "env_cfg/scene" / f"{scene_name}.yml"))))
            bind_running_task(env, task_name, seed_value, layout_id, task_cls, merged,
                              collection_step_limit(
                                  task_cls, benchmark=args.benchmark, recording=not args.no_record,
                                  max_frames=config.get("max_recording_frames", 3000)))
            from robodojo_vr.preview import reset_operator_horizon
            reset_operator_horizon(env)
            task_changed = task_name != args.task
            if task_changed:
                env.scene_manager.rebuild_dynamic_objects = True
            args.task, args.seed = task_name, seed_value
            layouts[:] = available
            layout_index = available.index(layout_id)
            layout = layout_id
            session.new_episode()
            server.new_episode(session.episode_id)
            recorder.episode_id = session.episode_id
            pressed.clear()
            env.vr_switch_progress = lambda fraction: show_switch(fraction, "稳定物体")
            env.scene_manager.vr_spawn_progress = lambda count: show_switch(
                min(0.14, 0.03 + count * 0.004), "载入物体")
            show_switch(0.02, "准备场景")
            timeline.play()
            try:
                from robodojo_vr.layout_pose import assign_saved_poses, live_labeled_objects
                layout_data = None if task_changed else env.seed_manager.get_seed_scene_info(layout)
                live = None if layout_data is None else live_labeled_objects(env)
                posed = live is not None and assign_saved_poses(live, layout_data, env)
                if posed:
                    # Same objects, new saved poses. env.reset deletes the rigid
                    # prims and invalidates the physics view, so the arms die.
                    show_switch(0.3, "移动物体")
                    env.end_flag[0] = False
                    env.success[0] = True
                    env.take_action_cnt[0] = 0
                    env.env_seeds = [int(layout)]
                    env.scene_manager.update_env_seeds(env.env_seeds)
                    env.scene_manager.layout_manager.set_saved_layout(0, layout_data)
                    env.scene_manager.apply_saved_poses([0])
                    restore_arms_home(env)
                    for _ in range(8):
                        env.sim_step(render=False)
                    publish_teleport(env)
                    env.robot_manager.set_origin_endpose()
                    env.robot_manager.set_robot_init_state()
                    if hasattr(env, "reward_manager"):
                        env.reward_manager.reset()
                    if hasattr(env.obs_manager, "reset"):
                        env.obs_manager.reset()
                    report("layout_reposed", task=args.task, seed=args.seed, layout=layout)
                else:
                    if not task_changed:
                        from robodojo_vr.layout_pose import labeled_poses
                        wanted = labeled_poses(layout_data) if layout_data else None
                        report("layout_repose_unavailable", task=args.task, seed=args.seed, layout=layout,
                               live_labels=sorted(live) if live else None,
                               layout_labels=sorted(wanted) if wanted else None)
                    # Random layouts do not have one label per object, so the pose
                    # swap cannot run. Rebuilding those bodies while the tensor
                    # view is live deletes them and freezes teleop. Stop the view
                    # first, the same way a task change does.
                    env.scene_manager.rebuild_dynamic_objects = True
                    # A new object set needs the full settle. The short one
                    # reports a stable stack of bowls as unstable on other tasks.
                    env.vr_fast_settle = False
                    env.vr_collection_settle = False
                    try:
                        env.reset(seed=[layout])
                    finally:
                        env.vr_fast_settle = False
                refresh_task_checks(env)
                if hasattr(env.obs_manager, "initialize_instruction"):
                    env.obs_manager.initialize_instruction()
                restore_arms_home(env)
                from robodojo_vr.gripper_hold import write_open_grippers
                write_open_grippers(env)
                # Let the open stop reach PhysX before the picture is copied.
                # A paused copy right after the rebuild does not return.
                for _ in range(4):
                    env.sim_step(render=False)
                controller.reset()
                controller.capture_home()
                calibration = controller.verify_roundtrip()
                key = scene_key()
                recorder.scene_key = key
                recorder.event("episode_ready", scene_key=key, calibration=calibration)
                from robodojo_vr.gripper_hold import refresh as refresh_gripper_contact
                report("gripper_contact", **refresh_gripper_contact(env))
                report("scene_selected", task=args.task, seed=args.seed, layout=layout,
                       episode_id=session.episode_id)
                report("ik_calibration", episode_id=session.episode_id, **calibration)
                show_switch(0.98, "校准机械臂")
                refresh_view()
                hold_timeline(timeline)
                from robodojo_vr.render_sync import layout_switch_flushes
                if layout_switch_flushes(not posed):
                    # Same boxes, new poses. The paused redraws after this
                    # skip the Fabric copy, so flush once here or each box
                    # stays drawn at the previous layout as well.
                    env._vr_force_picture_flush = True
                    try:
                        publish_teleport(env)
                        if image_provider is not None:
                            env.render()
                            display_observation(env.obs_manager.get_obs(env_idx_list=[0])[0])
                    finally:
                        env._vr_force_picture_flush = False
                else:
                    # Do not force_update here. A present right after the rebuild
                    # does not return, and the switch stays on "正在切换".
                    # The jaws are already on the open stop; the first played
                    # frame copies that pose into the window.
                    env._vr_defer_fabric_flush = True
                    if image_provider is not None:
                        env.render()
                        display_observation(env.obs_manager.get_obs(env_idx_list=[0])[0])
            except Exception as exc:
                import traceback
                traceback.print_exc()
                session.phase, session.reason = "error", f"scene_reset_failed:{type(exc).__name__}:{exc}"
                raise
            finally:
                save_scene_picture(env, args.task)
                env.vr_switch_progress = None
                env.scene_manager.vr_spawn_progress = None
                pressed.clear()
                try:
                    server.drain_commands()
                except Exception:
                    pass
                hold_timeline(timeline)
            terminal_observed, last_applied = False, None
            last_diagnostic = {}
            last_fault = server.snapshot()[3]
            if labels.get("task") is not None:
                labels["task"].text = f"{args.task}    {args.seed} / {layout}"
            if labels.get("instruction") is not None:
                labels["instruction"].text = str(env.obs_manager.instruction[0])
            if labels.get("state") is not None:
                labels["state"].show("等待开始", "wait")
            if labels.get("result") is not None:
                labels["result"].fill = (150, 198, 168, 255)
                labels["result"].text = "切换完成，可以开始录制"
            last_episode_note[0] = "切换完成，可以开始录制"
            show_grade()
            try:
                ui_hooks["refresh"]()
            except Exception as exc:
                report("scene_selector_refresh_failed", reason=str(exc))

        def reset_layout_pose():
            """Put the current layout back to its start without deleting rigid prims.

            Rebuilding the prims invalidates the physics view, and the next robot
            read then exits the simulator.
            """
            nonlocal last_fault, terminal_observed, last_applied, last_diagnostic
            if session.phase == "ended":
                abandon_ended_episode()
            frames = len(recorder.episodes[0].states) if 0 in recorder.episodes else 0
            if frames and session.phase not in ("saved", "discarded"):
                raise ValueError("Save or discard this episode before changing task, seed, or layout")
            env.end_flag[0] = False
            env.take_action_cnt[0] = 0
            session.new_episode()
            server.new_episode(session.episode_id)
            recorder.episode_id = session.episode_id
            pressed.clear()
            show_switch(0.3, "重置布局")
            timeline.play()
            try:
                env.end_flag[0] = False
                env.success[0] = True
                env.take_action_cnt[0] = 0
                env.scene_manager.apply_saved_poses([0])
                restore_arms_home(env)
                for _ in range(4):
                    env.sim_step(render=False)
                publish_teleport(env)
                env.robot_manager.set_origin_endpose()
                env.robot_manager.set_robot_init_state()
                if hasattr(env, "reward_manager"):
                    env.reward_manager.reset()
                refresh_task_checks(env)
                from robodojo_vr.preview import reset_operator_horizon
                reset_operator_horizon(env)
                if hasattr(env.obs_manager, "reset"):
                    env.obs_manager.reset()
                if hasattr(env.obs_manager, "initialize_instruction"):
                    env.obs_manager.initialize_instruction()
                if not args.no_record:
                    instruction = str(env.obs_manager.instruction[0]) if env.obs_manager.instruction else ""
                    recorder.begin_episode(0, layout, instruction)
                controller.reset()
                controller.capture_home()
                refresh_view()
                # The session is still paused, so the normal present skips the
                # Fabric copy. Without this flush the joints read zero and the
                # window keeps the pose from before the reset.
                env._vr_force_picture_flush = True
                try:
                    if image_provider is not None:
                        env.render()
                        display_observation(env.obs_manager.get_obs(env_idx_list=[0])[0])
                finally:
                    env._vr_force_picture_flush = False
            finally:
                pressed.clear()
                try:
                    server.drain_commands()
                except Exception:
                    pass
                hold_timeline(timeline)
            terminal_observed, last_applied = False, None
            last_diagnostic = {}
            last_fault = server.snapshot()[3]
            if labels.get("task") is not None:
                labels["task"].text = f"{args.task}    {args.seed} / {layout}"
            if labels.get("instruction") is not None:
                labels["instruction"].text = str(env.obs_manager.instruction[0])
            if labels.get("state") is not None:
                labels["state"].show("等待开始", "wait")
            if labels.get("result") is not None:
                labels["result"].fill = (150, 198, 168, 255)
                labels["result"].text = "已重置，可以开始录制"
            last_episode_note[0] = "已重置，可以开始录制"
            show_grade()
            from robodojo_vr.gripper_hold import refresh as refresh_gripper_contact
            report("gripper_contact", **refresh_gripper_contact(env))
            report("layout_reset", task=args.task, seed=args.seed, layout=layout,
                   episode_id=session.episode_id)

        def abandon_ended_episode():
            """Drop a timed-out or failed take so reset and the next layout can run."""
            if session.phase != "ended":
                return
            if not args.no_record:
                try:
                    recorder.discard("reset_after_end")
                except Exception:
                    pass
            release_finished_episode()

        def release_finished_episode():
            """Drop the step-limit latch so the next layout or reset can run.

            The timeout sets ``end_flag``. Leaving it set makes the paused
            redraw call back into the finished episode and never return, so
            reset and the next layout appear to do nothing.
            """
            env.end_flag[0] = False
            env.success[0] = True
            env.take_action_cnt[0] = 0
            from robodojo_vr.preview import reset_operator_horizon
            reset_operator_horizon(env)
            session.new_episode()
            server.new_episode(session.episode_id)
            recorder.episode_id = session.episode_id
            if not args.no_record and 0 not in recorder.episodes:
                instruction = str(env.obs_manager.instruction[0]) if env.obs_manager.instruction else ""
                recorder.begin_episode(0, layout, instruction)

        def handle(name, message):
            nonlocal layout_index, layout, last_fault, terminal_observed, last_applied, running_since, last_diagnostic
            if name == "record_start":
                name = "resume"
            elif name == "record_end":
                name = "save"
            if message.get("episode_id", session.episode_id) != session.episode_id:
                # Save rotates the episode id before a second click is handled.
                # That click still names the episode that was just written.
                if name == "save" and session.already_saved(message.get("episode_id")):
                    return {"ok": True, "saved": True, "duplicate": True}
                raise ValueError("Old episode command")
            packet, connected, fault, counter = server.snapshot()
            if name == "toggle_pause":
                name = "pause" if session.phase == "running" else "resume"
            if name == "resume":
                if session.phase == "ended" or env.end_flag[0]:
                    raise ValueError("这一条已结束，请先丢弃或重置后再采集")
                if not args.no_record and len(recorder.raw_frames) >= config.get("max_recording_frames", 3000):
                    raise ValueError("Recording limit reached; save and reset before continuing")
                recorder.drain()
                # Reset and task switch mint a new episode and drop the last
                # frame. The headset bridge adopts that id on the next pose.
                # Failing immediately shows "Fresh valid input" next to grip 0.00.
                deadline = time.monotonic() + 0.8
                while True:
                    try:
                        session.resume(packet)
                        break
                    except ValueError as exc:
                        if "Fresh valid input" not in str(exc):
                            raise
                        if time.monotonic() >= deadline:
                            raise ValueError("手柄还在跟上这一条，请再按一次开始") from exc
                        time.sleep(0.02)
                        packet, connected, fault, counter = server.snapshot()
                fresh_episode = len(recorder.raw_frames) == 0
                controller.reset()
                if fresh_episode:
                    controller.capture_home()
                running_since = time.monotonic()
                last_fault = counter
                recorder.event("resume", input_identity=session.input_identity)
            elif name == "pause":
                close_active()
                session.pause("operator_paused")
                controller.reset()
                recorder.event("pause", reason=session.reason)
            elif name == "save":
                if args.no_record or session.phase in ("saved", "discarded"):
                    raise ValueError("No unresolved recording to save")
                session.pause("operator_finish")
                close_active()
                hold_timeline(timeline)
                controller.reset()
                terminal_frame()
                success, score = official_result()
                result = recorder.save(official_success=success, official_score=score,
                                       human_accept=message.get("human_accept", True),
                                       reason="official_success" if success else "operator_finish")
                # The committed episode already started a new empty one. Another
                # save click has no frames; it is not a failed write.
                if (not result.get("saved") and result.get("reason") == "empty_episode"
                        and session.saved_total and not recorder.raw_frames):
                    return {"ok": True, "saved": True, "duplicate": True}
                session.saved(result)
                if result.get("saved"):
                    release_finished_episode()
                return {"ok": result["saved"], **result, "official_success": success, "official_score": score}
            elif name == "discard":
                if session.phase in ("saved", "discarded"):
                    raise ValueError("Episode is already resolved")
                close_active()
                hold_timeline(timeline)
                terminal_frame()
                result = recorder.discard("operator_discarded") if not args.no_record else {"discarded": True}
                session.discarded()
                release_finished_episode()
                return {"ok": True, **result}
            elif name == "reset":
                reset_layout_pose()
                gc.collect()
                return {"ok": True, "phase": session.phase, "reason": session.reason,
                        "task": args.task, "seed": args.seed, "layout": layout}
            elif name in ("return_home", "return_home_left", "return_home_right"):
                # One stick returns one arm. Object poses stay where the episode left them.
                if name == "return_home_left":
                    sides = ("left",)
                elif name == "return_home_right":
                    sides = ("right",)
                else:
                    sides = ("left", "right")
                arm_name = "机械臂" if len(sides) == 2 else ("左臂" if sides[0] == "left" else "右臂")
                if session.phase == "paused":
                    try:
                        session.resume(packet)
                    except ValueError:
                        pass
                    else:
                        fresh_episode = len(recorder.raw_frames) == 0
                        controller.reset()
                        if fresh_episode:
                            controller.capture_home()
                        running_since = time.monotonic()
                        last_fault = counter
                        recorder.event("resume", reason="return_home")
                if session.phase != "running":
                    restore_arms_home(env, sides)
                    for _ in range(4):
                        env.sim_step(render=False)
                    publish_teleport(env)
                    for side in sides:
                        controller.adopt_measured_home(side)
                    last_episode_note[0] = f"{arm_name}已回到起始姿态"
                    return {"ok": True, "phase": session.phase, "returning": False, "moved": "home",
                            "sides": list(sides),
                            "task": args.task, "seed": args.seed, "layout": layout}
                for side in sides:
                    controller.begin_return_home(side)
                last_episode_note[0] = f"{arm_name}复位中，物体保持原位"
                recorder.event("return_home", episode_id=session.episode_id, sides=list(sides))
                if labels.get("state") is not None:
                    labels["state"].show(f"{arm_name}复位", "live")
                return {"ok": True, "phase": session.phase, "returning": True, "started": True,
                        "sides": list(sides),
                        "task": args.task, "seed": args.seed, "layout": layout}
            elif name in ("next", "select"):
                if name == "next":
                    available = catalog.layouts(args.task, args.seed)
                    if not available:
                        raise ValueError(f"No layouts for {args.task} seed {args.seed}")
                    nxt = available[(available.index(layout) + 1) % len(available)] if layout in available else available[0]
                    change_scene(layout_id=nxt)
                else:
                    change_scene(message.get("task"), message.get("seed"), message.get("layout"))
                gc.collect()
                return {"ok": True, "phase": session.phase, "reason": session.reason,
                        "task": args.task, "seed": args.seed, "layout": layout}
            elif name == "quit":
                close_active()
                stop[0] = True
            elif name == "status":
                device_connected = packet.get("connected") is True if packet else False
                device_stale = packet.get("stale") if packet else None
                input_details = None
                if packet:
                    input_details = {
                        "connected": packet.get("connected"), "stale": packet.get("stale"),
                        "source": packet.get("source"), "device_id": packet.get("device_id"),
                        "connection_generation": packet.get("connection_generation"),
                        "sequence": packet.get("sequence"),
                        "left": {key: packet["left"][key] for key in ("valid", "grip", "trigger")},
                        "right": {key: packet["right"][key] for key in ("valid", "grip", "trigger")},
                    }
                return {"ok": True, "phase": session.phase, "reason": session.reason,
                        "frames": len(recorder.raw_frames), "input_connected": connected,
                        "input_transport_connected": connected,
                        "device_connected": device_connected, "device_stale": device_stale,
                        "source": packet.get("source") if packet else None,
                        "device_id": packet.get("device_id") if packet else None,
                        "input_sequence": packet.get("sequence") if packet else None,
                        "input_generation": packet.get("connection_generation") if packet else None,
                        "recording_enabled": not args.no_record,
                        "task": args.task, "seed": args.seed, "layout": layout,
                        "layouts": catalog.layouts(args.task, args.seed),
                        "official_success": session.official_success, "saved_total": session.saved_total,
                        "applied_sequence": last_applied, "robot_actions_executed": stats["steps"],
                        "input_fault": fault, "actual": actual_state(),
                        "scene_objects": scene_object_digest(),
                        "scene_poses": scene_object_poses(),
                        "returning_home": bool(controller.returning),
                        "viewport_camera": view_state.get("camera"),
                        "viewport_camera_valid": bool(view_state.get("valid")),
                        "picture_checksum": picture_checksum(display_rgba[0]),
                        "controller": last_diagnostic,
                        "timing": recent_timing(), "input": input_details}
            return {"ok": True, "phase": session.phase, "reason": session.reason}

        while app.is_running() and not stop[0]:
            probe.checkpoint(phase=session.phase, episode_id=session.episode_id,
                             frames=len(recorder.raw_frames), actions=stats["steps"],
                             recording_enabled=not args.no_record,
                             writer_queue=recorder.worker.queue.qsize() if recorder.worker else 0,
                             writer_error=recorder.worker.error if recorder.worker else None)
            # Buttons first. A paused redraw can sit inside the renderer, and
            # reset / next layout would wait behind it.
            commands = server.drain_commands()
            commands.extend((None, {"human_accept": True, **message}) for message in pressed)
            pressed.clear()
            for client, message in commands:
                try:
                    with probe.span("command." + message["command"], critical=True,
                                    timeout_s=180 if message["command"] in ("reset", "next", "save", "select", "record_end") else 30):
                        result = handle(message["command"], message)
                except Exception as exc:
                    result = {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}
                    if message["command"] == "select":
                        try:
                            ui_hooks["refresh"]()
                        except Exception:
                            pass
                brief = {key: result[key] for key in (
                    "ok", "reason", "phase", "saved", "discarded", "returning", "started",
                    "task", "seed", "layout", "frames") if key in result}
                last_command_result = {"command": message["command"], **brief}
                report("operator_result", command=message["command"], **brief)
                if client is not None:
                    server.reply(client, message["request_id"], **result)
            if commands:
                next_report = 0
            # Keep Kit responsive with the timeline paused. Only take_action may
            # advance physics; a stale input therefore pauses both physics/data.
            # An ended episode must not call env.render(): that redraw does not
            # return, and skipping it entirely also stops button clicks. Pump
            # the interface until save or discard clears the latch.
            if session.phase != "running":
                env._vr_defer_fabric_flush = True
                hold_timeline(timeline)
            if (session.phase != "running" and paused_render_enabled(args.headless)
                    and time.monotonic() >= next_ui):
                from robodojo_vr.preview import paused_redraw
                if paused_redraw(bool(env.end_flag[0])) == "interface":
                    try:
                        import omni.kit.app
                        omni.kit.app.get_app().update()
                    except Exception:
                        pass
                else:
                    env.render()
                next_ui = time.monotonic() + 0.05
            now = time.monotonic()
            if recorder.worker and recorder.worker.error and session.phase not in ("saved", "discarded"):
                close_active()
                session.phase, session.reason = "recording_error", recorder.worker.error
            packet, connected, fault, counter = server.snapshot()
            if counter != last_fault:
                last_fault = counter
                usable = bool(packet and packet.get("connected") is True and packet.get("stale") is False
                              and all(packet.get(side, {}).get("valid") is True for side in ("left", "right")))
                # A long scene reload makes heartbeats look stale. Ignore that
                # once a fresh packet is available again.
                if session.phase == "running" and not usable and not controller.returning:
                    session.pause(fault or "input_connection_or_tracking_changed")
                    close_active()
                    stats["pauses"] += 1
                    if pause_keeps_grasp(session.reason):
                        controller.hold()
                    else:
                        controller.reset()
                    recorder.event("pause", reason=session.reason)
            if now >= next_tick:
                tick = time.monotonic_ns()
                previous = session.phase
                returning = controller.returning and session.phase == "running"
                if returning or session.can_step(packet, tick):
                    env._vr_defer_fabric_flush = False
                    env._vr_render_trace = False
                    if not args.no_record and len(recorder.raw_frames) >= config.get("max_recording_frames", 3000):
                        session.pause("recording_limit_save_required")
                        close_active()
                        controller.reset()
                        recorder.event("pause", reason=session.reason)
                        continue
                    start_ns = time.monotonic_ns()
                    stage = time.monotonic_ns()
                    was_returning = set(controller.returning_sides)
                    if controller.returning and not session.can_step(packet, tick):
                        action, diagnostic = controller.home_action(period)
                    else:
                        action, diagnostic = controller.action(packet, period)
                    if controller.pose_fault:
                        session.pause("arm_pose_invalid")
                        close_active()
                        controller.pose_fault = None
                        controller.reset()
                        stats["pauses"] += 1
                        last_episode_note[0] = "机械臂姿态异常，已暂停"
                        recorder.event("pause", reason="arm_pose_invalid")
                        next_tick = time.monotonic() + period
                        continue
                    finished = {side for side in was_returning if side not in controller.returning_sides}
                    if finished == {"left"}:
                        last_episode_note[0] = "左臂已回到起始姿态"
                    elif finished == {"right"}:
                        last_episode_note[0] = "右臂已回到起始姿态"
                    elif finished == {"left", "right"}:
                        last_episode_note[0] = "机械臂已回到起始姿态"
                    last_diagnostic = diagnostic
                    ik_ms = (time.monotonic_ns() - stage) / 1e6
                    if controller.ik_failures >= config["ik_failure_pause_ticks"]:
                        session.pause("invalid_robot_solution")
                        close_active()
                        controller.reset()
                        recorder.event("pause", reason=session.reason)
                    else:
                        recorder.context = {"input": packet, "controller": diagnostic,
                                            "control_started_monotonic_ns": start_ns,
                                            "sim_time_s": recorder.step_counters.get(0, 0) * env.dt}
                        timeline.play()
                        try:
                            stage = time.monotonic_ns()
                            if not args.no_record:
                                from robodojo_vr.writer import RecordingBackpressure
                                try:
                                    observation = env.get_obs_batch(env_idx_list=[0])[0]
                                except RecordingBackpressure:
                                    session.pause("recording_backpressure")
                                    close_active()
                                    controller.reset()
                                    recorder.event("pause", reason=session.reason)
                                    next_tick = time.monotonic() + period
                                    continue
                                if image_provider is not None:
                                    display_observation(observation)
                                if not args.no_record:
                                    recorder.note_commanded(0, action)
                            obs_ms = (time.monotonic_ns() - stage) / 1e6
                            stage = time.monotonic_ns()
                            steps_before = env.take_action_cnt[0]
                            env.take_action(action)
                            if env.take_action_cnt[0] == steps_before:
                                raise RuntimeError("take_action did not consume a control step")
                            action_ms = (time.monotonic_ns() - stage) / 1e6
                            action_completed_ns = time.monotonic_ns()
                            if args.no_record and image_provider is not None:
                                stage = time.monotonic_ns()
                                observation = env.get_obs_batch(env_idx_list=[0])[0]
                                display_observation(observation)
                                obs_ms = (time.monotonic_ns() - stage) / 1e6
                        finally:
                            if session.phase != "running" or env.end_flag[0]:
                                hold_timeline(timeline)
                        end_ns = time.monotonic_ns()
                        stats["steps"] += 1
                        stats["processing_s"] += (end_ns - start_ns) / 1e9
                        stats["simulation_s"] += env.obs_manager.collect_interval * env.dt
                        if packet:
                            stats["source"] = packet["source"]
                            stats["latency_ms"].append((end_ns - packet["received_monotonic_ns"]) / 1e6)
                            stats.setdefault("action_latency_ms", []).append((action_completed_ns - packet["received_monotonic_ns"]) / 1e6)
                            last_applied = packet["sequence"]
                            recorder.action_completed(last_applied, start_ns, end_ns, recorder.step_counters.get(0, 0) * env.dt)
                        for name, value in (("ik", ik_ms), ("observation_recording", obs_ms), ("take_action", action_ms)):
                            stats["stage_ms"].setdefault(name, []).append(value)
                        show_grade()
                        if env.end_flag[0]:
                            close_active()
                            limit = int(getattr(env, "step_lim", 0) or 0)
                            frame_cap = int(config.get("max_recording_frames", 3000))
                            timed_out = (limit > 0 and env.take_action_cnt[0] >= limit) or len(recorder.raw_frames) >= frame_cap
                            if env.success[0]:
                                end_reason = "official_success"
                            elif timed_out:
                                end_reason = "collection_timeout"
                            else:
                                end_reason = "task_failed"
                            session.ended(env.success[0], end_reason)
                            terminal_observed = True
                            recorder.event("episode_ended", success=env.success[0], reason=session.reason)
                            report("episode_ended", episode_id=session.episode_id, success=bool(env.success[0]),
                                   reason=session.reason, waiting_for="operator_save_or_discard")
                elif previous == "running" and session.phase == "paused":
                    close_active()
                    if pause_keeps_grasp(session.reason):
                        controller.hold()
                    else:
                        controller.reset()
                    stats["pauses"] += 1
                    recorder.event("pause", reason=session.reason)
                next_tick += period
                if next_tick < time.monotonic():
                    next_tick = time.monotonic()
            if now >= next_report:
                measured_rss = rss_mb()
                if measured_rss is not None:
                    stats["rss_end_mb"] = measured_rss
                    peak = stats.get("rss_peak_mb") or measured_rss
                    stats["rss_peak_mb"] = max(peak, measured_rss)
                state = {"phase": session.phase, "reason": session.reason, "task": args.task,
                         "seed": args.seed, "layout": layout, "input_connected": connected,
                         "source": packet.get("source") if packet else None,
                         "applied_sequence": last_applied, "robot_actions_executed": stats["steps"],
                         "frames": len(recorder.raw_frames), "saved_total": session.saved_total,
                         "recording_enabled": not args.no_record,
                         "official_success": session.official_success, "task_grade": show_grade(),
                         "save_result": recorder.last_result,
                         "save_error": recorder.save_error, "actual": actual_state(),
                         "returning_home": bool(controller.returning),
                         "last_command_result": last_command_result,
                         "controller": last_diagnostic,
                         "timing": recent_timing(),
                         "input": {side: {key: packet[side][key] for key in ("valid", "grip", "trigger")}
                                   for side in ("left", "right")} if packet else None,
                         "viewport_camera": view_state.get("camera"),
                         "viewport_camera_valid": bool(view_state.get("valid")),
                         "picture_checksum": picture_checksum(display_rgba[0]),
                         "stage_mean_ms": {name: sum(rows) / len(rows) for name, rows in stats["stage_ms"].items() if rows}}
                try:
                    write_view_png(display_rgba[0], args.output / "view-live.png")
                except Exception as exc:
                    if not view_state.get("probe_error"):
                        view_state["probe_error"] = str(exc)
                        report("view_probe_failed", reason=str(exc))
                server.publish_state(**state)
                if labels:
                    if session.phase == "running" and controller.returning:
                        if controller.returning_sides == {"left"}:
                            status_text, tone = "左臂复位", "live"
                        elif controller.returning_sides == {"right"}:
                            status_text, tone = "右臂复位", "live"
                        else:
                            status_text, tone = "机械臂复位", "live"
                    elif session.phase == "running" and continuous_preview and session.official_success:
                        status_text, tone = "已成功", "done"
                    elif session.phase == "running":
                        status_text, tone = "录制中", "live"
                    elif session.phase == "ended" and session.reason == "collection_timeout":
                        status_text, tone = "已超时", "save"
                    elif session.phase == "ended" and session.reason == "task_failed":
                        status_text, tone = "评测未通过", "save"
                    elif session.phase == "ended":
                        status_text, tone = "请保存或丢弃", "save"
                    elif session.phase in ("error", "recording_error"):
                        status_text, tone = "出现异常", "bad"
                    elif session.phase == "saved":
                        status_text, tone = "已保存", "done"
                    elif session.phase == "discarded":
                        status_text, tone = "已丢弃", "wait"
                    elif session.reason == "recording_limit_save_required":
                        status_text, tone = "已录满", "save"
                    elif session.phase == "paused" and state["frames"]:
                        status_text, tone = "已暂停 · 未保存", "pause"
                    elif args.no_record:
                        status_text, tone = "试操", "pause"
                    else:
                        status_text, tone = "等待开始", "wait"
                    labels["state"].show(status_text, tone)
                    record_button = labels.get("record")
                    if record_button is not None:
                        finish = session.phase in ("running", "ended", "save_failed") or session.reason == "recording_limit_save_required"
                        if args.no_record and session.phase == "running":
                            record_button.retarget("停止录制", run("pause"), (166, 72, 64, 255))
                        elif finish and not args.no_record:
                            record_button.retarget("结束录制", run("record_end"), (42, 96, 168, 255))
                        elif session.phase == "paused":
                            record_button.retarget("开始录制", run("record_start"), (36, 122, 84, 255))
                        else:
                            record_button.retarget("开始录制", None, (58, 58, 62, 255))
                    linked = bool(packet and packet.get("connected") is True and packet.get("stale") is False)
                    if not linked:
                        device_text = "VR 未连接"
                    elif session.phase == "running":
                        device_text = "VR 已连接 · 录制中"
                    else:
                        device_text = "VR 已连接 · 暂停"
                    labels["task"].text = f"{args.task}    {args.seed} / {layout}"
                    labels["instruction"].text = str(env.obs_manager.instruction[0])
                    labels["source"].text = f"{device_text}    {state['frames']} 帧    已存 {session.saved_total}"
                    from robodojo_vr.buttons import untracked_hand
                    hands = []
                    for side, title in (("left", "左"), ("right", "右")):
                        hand = packet.get(side, {}) if packet else {}
                        result = last_diagnostic.get(side, {})
                        detail = result.get("ik_status") or ""
                        if untracked_hand(hand):
                            hands.append(f"{title} 无跟踪")
                            continue
                        if result.get("motion_state") in ("returning", "returned"):
                            detail = "复位"
                        elif result.get("motion_state") in ("boundary_hold", "boundary_projection"):
                            detail = "到边界"
                        elif result.get("motion_state") == "physics_hold":
                            detail = "停在接触处"
                        elif result.get("motion_state") == "throw_hold":
                            detail = "拉回"
                        elif result.get("motion_state") == "tracking_hold":
                            detail = "松开再握"
                        elif result.get("target_limited") and detail == "ok":
                            detail = "限速"
                        if detail in ("", "等待", "ok"):
                            detail = ""
                        grip = f"{hand.get('grip', 0):.2f}"
                        hands.append(f"{title} {grip}" if not detail else f"{title} {grip} {detail}")
                    if "hands" in labels:
                        labels["hands"].text = "     ".join(hands)
                    if last_command_result:
                        command_name = last_command_result["command"]
                        reason = last_command_result.get("reason") or ""
                        if command_name in ("save", "record_end"):
                            if last_command_result["ok"]:
                                last_episode_note[0] = "上一条已保存"
                            elif last_command_result.get("reason") == "empty_episode":
                                last_episode_note[0] = "这一条还没有画面"
                            else:
                                last_episode_note[0] = "保存失败"
                        elif command_name == "discard":
                            last_episode_note[0] = "上一条已丢弃" if last_command_result["ok"] else "丢弃失败"
                        elif command_name in ("return_home", "return_home_left", "return_home_right") and not last_command_result["ok"]:
                            last_episode_note[0] = "请先开始录制再复位"
                        elif not last_command_result["ok"] and "before changing" in reason:
                            last_episode_note[0] = "上一条未保存"
                        elif not last_command_result["ok"] and reason:
                            detail = reason.split(": ", 1)[-1]
                            last_episode_note[0] = detail[:48]
                    from robodojo_vr.preview import operator_notice
                    notice = operator_notice(session.phase, session.reason)
                    note = notice or last_episode_note[0]
                    if note == "上一条已保存" or note.startswith("已重置") or note.startswith("切换完成"):
                        labels["result"].fill = (150, 198, 168, 255)
                    elif note:
                        labels["result"].fill = (214, 164, 132, 255)
                    labels["result"].text = note
                report("simulation_state", **state)
                next_report = now + 1
            if args.seconds and now - started >= args.seconds:
                exit_reason = "duration_limit"
                break
            time.sleep(max(0, min(0.005, next_tick - time.monotonic())))
        if subscription is not None:
            input_interface.unsubscribe_to_keyboard_events(keyboard, subscription)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        exit_code, exit_reason = 1, f"exception:{type(exc).__name__}:{exc}"
        report("simulation_error", reason=exit_reason)
    finally:
        close_active()
        if server is not None:
            with probe.span("receiver.close", critical=True):
                server.close()
        if env is not None:
            try:
                import omni.timeline
                omni.timeline.get_timeline_interface().pause()
                if recorder is not None and 0 in recorder.episodes and recorder.raw_frames:
                    result = recorder.save(official_success=False, official_score=0, human_accept=False,
                                           reason=exit_reason, interrupted=True)
                    report("interrupted_recording", **result)
                    if not result["saved"]:
                        exit_code = 2
                if env.sim is not None:
                    env.sim.sim._disable_app_control_on_stop_handle = True
                if recorder is not None:
                    recorder.close_worker()
                if locals().get("controller") is not None:
                    controller.close()
                env.close()
            except Exception as exc:
                report("cleanup_error", reason=str(exc))
                exit_code = 2
        import numpy as np
        from robodojo_vr.recording import durable_json
        elapsed = max(stats["active_wall_s"], 1e-9)
        metrics = {k: v for k, v in stats.items() if k not in ("latency_ms", "action_latency_ms", "stage_ms")}
        metrics.update(control_hz_active=stats["steps"] / elapsed,
                       rtf_active=stats["simulation_s"] / elapsed,
                       latency_p95_ms=float(np.percentile(stats["latency_ms"], 95)) if stats["latency_ms"] else None,
                       action_latency_p95_ms=float(np.percentile(stats["action_latency_ms"], 95)) if stats.get("action_latency_ms") else None,
                       stage_p95_ms={name: float(np.percentile(rows, 95)) for name, rows in stats["stage_ms"].items()},
                       exit_reason=exit_reason, exit_code=exit_code,
                       real_headset_verified=False, benchmark=args.benchmark)
        metrics["render_profile"] = config.get("render_profile", "quality")
        metrics["recording_mode"] = config["recording_mode"]
        metrics["recording_queue_peak"] = recorder.worker.peak if recorder and recorder.worker else 0
        metrics["profile"] = locals().get("profile", {})
        metrics["processing_capacity_hz"] = stats["steps"] / max(stats["processing_s"], 1e-9)
        durable_json(args.output / "performance.json", metrics)
        durable_json(args.output / "timings.json", stats)
        report("simulation_summary", **metrics)
        if app is not None:
            with probe.span("app.close", critical=True, timeout_s=60):
                app.close()
        probe.close()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
