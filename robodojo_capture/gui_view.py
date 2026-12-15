"""在 Isaac Sim GUI 里打开 RoboDojo 任务场景并保持窗口打开（不录制）。

用途：实时查看场景与数据集相机画面。默认把**活动视口切到 head 相机**
（与 HDF5/视频里 vision/cam_head 完全同源），因此窗口里显示的就是训练集看到的画面。
窗口会一直开着，直到你关闭它（或 --seconds 到点）。

注意：这是查看器，不产出 meta/HDF5/视频；要采数据请用 `./start_sim.sh gui|headless`。
场景构造部分与 sim_collect.py 保持一致（同一套 env_cfg/task 配置），此处刻意复制而非
复用，避免影响已验证的录制路径。
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(allow_abbrev=False)
parser.add_argument('--repo', required=True, type=Path)
parser.add_argument('--task', required=True)
parser.add_argument('--seed', type=int, required=True)
parser.add_argument('--layouts', required=True, help='取第一个ID作为场景布局')
parser.add_argument('--output', type=Path, help='接受但不用（与 collect 命令行兼容）')
parser.add_argument('--purpose', default='diagnostic', help='接受但不用')
parser.add_argument('--max-frames', type=int, default=0, help='接受但不用')
parser.add_argument('--seconds', type=float, default=0.0, help='0 = 一直显示直到关闭窗口')
parser.add_argument('--camera', default='', help='要显示的相机 prim 路径；默认自动选 head')
parser.add_argument('--step', type=int, default=0,
                    help='每 N 次 update 推进一次物理（0=只渲染不推进，默认）')
parser.add_argument('--no-planner', action='store_true', help='接受但不用（查看器不跑策略）')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app = AppLauncher(args).app
env = None
try:
    # --- 与 sim_collect.py 相同的场景构造 -------------------------------------
    import importlib.util
    for name in tuple(sys.modules):
        if name == 'utils' or name.startswith('utils.'):
            del sys.modules[name]
    repo = args.repo.resolve()
    spec = importlib.util.spec_from_file_location(
        'utils', repo / 'utils/__init__.py', submodule_search_locations=[str(repo / 'utils')])
    module = importlib.util.module_from_spec(spec)
    sys.modules['utils'] = module
    spec.loader.exec_module(module)
    from omegaconf import OmegaConf
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization
    from src.eval_client.eval_env import create_eval_env

    layout = int(args.layouts.split(',')[0])
    # datagen 必须 enabled 且 action_source='hold'：eval_env.reset() 在 datagen_source
    # 为空时会去连策略服务器。查看器从不调用 run_eval/get_obs_batch，因此不会写任何录制文件；
    # out_dir 只指向临时子目录以防万一。
    view_out = str((args.output or Path('/output')) / 'viewer-data')
    ev = load_yaml(str(repo / 'env_cfg/arx_x5_xbrain_smoke.yml'))
    ev.update(task_name=args.task, num_envs=1, device_id=int(args.device.split(':')[-1]),
              eval_batch=False, policy_name='capture', additional_info='view', seed=args.seed,
              physx_monitor_enabled=False, datagen={'enabled': True, 'action_source': 'hold', 'out_dir': view_out, 'save_videos': False})
    cfg = OmegaConf.create({
        'sim': load_yaml(str(repo / 'env_cfg/sim' / f"{ev['config']['sim']}.yml")),
        'scene': load_yaml(str(repo / 'env_cfg/scene/default.yml')),
        'robot': load_yaml(str(repo / 'env_cfg/robot/dual_x5.yml')),
        'camera': load_yaml(str(repo / 'env_cfg/camera/camera_config.yml')),
        'task_env': load_yaml(str(repo / 'task/RoboDojo/config' / f'{args.task}.yml')),
        'eval_cfg': ev,
        'deploy_cfg': {'policy_name': 'capture', 'port': 0}})
    cfg = process_randomization(cfg)
    cfg, _ = process_config(cfg, task_name=args.task)
    cfg.camera.default_frequency = 25
    cfg.sim.seed = [0]
    cfg.sim.scene.num_envs = 1
    for robot in cfg.robot.robots:
        robot.need_planner = False

    print(f'VIEW_TASK={args.task} seed={args.seed} layout={layout}', flush=True)
    env = create_eval_env(cfg, app)
    print('VIEW_ENV_CREATED', flush=True)
    env.reset(seed=[layout])
    print('VIEW_SCENE_READY', flush=True)

    # --- 找到相机并把活动视口切到 head --------------------------------------
    try:
        import omni.usd
        stage = omni.usd.get_context().get_stage()
        cams = sorted(str(p.GetPath()) for p in stage.Traverse() if p.GetTypeName() == 'Camera')
        print('VIEW_CAMERAS=' + json.dumps(cams, ensure_ascii=False), flush=True)
        target = args.camera
        if not target:
            pref = [p for p in cams if p.endswith('robot0/camera')] or \
                   [p for p in cams if 'camera' in p.lower() and 'wrist' not in p.lower()]
            target = pref[0] if pref else (cams[0] if cams else '')
        if target:
            import omni.kit.viewport.utility as vp_util
            vport = vp_util.get_active_viewport()
            if vport is not None and hasattr(vport, 'set_active_camera'):
                vport.set_active_camera(target)
                print(f'VIEW_ACTIVE_CAMERA={target}', flush=True)
            else:
                print(f'VIEW_CAMERA_HINT= 请在视口左上角相机下拉里选择 {target}', flush=True)
        else:
            print('VIEW_WARNING= 场景里没有找到 Camera prim', flush=True)
    except Exception as exc:  # noqa: BLE001 - 查看器不应因取景失败而退出
        print(f'VIEW_CAMERA_ERROR {type(exc).__name__}: {exc}', flush=True)

    # --- 保持窗口打开 --------------------------------------------------------
    deadline = time.time() + args.seconds if args.seconds > 0 else None
    steps_done, last_report = 0, time.time()
    print('VIEW_LOOP_START（关闭窗口或到 --seconds 即退出）', flush=True)
    while app.is_running():
        app.update()
        if args.step > 0 and steps_done % max(args.step, 1) == 0:
            try:
                env.sim_step()
            except Exception:  # noqa: BLE001
                pass
        steps_done += 1
        if time.time() - last_report > 15:
            print(f'VIEW_ALIVE updates={steps_done} t={int(time.time())}', flush=True)
            last_report = time.time()
        if deadline is not None and time.time() > deadline:
            print('VIEW_SECONDS_ELAPSED', flush=True)
            break
except Exception:
    import traceback
    print('VIEW_EXCEPTION', flush=True)
    traceback.print_exc()
    raise
finally:
    print('VIEW_CLOSING', flush=True)
    if env is not None:
        try:
            env.close()
        except Exception:  # noqa: BLE001
            pass
    app.close()
