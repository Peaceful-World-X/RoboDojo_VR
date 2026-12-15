"""键盘遥操原型：在 Isaac Sim GUI 里用按键点动双 X5 机械臂（可选 --record 录制）。

用途：在没有 VR 硬件的情况下验证/演示"外部输入 → 动作接口 → 机械臂"这条链路。
动作接口与 RoboDojo 的进程内 API 一致：`env.take_action({...绝对关节目标...})`。
（VR 正式接入仍建议参考 vr/runner.py：VR 姿态 → 标定/离合 →
连续 IK → 绝对关节目标 → 同一 take_action。本脚本只替换"目标从哪来"这一层。）

按键（Isaac Sim 窗口需保持焦点）：
  [ / ]      切换当前控制的自由度（14 个：左臂6 + 左夹爪 + 右臂6 + 右夹爪）
  - / =      当前自由度 正向 / 反向（按住连续点动）
  r          重置场景（同一 layout，重新稳定化）
  p          打印当前 14 维实测状态
  h          打印帮助
退出：关闭窗口，或 --seconds 到点。
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(allow_abbrev=False)
parser.add_argument('--repo', required=True, type=Path)
parser.add_argument('--task', required=True)
parser.add_argument('--seed', type=int, required=True)
parser.add_argument('--layouts', required=True)
parser.add_argument('--output', type=Path)
parser.add_argument('--purpose', default='diagnostic')
parser.add_argument('--max-frames', type=int, default=0)
parser.add_argument('--seconds', type=float, default=0.0, help='0 = 直到关闭窗口')
parser.add_argument('--camera', default='', help='视口相机；teleop 默认切到 head 相机')
parser.add_argument('--step', type=int, default=0, help='接受但不用（遥操自带控制循环）')
parser.add_argument('--joint-step', type=float, default=0.01, help='每个控制周期关节点动量(rad)')
parser.add_argument('--grip-step', type=float, default=0.03, help='每个控制周期夹爪点动量(归一化)')
parser.add_argument('--hz', type=float, default=25.0, help='控制频率')
parser.add_argument('--record', action='store_true', help='录制遥操数据（HDF5+meta.jsonl+三路视频）')
parser.add_argument('--ee', action='store_true',
                    help='笛卡尔模式：对当前 TCP 位姿做平移/偏航点动，经 cuRobo IK 转关节（默认关节模式）')
parser.add_argument('--episodes', type=int, default=0, help='保存够 N 个回合后自动结束（0=不限）')
parser.add_argument('--auto-next', action='store_true', help='每次保存后自动切到下一个 layout 继续采')
parser.add_argument('--first-layout', type=int, default=-1, help='覆盖起始 layout（默认取 --layouts 的第一个）')
parser.add_argument('--no-planner', action='store_true')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

DOF_NAMES = ['L1', 'L2', 'L3', 'L4', 'L5', 'L6', 'Lgrip',
             'R1', 'R2', 'R3', 'R4', 'R5', 'R6', 'Rgrip']
EE_NAMES = ['Lx', 'Ly', 'Lz', 'Lyaw', 'Lgrip', 'Rx', 'Ry', 'Rz', 'Ryaw', 'Rgrip']


def main():
    import time as _time
    T0 = _time.time()

    def phase(msg):
        print(f'TELEOP_PHASE {msg} t=+{_time.time() - T0:.1f}s', flush=True)

    phase('app_start')
    app = AppLauncher(args).app
    phase('app_created')
    env = None
    try:
        # ---- 场景构造（与 sim_collect.py 一致；datagen 只用于走本地动作源分支）----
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

        layout_list = [int(x) for x in args.layouts.split(',')]
        layout = layout_list[0] if args.first_layout < 0 else int(args.first_layout)
        layout_idx = layout_list.index(layout) if layout in layout_list else 0
        saved_total = 0
        # 录制时 out_dir 就是本次 run 的输出目录（与采集器一致：meta.jsonl/HDF5/视频同处）
        view_out = str(args.output or Path('/output')) if args.record else                    str((args.output or Path('/output')) / 'teleop-data')
        ev = load_yaml(str(repo / 'env_cfg/arx_x5_xbrain_smoke.yml'))
        ev.update(task_name=args.task, num_envs=1, device_id=int(args.device.split(':')[-1]),
                  eval_batch=False, policy_name='capture', additional_info='teleop', seed=args.seed,
                  physx_monitor_enabled=False,
                  datagen={'enabled': True, 'action_source': 'hold', 'out_dir': view_out,
                           'save_videos': bool(args.record), 'min_frames': 30})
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
            # 关节模式不需要规划器；EE（笛卡尔）模式靠它构造 ik_solver（CuroboPlanner）
            robot.need_planner = bool(args.ee)

        print(f'TELEOP_TASK={args.task} seed={args.seed} layout={layout}', flush=True)
        def prepare_episode():
            """官方流程在 run_eval() 开头会调用每个任务自定义的 run_reward()，
            它把该任务的成功判定函数注册进 reward_manager；不调用的话第一步就会被
            判为失败并结束（end_flag=True），后续 take_action 全部被跳过。

            注意：eval_env.reset() 只在 end_flag=False 时才 datagen.begin_episode()，
            所以必须在 reset **之前**清标志，否则新回合不会被录制。"""
            env.end_flag[0] = False
            env.success[0] = True
            env.reset(seed=[layout])
            try:
                env.run_reward()
            except Exception as exc:  # noqa: BLE001
                print(f'TELEOP_REWARD_INIT_FAIL {type(exc).__name__}: {exc}', flush=True)
            env.step_lim = 10 ** 9      # 遥操不受任务步数上限限制
            env.end_flag[0] = False
            env.success[0] = True

        def episode_success():
            """按官方口径判定本回合：任务最终检查 reward≈1 才算成功
            （与 is_episode_end 的判定一致；env.success 默认值是 True，不能直接用）。"""
            try:
                r = env.reward_manager.get_reward(final_check=True)
                return bool(float(np.asarray(r, dtype=float).reshape(-1)[0]) > 1 - 1e-3)
            except Exception as exc:  # noqa: BLE001
                print(f'TELEOP_SUCCESS_CHECK_FAIL {type(exc).__name__}: {exc}', flush=True)
                return False

        def finish_episode(save: bool, label=None):
            """保存或丢弃当前回合：HDF5+meta.jsonl（datagen）与三路视频（env.save_video）。"""
            ep = env.datagen.episodes.get(0) if env.datagen is not None else None
            frames = len(ep.states) if ep is not None else 0
            layout_id = int(getattr(ep, 'layout_id', layout)) if ep is not None else layout
            if not save:
                env.datagen.abort_episode(0)
                env._abort_video_writers([0])
                print(f'TELEOP_RECORD_DISCARDED frames={frames}', flush=True)
            elif frames < int(getattr(env.datagen, 'min_frames', 30)):
                env.datagen.abort_episode(0)
                env._abort_video_writers([0])
                print(f'TELEOP_RECORD_TOO_SHORT frames={frames} < min_frames，已丢弃', flush=True)
            else:
                ok = episode_success() if label is None else bool(label)
                tag = 'success' if ok else 'fail'
                env.datagen.finalize_episode(0, ok, 0.0)
                try:
                    env.save_video(0, os.path.join(env.save_dir, f'episode_{layout_id:07d}.mp4'), tag)
                except Exception as exc:  # noqa: BLE001
                    print(f'TELEOP_VIDEO_FAIL {type(exc).__name__}: {exc}', flush=True)
                print(f'TELEOP_RECORD_SAVED frames={frames} success={ok} tag={tag}'
                      f' hdf5+meta -> {env.datagen.out_dir}，视频 -> {env.save_dir}', flush=True)
            prepare_episode()
            return frames

        # 与官方录制器一致：先切到本次 run 的输出目录，env.save_dir（录像）才是相对输出目录
        out_dir_path = args.output or Path('/output')
        Path(out_dir_path).mkdir(parents=True, exist_ok=True)
        os.chdir(out_dir_path)
        phase('env_building')
        env = create_eval_env(cfg, app)
        phase('env_created')
        prepare_episode()
        phase('episode_ready')
        print('TELEOP_SCENE_READY', flush=True)

        # ---- 目标状态：从实测关节出发 -----------------------------------------
        rm = env.robot_manager
        targets = rm.robot_list          # 便于下方读取属性
        arms = [r for r in rm.robot_list if getattr(r, 'type', None) == 'target']

        def read_state():
            """返回 (14,) 实测 [L1..L6,Lgrip,R1..R6,Rgrip]。"""
            out = []
            for robot in arms:
                q = rm.get_joint(robot, env_idx_list=[0])[0]
                out.extend(np.asarray(q, dtype=float).reshape(-1)[:6])
                grip = rm.get_end_effector_real_val(robot, env_idx_list=[0])[0]
                g = float(np.asarray(grip, dtype=float).reshape(-1)[0])
                s0, s1 = robot.gripper_scale
                if robot.gripper_move.get('sign') == 1:
                    norm = (g - s0) / (s1 - s0)
                else:
                    norm = 1.0 - (g - s0) / (s1 - s0)
                out.append(float(np.clip(norm, 0.0, 1.0)))
            return np.array(out, dtype=float)

        limits = {}
        for i, robot in enumerate(arms):
            key = rm.robot_key[rm.robot_list.index(robot)]
            try:
                lo, hi = key.data.joint_pos_limits[0][robot.arm_joint_indices].cpu().numpy().T
                limits[i] = (np.asarray(lo, dtype=float), np.asarray(hi, dtype=float))
            except Exception:  # noqa: BLE001
                limits[i] = (np.full(6, -1.0), np.full(6, 1.0))

        cur = read_state()
        tgt = cur.copy()
        active = 0
        ee_mode = bool(args.ee)
        channels = EE_NAMES if ee_mode else DOF_NAMES
        print('TELEOP_LIMITS ' + ' | '.join(
            f'{arms[i].arm_name} lo={np.round(limits[i][0], 3).tolist()} hi={np.round(limits[i][1], 3).tolist()}'
            for i in range(len(arms))), flush=True)

        # ---- 笛卡尔模式：记录起始 TCP 位姿，用偏移通道表达目标 ----
        ee_home, ee_off, ik_fail = {}, np.zeros(10), [0]

        def _qmul(a, b):
            w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
            return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                             w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                             w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                             w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])

        def _pose_from_off(i):
            base = ee_home[i]; off = ee_off[i * 5:(i + 1) * 5]
            p = np.asarray(base[:3], dtype=float) + off[:3]
            q = _qmul(np.array([np.cos(off[3] / 2), 0.0, 0.0, np.sin(off[3] / 2)]), np.asarray(base[3:7], dtype=float))
            return [float(p[0]), float(p[1]), float(p[2]), float(q[0]), float(q[1]), float(q[2]), float(q[3])]

        def reset_targets_from_state(grip_keep=True):
            nonlocal cur, tgt
            cur = read_state()
            tgt = cur.copy()
            if ee_mode:
                for i, robot in enumerate(arms):
                    ee_home[i] = np.asarray(
                        rm.get_real_endpose(robot, env_idx_list=[0], is_relative=True)[0],
                        dtype=float).reshape(-1)[:7].copy()
                if not grip_keep:
                    ee_off[4] = float(np.clip(tgt[6], 0, 1))
                    ee_off[9] = float(np.clip(tgt[13], 0, 1))
                ee_off[:4] = 0.0
                ee_off[5:9] = 0.0

        if ee_mode:
            for i, robot in enumerate(arms):
                try:
                    ee_home[i] = np.asarray(
                        rm.get_real_endpose(robot, env_idx_list=[0], is_relative=True)[0],
                        dtype=float).reshape(-1)[:7].copy()
                except Exception as exc:  # noqa: BLE001
                    print(f'TELEOP_EEPOSE_FAIL {type(exc).__name__}: {exc}', flush=True)
                    ee_home[i] = np.zeros(7)
            ee_off[4] = float(np.clip(tgt[6], 0, 1)); ee_off[9] = float(np.clip(tgt[13], 0, 1))
            try:  # 往返校验：solve_ik(当前位姿) 应回到当前关节（判断位姿/坐标系约定是否一致）
                chk = rm.solve_ik(_pose_from_off(0), env_idx=0, robot=arms[0])
                if chk.get('status') == 'Success':
                    err = float(np.abs(np.asarray(chk['joint_value'], dtype=float).reshape(-1)[:6] - tgt[0:6]).max())
                    print(f'TELEOP_IK_CHECK err={err:.4f} rad', flush=True)
                else:
                    print(f'TELEOP_IK_CHECK status={chk.get("status")}', flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f'TELEOP_IK_CHECK_FAIL {type(exc).__name__}: {exc}', flush=True)

        def make_action():
            return {
                rm.process_name(arms[0].arm_name): tgt[0:6],
                rm.process_name(arms[0].gripper_name): [float(np.clip(tgt[6], 0, 1))],
                rm.process_name(arms[1].arm_name): tgt[7:13],
                rm.process_name(arms[1].gripper_name): [float(np.clip(tgt[13], 0, 1))],
            }

        def apply_ik_targets():
            """笛卡尔模式：按偏移求出目标位姿 -> solve_ik -> 关节目标；失败保持上一目标。"""
            for i, robot in enumerate(arms):
                try:
                    ik = rm.solve_ik(_pose_from_off(i), env_idx=0, robot=robot)
                except Exception as exc:  # noqa: BLE001
                    ik = {'status': f'EXC:{type(exc).__name__}:{exc}'}
                if ik.get('status') == 'Success':
                    jv = np.asarray(ik['joint_value'], dtype=float).reshape(-1)[:6]
                    if i == 0:
                        tgt[0:6] = jv
                    else:
                        tgt[7:13] = jv
                else:
                    ik_fail[0] += 1
                    if ik_fail[0] % 25 == 1:
                        print(f'TELEOP_IK_FAIL status={ik.get("status")}（保持上一安全目标）', flush=True)

        print('TELEOP_ACTION_KEYS=' + ','.join(make_action().keys()), flush=True)

        # 视口切到 head 相机（可用 --camera 覆盖）；teleop 默认显示数据集视角
        try:
            import omni.usd
            stage = omni.usd.get_context().get_stage()
            cams = sorted(str(p.GetPath()) for p in stage.Traverse() if p.GetTypeName() == 'Camera')
            print('TELEOP_CAMERAS=' + str(cams), flush=True)
            target = args.camera
            if not target:  # 默认 head：优先含 'cam_head' 或 robot0/camera 的相机
                pref = [c for c in cams if 'cam_head' in c] or \
                       [c for c in cams if c.endswith('robot0/camera')] or \
                       [c for c in cams if 'camera' in c.lower() and 'wrist' not in c.lower()]
                target = pref[0] if pref else (cams[0] if cams else '')
            if target:
                import omni.kit.viewport.utility as vp_util
                vp = vp_util.get_active_viewport()
                if vp is not None and hasattr(vp, 'set_active_camera'):
                    vp.set_active_camera(target)
                    print(f'TELEOP_ACTIVE_CAMERA={target}', flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f'TELEOP_CAMERA_ERROR {type(exc).__name__}: {exc}', flush=True)

        # ---- 键盘 -------------------------------------------------------------
        pressed = set()
        try:
            import carb.input
            import omni.appwindow
            kb = omni.appwindow.get_default_app_window().get_keyboard()
            ii = carb.input.acquire_input_interface()
            K = carb.input.KeyboardInput
            E = carb.input.KeyboardEventType

            seen_keys = set()

            def on_kb(event):
                if event.type in (E.KEY_PRESS, E.KEY_REPEAT):
                    if event.type == E.KEY_PRESS and event.input not in seen_keys:
                        seen_keys.add(event.input)
                        print(f'TELEOP_KEYNAME={event.input}', flush=True)
                    pressed.add(event.input)
                    if event.type == E.KEY_PRESS:
                        edges.add(event.input)   # 单次按键：即使立即松开也不丢
                elif event.type == E.KEY_RELEASE:
                    pressed.discard(event.input)
                return True

            kb_sub = ii.subscribe_to_keyboard_events(kb, on_kb)
            print('TELEOP_KEYBOARD_OK', flush=True)
        except Exception as exc:  # noqa: BLE001
            kb_sub = None
            K = E = None
            print(f'TELEOP_KEYBOARD_FAIL {type(exc).__name__}: {exc}', flush=True)

        already = set()
        edges = set()

        def find_key(*cands):
            if K is None:
                return None
            for c in cands:
                v = getattr(K, c, None)
                if v is not None:
                    return v
            return None

        KEY_PREV = find_key('BRACKET_LEFT', 'LEFT_BRACKET', 'LBRACKET')
        KEY_NEXT = find_key('BRACKET_RIGHT', 'RIGHT_BRACKET', 'RBRACKET')
        KEY_MINUS = find_key('MINUS', 'DASH', 'KEYPAD_MINUS')
        KEY_EQUAL = find_key('EQUAL', 'EQUALS', 'KEYPAD_PLUS')
        KEY_R = find_key('R')
        KEY_P = find_key('P')
        KEY_H = find_key('H')
        KEY_S = find_key('S')
        KEY_D = find_key('D')
        KEY_N = find_key('N')
        KEY_G = find_key('G')
        KEY_B = find_key('B')
        print(f'TELEOP_KEYMAP prev={KEY_PREV} next={KEY_NEXT} minus={KEY_MINUS} equal={KEY_EQUAL}', flush=True)

        def kk(name):
            return getattr(K, name, None) if K is not None else None

        def take_edge(key_name, flag):
            """按下沿触发一次（单击键用；快速按下并松开也不会丢）。"""
            if K is None or key_name is None or key_name not in edges:
                return False
            edges.discard(key_name)
            print(f'TELEOP_KEY {flag}', flush=True)
            return True

        def consume(key_name, flag):
            if K is None or key_name is None:
                return False
            held = key_name in pressed
            if held and flag not in already:
                already.add(flag)      # 只在“刚按下/刚重复”时打印一次，避免刷屏
                print(f'TELEOP_KEY {flag}', flush=True)
            elif not held:
                already.discard(flag)
            return held

        rec = '  s=保存(自动标签)  g=保存并标成功  b=保存并标失败  d=丢弃  n=下一个layout' if args.record else ''
        mode = '笛卡尔(IK)' if ee_mode else '关节'
        help_line = (f'TELEOP_HELP  模式={mode}  [ ]=切换通道({len(channels)}个: {" ".join(channels)})'
                     f'  -/=点动  r=重置场景  n=下一个layout  p=打印状态  h=帮助{rec}')
        print(help_line, flush=True)
        if args.record:
            print(f'TELEOP_RECORDING out_dir={view_out} layouts={layout_list} '
                  f'episodes={"∞" if not args.episodes else args.episodes} auto_next={bool(args.auto_next)}'
                  '（每回合至少 30 帧才会落盘）', flush=True)

        def advance_layout():
            nonlocal layout, layout_idx
            layout_idx = (layout_idx + 1) % len(layout_list)
            layout = layout_list[layout_idx]
            print(f'TELEOP_LAYOUT layout={layout}（{layout_idx + 1}/{len(layout_list)}）重建场景…', flush=True)
            prepare_episode()
            reset_targets_from_state()

        def save_and_continue(label=None) -> bool:
            """保存一回合；返回 True 表示已达到 --episodes，应该退出。"""
            nonlocal saved_total
            finish_episode(save=True, label=label)
            saved_total += 1
            print(f'TELEOP_SESSION saved={saved_total}'
                  f' target={"∞" if not args.episodes else args.episodes}', flush=True)
            if args.episodes and saved_total >= args.episodes:
                print('TELEOP_SESSION_DONE 已达到 --episodes，结束采集会话', flush=True)
                return True
            if args.auto_next:
                advance_layout()
            else:
                prepare_episode()
                reset_targets_from_state()
            return False
        deadline = time.time() + args.seconds if args.seconds > 0 else None
        period = 1.0 / max(args.hz, 1.0)
        next_tick = time.time() + period
        last_report = time.time()

        while app.is_running():
            app.update()
            now = time.time()
            if now >= next_tick:
                next_tick = now + period
                if K is not None:
                    if take_edge(KEY_PREV, 'prev'):
                        active = (active - 1) % len(channels)
                        print(f'TELEOP_ACTIVE={active}:{channels[active]}', flush=True)
                    if take_edge(KEY_NEXT, 'next'):
                        active = (active + 1) % len(channels)
                        print(f'TELEOP_ACTIVE={active}:{channels[active]}', flush=True)
                    if take_edge(KEY_H, 'help'):
                        print(help_line, flush=True)
                    if take_edge(KEY_P, 'print'):
                        print('TELEOP_STATE ' + ' '.join(
                            f'{n}={v:+.3f}' for n, v in zip(DOF_NAMES, read_state())), flush=True)
                    if take_edge(KEY_N, 'next_layout'):
                        advance_layout()
                    if args.record and take_edge(KEY_S, 'save'):
                        if save_and_continue():
                            break
                    if args.record and take_edge(KEY_G, 'save_success'):
                        if save_and_continue(label=True):
                            break
                    if args.record and take_edge(KEY_B, 'save_fail'):
                        if save_and_continue(label=False):
                            break
                    if args.record and take_edge(KEY_D, 'discard'):
                        finish_episode(save=False)
                        prepare_episode()
                        reset_targets_from_state()
                    if take_edge(KEY_R, 'reset'):
                        print('TELEOP_RESET', flush=True)
                        prepare_episode()
                        reset_targets_from_state()
                    jog = (float(consume(KEY_MINUS, 'jog-')) - float(consume(KEY_EQUAL, 'jog+')))
                    if jog:
                        if ee_mode:                              # 笛卡尔通道：xyz / yaw / 夹爪
                            k = active % 5
                            if k == 4:                           # 夹爪
                                ee_off[active] = float(np.clip(ee_off[active] + jog * args.grip_step, 0.0, 1.0))
                                tgt[6 if active < 5 else 13] = ee_off[active]
                            elif k == 3:                         # 偏航
                                ee_off[active] = float(np.clip(ee_off[active] + jog * args.joint_step, -1.57, 1.57))
                            else:                                # 平移(m)
                                ee_off[active] = float(np.clip(ee_off[active] + jog * args.joint_step, -0.6, 0.6))
                        elif active % 7 == 6:                    # 关节模式：夹爪
                            tgt[active] = float(np.clip(tgt[active] + jog * args.grip_step, 0.0, 1.0))
                        else:                                    # 关节模式：手臂关节
                            hand = 0 if active < 7 else 1
                            idx = active % 7
                            lo, hi = limits[hand]
                            tgt[active] = float(np.clip(tgt[active] + jog * args.joint_step, lo[idx], hi[idx]))
                # 每个控制周期下发一次绝对关节目标（与 25Hz 数据集标签同频）
                if ee_mode:
                    apply_ik_targets()
                act = make_action()
                if args.record:
                    # 与官方 datagen 循环同样的顺序：先采样（触发录制）→ 记录命令 → 执行
                    env.get_obs_batch(env_idx_list=[0])
                    env.datagen.note_commanded(0, act)
                env.take_action(act)
                if args.record and getattr(env, 'end_flag', [False])[0] and 'auto_saved' not in already:
                    already.add('auto_saved')
                    print('TELEOP_NOTICE 回合结束（任务判定），自动保存', flush=True)
                    if save_and_continue():
                        break
                if getattr(env, 'end_flag', [False])[0] and 'end_notice' not in already:
                    already.add('end_notice')
                    print('TELEOP_NOTICE 回合已结束（任务成功/失败或步数用尽），动作不再生效；按 r 重置场景',
                          flush=True)

            if time.time() - last_report > 5:
                cur = read_state()
                line = ('TELEOP_STATE ' + ' '.join(f'{n}={v:+.3f}' for n, v in zip(DOF_NAMES, cur))
                        + '  |  target ' + ' '.join(f'{n}={v:+.3f}' for n, v in zip(DOF_NAMES, tgt))
                        + f'  active={DOF_NAMES[active]}')
                try:  # 权威状态：与写进 HDF5 state/* 的同源（obs_manager）
                    obs = env.obs_manager.get_obs(env_idx_list=[0])[0]
                    st = obs.get('state') or {}
                    o = np.concatenate([np.asarray(st[k], dtype=float).reshape(-1) for k in
                                        ('left_arm_joint_state', 'left_ee_joint_state',
                                         'right_arm_joint_state', 'right_ee_joint_state')])
                    line += '  |  obs ' + ' '.join(f'{v:+.3f}' for v in o)
                except Exception as exc:  # noqa: BLE001
                    line += f'  |  obs_error={type(exc).__name__}:{exc}'
                if ee_mode:
                    line += ('  |  ee_off ' + ' '.join(f'{n}={v:+.3f}' for n, v in zip(EE_NAMES, ee_off))
                             + (f'  ik_fail={ik_fail[0]}' if ik_fail[0] else ''))
                if args.record and 0 in env.datagen.episodes:
                    line += f'  rec_frames={len(env.datagen.episodes[0].states)} saved={saved_total}'
                line += (f'  end_flag={list(getattr(env, "end_flag", []))}'
                         f' cnt={list(getattr(env, "take_action_cnt", []))}')
                print(line, flush=True)
                last_report = time.time()
            if deadline is not None and time.time() > deadline:
                print('TELEOP_SECONDS_ELAPSED', flush=True)
                break
    except Exception:
        import traceback
        print('TELEOP_EXCEPTION', flush=True)
        traceback.print_exc()
        return 1
    finally:
        print('TELEOP_CLOSING', flush=True)
        if env is not None:
            try:
                env.close()
            except Exception:  # noqa: BLE001
                pass
        app.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
