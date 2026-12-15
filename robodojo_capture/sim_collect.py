"""Single-environment recorder using the official RoboDojo task/config lifecycle."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def main():
    from isaaclab.app import AppLauncher
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--repo',required=True,type=Path)
    parser.add_argument('--task',required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--layouts',required=True,help='SeedManager enumeration IDs, comma separated')
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--purpose',choices=['diagnostic','training'],default='diagnostic')
    parser.add_argument('--action-source',choices=['hold','replay'],default='hold')
    parser.add_argument('--replay',type=Path)
    parser.add_argument('--max-frames',type=int,default=100)
    parser.add_argument('--no-planner',action='store_true')
    AppLauncher.add_app_launcher_args(parser)
    args=parser.parse_args()
    if args.output.exists():parser.error('Output exists; choose a new run directory')
    if args.max_frames<30:parser.error('At least 30 action frames are required for recorder acceptance')
    if args.purpose=='training' and args.seed<100:
        parser.error('Training collection requires a separately prepared seed >=100; official seeds are diagnostic only')
    if args.action_source=='replay' and not args.replay:
        parser.error('--replay is required for replay')
    args.output.mkdir(parents=True)
    repo=args.repo.resolve()
    os.environ['ROBODOJO_RUN_ID']=args.output.name
    sys.path[:0]=[str(repo),str(repo/'XPolicyLab'),str(repo/'third_party/curobo')]
    app=AppLauncher(args).app
    env=None;results=[];started=time.time()
    try:
        # Kit can import an unrelated generic utils module during app startup.
        import importlib.util
        for name in tuple(sys.modules):
            if name=='utils' or name.startswith('utils.'):
                del sys.modules[name]
        spec=importlib.util.spec_from_file_location('utils',repo/'utils/__init__.py',submodule_search_locations=[str(repo/'utils')])
        module=importlib.util.module_from_spec(spec);sys.modules['utils']=module;spec.loader.exec_module(module)
        from omegaconf import OmegaConf
        from utils.load_file import load_yaml
        from utils.pipeline_utils import process_config,process_randomization
        from src.eval_client.eval_env import create_eval_env
        ev=load_yaml(str(repo/'env_cfg/arx_x5_xbrain_smoke.yml'))
        ev.update(task_name=args.task,num_envs=1,device_id=int(args.device.split(':')[-1]),
                  eval_batch=False,policy_name='capture',additional_info='capture',seed=args.seed,
                  physx_monitor_enabled=False,datagen={'enabled':True,'out_dir':str(args.output),
                  'action_source':args.action_source,'replay_path':str(args.replay) if args.replay else None,
                  'max_frames':args.max_frames,'save_videos':True})
        cfg=OmegaConf.create({'sim':load_yaml(str(repo/'env_cfg/sim'/f"{ev['config']['sim']}.yml")),
          'scene':load_yaml(str(repo/'env_cfg/scene/default.yml')),
          'robot':load_yaml(str(repo/'env_cfg/robot/dual_x5.yml')),
          'camera':load_yaml(str(repo/'env_cfg/camera/camera_config.yml')),
          'task_env':load_yaml(str(repo/'task/RoboDojo/config'/f'{args.task}.yml')),
          'eval_cfg':ev,'deploy_cfg':{'policy_name':'capture','port':0}})
        cfg=process_randomization(cfg);cfg,_=process_config(cfg,task_name=args.task)
        cfg.camera.default_frequency=25;cfg.sim.seed=[0];cfg.sim.scene.num_envs=1
        if args.no_planner:
            if any(r.get('type')=='support' for r in cfg.robot.robots):
                raise ValueError('Support-arm tasks require planner; remove --no-planner')
            for robot in cfg.robot.robots:robot.need_planner=False
        (args.output/'config.json').write_text(json.dumps(vars(args),default=str,indent=2))
        (args.output/'resolved_config.json').write_text(json.dumps(OmegaConf.to_container(cfg,resolve=True),indent=2))
        # Results go under output rather than requiring writes into source code.
        os.chdir(args.output)
        env=create_eval_env(cfg,app)
        for layout in [int(x) for x in args.layouts.split(',')]:
            source=Path(env.seed_manager.seed_info[layout]['scene_layout'])
            raw=source.read_bytes()
            record={'layout_id':layout,'seed':args.seed,'task':args.task,'purpose':args.purpose,
                    'layout_file':source.name,'layout_sha256':hashlib.sha256(raw).hexdigest()}
            (args.output/f'layout_{layout}.json').write_bytes(raw)
            begun=time.time()
            try:
                env.reset(seed=[layout]);env.run_eval()
                record.update(success=bool(env.success[0]),completed=True,wall_s=time.time()-begun)
            except Exception as exc:
                record.update(completed=False,error=f'{type(exc).__name__}: {exc}',wall_s=time.time()-begun)
                results.append(record)
                raise
            else:results.append(record)
            finally:
                (args.output/'collection.json').write_text(json.dumps({'results':results,'wall_s':time.time()-started},indent=2))
                env.close()
        meta=args.output/'meta.jsonl'
        if not meta.is_file() or not meta.read_text().strip():
            raise RuntimeError('Simulator exited without a recorded episode; inspect logs and rejected metadata')
    finally:
        if env is not None:env.close()
        app.close()

if __name__=='__main__':main()
