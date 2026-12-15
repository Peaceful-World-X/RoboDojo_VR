"""Host-side launcher. Uses only Python's standard library; never needs Isaac on host."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys

ROOT=Path(__file__).resolve().parent


def load_config(path):
    path=Path(path).resolve();c=json.loads(path.read_text())
    for name in ('bundle','assets','output','cache') + (('graphics',) if c.get('graphics') else ()):
        c[name]=str((path.parent/Path(c[name])).resolve())
    if not isinstance(c.get('gpu'),int) or c['gpu']<0:raise ValueError('gpu must be a nonnegative integer')
    return c


def checks(c):
    rows=[]
    def check(name,ok,detail):rows.append({'check':name,'ok':bool(ok),'detail':detail})
    check('docker',shutil.which('docker'), 'Docker with NVIDIA Container Toolkit is required')
    for name in ['bundle','assets']:
        check(name,Path(c[name]).is_dir(),c[name])
    repo=Path(c['bundle'])/'RoboDojo'
    for f in ['src/eval_client/datagen.py','scripts/internal/task_inventory.py','env_cfg/arx_x5_xbrain_smoke.yml']:
        check(f,(repo/f).is_file(),str(repo/f))
    for d in ['Robots','Object','Eval_Layout/RoboDojo/arx_x5']:
        check('assets/'+d,(Path(c['assets'])/d).is_dir(),str(Path(c['assets'])/d))
    if shutil.which('docker'):
        p=subprocess.run(['docker','image','inspect',c['image']],capture_output=True,text=True)
        check('image',p.returncode==0,c['image'])
    if shutil.which('nvidia-smi'):
        p=subprocess.run(['nvidia-smi','--query-gpu=index,name,memory.free,driver_version','--format=csv,noheader,nounits','-i',str(c['gpu'])],capture_output=True,text=True)
        if p.returncode==0:
            parts=[x.strip() for x in p.stdout.strip().split(',')]
            check('gpu_memory',len(parts)>=4 and int(parts[2])>=c.get('minimum_free_mib',9000),p.stdout.strip())
            check('rtx_gpu','RTX' in parts[1], 'Isaac camera rendering requires an RTX GPU; '+parts[1])
        else:check('gpu',False,p.stderr.strip())
    else:check('gpu',False,'nvidia-smi not found')
    return rows


def docker_command(c,args):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,100}',args.run):raise ValueError('Invalid run name')
    if not re.fullmatch(r'[A-Za-z0-9_]+',args.task):raise ValueError('Invalid task name')
    if args.purpose=='training' and args.seed<100:raise ValueError('Use training seed >=100')
    repo=Path(c['bundle'])/'RoboDojo'
    if not (repo/'task/RoboDojo/tasks'/f'{args.task}.py').is_file():raise ValueError('Unknown task')
    if args.mode=='gui' and not os.environ.get('DISPLAY'):raise ValueError('GUI requires host DISPLAY and Xauthority')
    cmd=['docker','run','--rm','--name','rdcapture-'+args.run,'--gpus','all','--ipc=host',
         '--env','NVIDIA_VISIBLE_DEVICES=all','--env','NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display','--env','ACCEPT_EULA=Y',
         '--env','OMNI_KIT_ACCEPT_EULA=YES','--env','OMNI_KIT_ALLOW_ROOT=1',
         '--env','PYTHONNOUSERSITE=1','--env','PYTHONDONTWRITEBYTECODE=1',
         '--env','ROBODOJO_SIM_REPO=/workspace/RoboDojo',
         '--env','ROBODOJO_SIM_FALLBACKS=',
         '--mount',f"type=bind,src={c['assets']},dst=/assets,readonly",
         '--mount',f"type=bind,src={c['output']},dst=/output",
         '--mount',f"type=bind,src={c['cache']},dst=/root/.cache",
         '--mount',f'type=bind,src={ROOT},dst=/opt/capture,readonly',
         '--workdir','/workspace/RoboDojo',
         # The NVIDIA runtime must always be selected: with the plain default runtime,
         # docker only injects compute libraries and the Vulkan/GL userspace the RTX
         # renderer needs is missing, which surfaces as ERROR_INCOMPATIBLE_DRIVER.
         '--runtime=nvidia']
    if c.get('graphics'):
        graphics=Path(c['graphics']).resolve()
        if not (graphics/'etc/vulkan/icd.d/nvidia_icd.json').is_file():
            raise ValueError('graphics runtime lacks NVIDIA Vulkan ICD')
        cmd+=['--mount',f'type=bind,src={graphics},dst=/opt/robodojo-graphics,readonly',
              '--env','VK_DRIVER_FILES=/opt/robodojo-graphics/etc/vulkan/icd.d/nvidia_icd.json',
              '--env','VK_ICD_FILENAMES=/opt/robodojo-graphics/etc/vulkan/icd.d/nvidia_icd.json',
              '--env','LD_LIBRARY_PATH=/opt/robodojo-graphics/usr/lib/x86_64-linux-gnu:/opt/robodojo-graphics/usr/lib64:/opt/robodojo-graphics/usr/lib:/usr/local/cuda/lib64']
    if args.mode=='gui':
        auth=Path(os.environ.get('XAUTHORITY',str(Path.home()/'.Xauthority')))
        if not auth.is_file():raise ValueError('Set XAUTHORITY to an existing X11 authorization file')
        # Xauthority entries are FamilyLocal: the client matches them against its own
        # hostname, so the container must run under the host's hostname or no cookie is
        # sent and X refuses the connection ("Authorization required...").
        cmd+=['--hostname',socket.gethostname(),
              '--env','DISPLAY='+os.environ['DISPLAY'],'--env','XAUTHORITY=/tmp/capture.xauth',
              '--mount','type=bind,src=/tmp/.X11-unix,dst=/tmp/.X11-unix',
              '--mount',f'type=bind,src={auth.resolve()},dst=/tmp/capture.xauth,readonly']
    if not re.fullmatch(r'\d+(,\d+)*',args.layouts):raise ValueError('layouts must be comma-separated nonnegative IDs')
    if getattr(args,'command','') not in ('view','teleop') and args.max_frames<30:raise ValueError('max-frames must be at least 30')
    if getattr(args,'replay',None):
        replay=Path(args.replay).resolve()
        if not replay.is_file() or replay.suffix not in ['.npy','.npz']:raise ValueError('Replay must be an existing npy/npz file')
        cmd+=['--mount',f'type=bind,src={replay},dst=/replay{replay.suffix},readonly']
    script={'view':'gui_view.py','teleop':'gui_teleop.py'}.get(getattr(args,'command',''),'sim_collect.py')
    experience=(c.get('gui_experience') or 'isaaclab.python.rendering.kit') if args.mode=='gui' else c.get('experience','isaaclab.python.headless.rendering.kit')
    cmd+=['--mount',f"type=bind,src={c['cache']}/ov-data,dst=/root/.local/share/ov/data",
          '--entrypoint',c['sim_python'],c['image'],'-u','/opt/capture/runtime_launch.py',
          '--repo','/workspace/RoboDojo','--assets','/assets','--output','/output/'+args.run,
          '--script',script,
          '--task',args.task,'--seed',str(args.seed),'--layouts',args.layouts,
          '--purpose',args.purpose,'--max-frames',str(args.max_frames),
          '--device',f"cuda:{c['gpu']}",'--enable_cameras',
          '--experience',experience,
          '--kit_args','--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera --/renderer/multiGpu/enabled=false' + (' --/app/extensions/registryEnabled=false' if c.get('offline_extensions') else '')]
    if script in ('gui_view.py','gui_teleop.py'):
        for opt in ('seconds','camera','step','joint_step','grip_step','hz'):
            val=getattr(args,opt,None)
            if val not in (None,'',0,0.0):
                cmd+=['--'+opt.replace('_','-'),str(val)]
        if getattr(args,'record',False):
            cmd+=['--record']
        if script=='gui_teleop.py':
            if getattr(args,'ee',False):cmd+=['--ee']
            if getattr(args,'auto_next',False):cmd+=['--auto-next']
            for opt in ('episodes','first_layout'):
                val=getattr(args,opt,None)
                if val not in (None,0,-1):
                    cmd+=['--'+opt.replace('_','-'),str(val)]
    if getattr(args,'replay',None):cmd+=['--action-source','replay','--replay','/replay'+Path(args.replay).suffix]
    if args.mode=='headless':cmd+=['--headless']
    if args.no_planner:cmd+=['--no-planner']
    return cmd


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default=str(ROOT/'config.json'))
    sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('doctor')
    build=sub.add_parser('build');build.add_argument('--dry-run',action='store_true')
    collect=sub.add_parser('collect')
    collect.add_argument('--task',required=True);collect.add_argument('--seed',type=int,required=True)
    collect.add_argument('--layouts',default='0');collect.add_argument('--run',required=True)
    collect.add_argument('--purpose',choices=['diagnostic','training'],default='diagnostic')
    collect.add_argument('--max-frames',type=int,default=100)
    collect.add_argument('--mode',choices=['headless','gui'],default='headless')
    collect.add_argument('--replay',help='Optional absolute joint trajectory .npy/.npz; otherwise holds current joints')
    collect.add_argument('--no-planner',action='store_true')
    collect.add_argument('--dry-run',action='store_true')
    view=sub.add_parser('view')
    view.add_argument('--task',required=True);view.add_argument('--seed',type=int,required=True)
    view.add_argument('--layouts',default='7',help='取第一个ID作为场景布局')
    view.add_argument('--run',help='仅用于日志名；默认自动生成')
    view.add_argument('--seconds',type=float,default=0,help='0 = 一直显示直到关闭窗口')
    view.add_argument('--camera',default='',help='要显示的相机 prim 路径；默认自动选 head')
    view.add_argument('--step',type=int,default=0,help='每 N 次 update 推进一次物理（0=只渲染）')
    view.add_argument('--dry-run',action='store_true')
    tele=sub.add_parser('teleop')
    tele.add_argument('--task',required=True);tele.add_argument('--seed',type=int,required=True)
    tele.add_argument('--layouts',default='7')
    tele.add_argument('--run',help='仅用于日志名；默认自动生成')
    tele.add_argument('--seconds',type=float,default=0,help='0 = 一直运行直到关闭窗口')
    tele.add_argument('--camera',default='',help='视口相机（默认 head）')
    tele.add_argument('--step',type=int,default=0,help='接受但不用')
    tele.add_argument('--joint-step',type=float,default=0.01,help='每周期关节点动量(rad)')
    tele.add_argument('--grip-step',type=float,default=0.03,help='每周期夹爪点动量(归一化)')
    tele.add_argument('--hz',type=float,default=25.0,help='控制频率')
    tele.add_argument('--record',action='store_true',help='录制遥操数据')
    tele.add_argument('--ee',action='store_true',help='笛卡尔(IK)模式')
    tele.add_argument('--episodes',type=int,default=0,help='保存N个回合后结束')
    tele.add_argument('--auto-next',action='store_true',help='保存后自动切下一个layout')
    tele.add_argument('--first-layout',type=int,default=-1,help='起始layout覆盖')
    tele.add_argument('--dry-run',action='store_true')
    args=p.parse_args();c=load_config(args.config)
    if args.command in ('view','teleop'):
        # 查看器复用 collect 的容器装配：GUI experience + 相机使能，不录制
        args.purpose='diagnostic';args.max_frames=0;args.replay=None;args.mode='gui'
        args.no_planner=True
        if not args.run:args.run=args.command+'_'+__import__('time').strftime('%Y%m%d_%H%M%S')
    if args.command=='doctor':
        rows=checks(c);print(json.dumps(rows,indent=2));return 0 if all(x['ok'] for x in rows) else 1
    if args.command=='build':
        bundle=Path(c['bundle'])
        if not (bundle/'RoboDojo').is_dir():raise ValueError('Stage source bundle first')
        cmd=['docker','build','--file',str(ROOT/'Dockerfile.sim'),'--build-arg','ACCEPT_EULA=Y','--tag',c['image'],str(bundle)]
        if not args.dry_run:
            if c.get('accept_eula') is not True:raise ValueError('Set accept_eula=true after accepting NVIDIA Isaac Sim terms')
            tool=bundle/'robodojo_capture'
            if tool.exists():
                expected={x.relative_to(ROOT):x for x in ROOT.rglob('*') if x.is_file() and '__pycache__' not in x.parts}
                actual={x.relative_to(tool):x for x in tool.rglob('*') if x.is_file() and '__pycache__' not in x.parts}
                if set(expected)!=set(actual) or any(expected[k].read_bytes()!=actual[k].read_bytes() for k in expected):
                    raise ValueError('Build context tools differ; use a fresh staged bundle')
            else:
                shutil.copytree(ROOT,tool,ignore=shutil.ignore_patterns('__pycache__','.venv','output','cache','bundle','dist'))
                import hashlib
                manifest_path=bundle/'manifest.json'
                manifest=json.loads(manifest_path.read_text())
                for item in sorted(tool.rglob('*')):
                    if item.is_file():
                        manifest['files'].append({'path':item.relative_to(bundle).as_posix(),
                            'size':item.stat().st_size,'sha256':hashlib.sha256(item.read_bytes()).hexdigest()})
                manifest_path.write_text(json.dumps(manifest,indent=2))
    else:
        cmd=docker_command(c,args)
        if not args.dry_run:
            if c.get('accept_eula') is not True:raise ValueError('Set accept_eula=true after accepting NVIDIA Isaac Sim terms')
            if (Path(c['output'])/args.run).exists():raise ValueError('Run output already exists')
            rows=checks(c)
            if not all(r['ok'] for r in rows):
                print(json.dumps(rows,indent=2));return 1
            for key in ['output','cache']:Path(c[key]).mkdir(parents=True,exist_ok=True)
            (Path(c['cache'])/'ov-data').mkdir(parents=True,exist_ok=True)
    print(json.dumps({'command':cmd,'dry_run':args.dry_run},indent=2),flush=True)
    if args.dry_run:return 0
    if args.command in ('collect','view','teleop'):
        log=Path(c['output'])/(args.run+'.log')
        with log.open('x') as f:
            result=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
        print('Log:',log)
        if result.returncode:return result.returncode
        if args.command in ('view','teleop'):return 0
        meta=Path(c['output'])/args.run/'meta.jsonl'
        if not meta.is_file() or not meta.read_text().strip():
            print('ERROR: no recorded metadata; startup exit 0 is not collection success',file=sys.stderr);return 2
        return 0
    return subprocess.call(cmd)

if __name__=='__main__':
    try:sys.exit(main())
    except (ValueError,FileNotFoundError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr);sys.exit(2)
