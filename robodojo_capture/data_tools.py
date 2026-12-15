"""Validate raw RoboDojo recordings and export official-compatible LeRobot v2.1."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

KEYS=('left_arm_joint_states','left_ee_joint_states','right_arm_joint_states','right_ee_joint_states')
CAMERAS=('cam_head','cam_left_wrist','cam_right_wrist')


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def inside(root,name):
    p=(root/name).resolve()
    if not p.is_relative_to(root.resolve()):raise ValueError('Recording path escapes run directory')
    return p


def inspect_run(run):
    run=Path(run).resolve()
    meta=run/'meta.jsonl'
    if not meta.exists():raise ValueError(f'Missing {meta}')
    rows=[json.loads(line) for line in meta.read_text().splitlines() if line.strip()]
    strict={}
    if (run/'experiment.json').exists():
        for r in json.loads((run/'experiment.json').read_text()).get('results',[]):
            strict[r['layout_id']]=r.get('physical_pass')
    for row in rows:
        row['path']=str(inside(run,row['hdf5']))
        row['run']=str(run)
        row['physical_pass']=strict.get(row['layout_id'])
    return rows


def validate_file(path,expected_frames=None):
    import cv2
    import h5py
    import numpy as np
    with h5py.File(path,'r') as h:
        arrays=[]
        for group in ['state','action']:
            parts=[]
            for k in KEYS:
                a=h[f'{group}/{k}'][:]
                width=6 if 'arm_joint' in k else 1
                if a.ndim!=2 or a.shape[1]!=width:raise ValueError(f'{group}/{k}: invalid shape {a.shape}')
                parts.append(a)
            a=np.concatenate(parts,axis=1)
            if not np.isfinite(a).all():raise ValueError(f'{group}: nonfinite values')
            arrays.append(a)
        state,action=arrays;n=len(state)
        if n<30:raise ValueError('Fewer than 30 frames; diagnostic only')
        if expected_frames is not None and expected_frames!=n:raise ValueError('Metadata frame count mismatch')
        if action.shape!=state.shape or state.shape!=(n,14):raise ValueError('Expected matching (T,14) arrays')
        if not np.array_equal(action[:-1],state[1:]) or not np.array_equal(action[-1],state[-1]):
            raise ValueError('Action is not next-state aligned with repeated terminal state')
        instruction=h['instructions'].asstr()[:].tolist()
        if not instruction or not all(isinstance(s,str) and s.strip() for s in instruction):raise ValueError('Empty instruction')
        images=0
        for camera in CAMERAS:
            buffers=h[f'vision/{camera}/colors']
            if len(buffers)!=n:raise ValueError(f'{camera}: frame count mismatch')
            for encoded in buffers:
                image=cv2.imdecode(np.frombuffer(bytes(encoded),dtype=np.uint8),cv2.IMREAD_COLOR)
                if image is None or image.shape!=(480,640,3):raise ValueError(f'{camera}: corrupt/wrong-size image at {images}')
                images+=1
        if 'debug/commanded_joint_target' in h:
            command=h['debug/commanded_joint_target'][:]
            if command.ndim!=2 or command.shape[1]!=14 or not np.isfinite(command).all():raise ValueError('Invalid command diagnostics')
        return {'frames':n,'images_decoded':images,'instruction':instruction[0],'state_shape':[n,14],'action_shift_exact':True}


def selected(row,mode):
    if mode=='all':return True
    if row.get('success') is not True:return False
    return mode=='task-success' or row.get('physical_pass') is True


def validate_runs(runs,output,mode):
    output=Path(output)
    if output.exists():raise ValueError('Output exists; refusing overwrite')
    output.mkdir(parents=True)
    records=[];accepted=[]
    for run in runs:
        for row in inspect_run(run):
            try:
                if row.get('fps')!=25:raise ValueError('Expected raw metadata fps=25; irregular data must be aligned before export')
                row['validation']=validate_file(row['path'],row.get('frames'))
                row['sha256']=digest(row['path']);row['valid']=True
                row['selected']=selected(row,mode)
                if row['selected']:accepted.append(row.copy())
                else:row['selection_reason']='No true physical_pass evidence' if mode=='strict' else 'Task not successful'
            except Exception as exc:
                row.update(valid=False,selected=False,error=f'{type(exc).__name__}: {exc}')
            records.append(row)
    report={'schema_version':1,'selection':mode,'episodes':len(records),'valid':sum(r['valid'] for r in records),
            'accepted':len(accepted),'frames':sum(r.get('validation',{}).get('frames',0) for r in records),'records':records}
    (output/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    (output/'accepted.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in accepted))
    print(json.dumps({k:v for k,v in report.items() if k!='records'},indent=2))
    return 0 if records and all(r['valid'] for r in records) else 1


def convert(manifest,repo,output):
    output=Path(output).resolve();repo=Path(repo).resolve()
    if output.exists():raise ValueError('Dataset output exists')
    rows=[json.loads(l) for l in Path(manifest).read_text().splitlines() if l.strip()]
    if not rows:raise ValueError('No accepted recordings; nothing to convert')
    for row in rows:
        if not row.get('valid') or not row.get('selected'):raise ValueError('Manifest is not from successful validation/select')
        if digest(row['path'])!=row['sha256']:raise ValueError('Recording hash changed after validation')
    sys.path.insert(0,str(repo))
    spec=importlib.util.spec_from_file_location('official_converter',repo/'XPolicyLab/scripts/transform_lerobot_v21_format.py')
    converter=importlib.util.module_from_spec(spec);spec.loader.exec_module(converter)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from importlib.metadata import version
    if version('lerobot')!='0.3.2':raise ValueError('Use lerobot==0.3.2 for the v2.1 converter')
    official_names=[f'{side}_joint_{i}' for side in ('left','right') for i in range(7)]
    features={k:{'dtype':'float32','shape':(14,),'names':[official_names]} for k in ['observation.state','action']}
    # Current official RoboDojo v2.1 ships three cameras. The upstream
    # converter's cam_wrist is an all-black placeholder, so keep it out of the
    # exported schema instead of declaring a fourth dummy stream.
    converter.CAMERA_CANDIDATES.pop('cam_wrist',None)
    if set(converter.CAMERA_CANDIDATES)!={'cam_high','cam_left_wrist','cam_right_wrist'}:
        raise ValueError(f"Unexpected camera set: {sorted(converter.CAMERA_CANDIDATES)}")
    for camera in converter.CAMERA_CANDIDATES:
        features[f'observation.images.{camera}']={'dtype':'video','shape':(3,480,640),'names':['channels','height','width']}
    output.parent.mkdir(parents=True,exist_ok=True)
    dataset=LeRobotDataset.create(repo_id=output.name,root=output,fps=25,robot_type='unified_robot',
        features=features,use_videos=True,image_writer_processes=0,image_writer_threads=4,video_backend='pyav')
    for i,row in enumerate(rows):
        converter.convert_one(Path(row['path']),dataset,'RoboDojo','v1.0',[7,7],[7,7])
        print(f'Converted {i+1}/{len(rows)}',flush=True)
    (output/'source_manifest.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))


def check_loader(output):
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    p=Path(output);info=json.loads((p/'meta/info.json').read_text())
    if info['codebase_version']!='v2.1' or info['fps']!=25:raise ValueError('Expected LeRobot v2.1 at 25 FPS')
    ds=LeRobotDataset(p.name,root=p,delta_timestamps={'action':[i/25 for i in range(50)]},video_backend='pyav')
    episodes=[json.loads(l) for l in (p/'meta/episodes.jsonl').read_text().splitlines()]
    start=0;checks=[]
    for episode in episodes:
        n=episode['length']
        for index in [start,start+n//2,start+n-1]:
            row=ds[index]
            assert tuple(row['action'].shape)==(50,14)
            assert tuple(row['observation.state'].shape)==(14,)
            assert torch.isfinite(row['action']).all() and torch.isfinite(row['observation.state']).all()
            for cam in ['cam_high','cam_left_wrist','cam_right_wrist']:
                assert tuple(row[f'observation.images.{cam}'].shape)==(3,480,640)
            assert row['task'].strip()
            checks.append({'index':index,'task':row['task'],'passed':True})
        start+=n
    assert start==len(ds)==info['total_frames'] and len(episodes)==info['total_episodes']
    report={'loader':'lerobot.datasets.LeRobotDataset (not the giga_datasets wrapper)',
            'frames':len(ds),'episodes':len(episodes),'fps':25,'checks':checks}
    destination=p/'loader_acceptance.json'
    if destination.exists():raise ValueError('loader_acceptance.json exists; refusing overwrite')
    destination.write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps(report,ensure_ascii=False,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    x=sub.add_parser('inspect');x.add_argument('runs',nargs='+')
    for name in ['validate','select']:
        x=sub.add_parser(name);x.add_argument('runs',nargs='+');x.add_argument('--output',required=True)
        x.add_argument('--selection',choices=['all','task-success','strict'],default='task-success')
    x=sub.add_parser('convert');x.add_argument('--manifest',required=True);x.add_argument('--repo',required=True);x.add_argument('--output',required=True)
    x=sub.add_parser('check-loader');x.add_argument('dataset')
    a=p.parse_args()
    if a.command=='inspect':
        print(json.dumps([r for run in a.runs for r in inspect_run(run)],ensure_ascii=False,indent=2));return 0
    if a.command in ['validate','select']:return validate_runs(a.runs,a.output,a.selection)
    if a.command=='convert':convert(a.manifest,a.repo,a.output)
    else:check_loader(a.dataset)
    return 0

if __name__=='__main__':
    try:sys.exit(main())
    except Exception as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}',file=sys.stderr);sys.exit(2)
