"""Prepare a private runtime asset view without modifying the supplied assets."""
import argparse
import json
import os
from pathlib import Path
import shutil


def prepare(repo, assets):
    repo, assets = Path(repo).resolve(), Path(assets).resolve()
    for name in ('Robots', 'Object', 'Eval_Layout'):
        if not (assets/name).is_dir():
            raise ValueError(f'Missing asset directory: {assets/name}')
    target = repo/'Assets'
    if target.exists() or target.is_symlink():
        if target.resolve() == assets:
            raise ValueError('Runtime repository must not link directly to original Assets; use a staged copy')
        if not (target/'.capture-runtime.json').is_file():
            raise ValueError(f'Refusing to overwrite existing Assets: {target}')
        recorded = json.loads((target/'.capture-runtime.json').read_text())
        if recorded['source'] != str(assets):
            raise ValueError('Asset source changed; use a fresh container/runtime')
        return recorded
    target.mkdir()
    for child in assets.iterdir():
        if child.name == 'Robots':
            shutil.copytree(child, target/'Robots', symlinks=False)
        else:
            (target/child.name).symlink_to(child, target_is_directory=child.is_dir())
    import yaml
    patched=[]
    for folder in (target/'Robots').iterdir():
        if not folder.is_dir():
            continue
        template=folder/'curobo_tmp.yml'
        config=folder/'curobo.yml'
        if not template.exists() and not config.exists():
            continue
        text=(template if template.exists() else config).read_text()
        text=text.replace('${ASSETS_PATH}', str(repo))
        data=yaml.safe_load(text)
        def rewrite(obj):
            if isinstance(obj,dict):return {k:rewrite(v) for k,v in obj.items()}
            if isinstance(obj,list):return [rewrite(v) for v in obj]
            if isinstance(obj,str):
                marker='/Assets/Robots/'
                if marker in obj and obj.startswith('/'):
                    return str(target/'Robots')+'/'+obj.split(marker,1)[1]
            return obj
        config.write_text(yaml.safe_dump(rewrite(data),sort_keys=False))
        patched.append(str(config.relative_to(repo)))
    recorded={'source':str(assets),'robot_configs':patched,'asset_source_modified':False}
    (target/'.capture-runtime.json').write_text(json.dumps(recorded,indent=2))
    return recorded

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',required=True);p.add_argument('--assets',required=True)
    args=p.parse_args()
    print(json.dumps(prepare(args.repo,args.assets),indent=2))
