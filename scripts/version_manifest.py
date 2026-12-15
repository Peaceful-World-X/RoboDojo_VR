"""Record deployed source, native binaries, image and environment versions."""
from pathlib import Path
import hashlib
import json
import platform
import subprocess

ROOT=Path(__file__).resolve().parents[1]


def main():
    files={}
    for directory in ['vr','scripts','config','host_input','docker','tests','docs']:
        for path in (ROOT/directory).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts:
                files[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    for name in ['README.md','vr.sh','.gitignore','.dockerignore']:
        files[name]=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    manifest={'component':'robodojo-vr-dev','version':'0.1.0','architecture':platform.machine(),
              'host_root':str(ROOT),'source_files':files,
              'image':subprocess.check_output(['docker','image','inspect','robodojo-vr-dev:0.1.0','--format','{{.Id}}'],text=True).strip(),
              'git_commit':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
              'base_image_id':json.loads((ROOT/'config/deployment.json').read_text())['base_image_id'],
              'assets_included':False,'base_image_included':False,
              'host_runtime':json.loads((ROOT/'reports/host-runtime.json').read_text()),
              'driver':subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],text=True).strip(),
              'autostart':False,'real_headset_validation':'pending'}
    if (ROOT/'reports/simulation-runtime.json').exists():
        manifest['simulation_runtime']=json.loads((ROOT/'reports/simulation-runtime.json').read_text())
    manifest['input_receiver']='separate_process_with_bounded_latest_shared_memory'
    (ROOT/'reports/versions.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in manifest.items() if k!='source_files'},ensure_ascii=False))


if __name__=='__main__':
    main()
