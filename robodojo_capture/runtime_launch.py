"""Container bootstrap with no workstation-specific Python fallbacks."""
import argparse
import os
from pathlib import Path
import runpy
import sys
from runtime_assets import prepare

p=argparse.ArgumentParser(add_help=False)
p.add_argument('--repo',required=True);p.add_argument('--assets',required=True)
# 容器内被执行的入口脚本（默认录制器；gui-view 用 gui_view.py）
p.add_argument('--script',default='sim_collect.py')
args,remaining=p.parse_known_args()
repo=Path(args.repo).resolve()
prepare(repo,args.assets)
os.environ['EXP_PATH']=str(repo/'third_party/IsaacLab/apps')
os.environ['ROBODOJO_SIM_REPO']=str(repo)
sys.path[:0]=[str(repo),str(repo/'XPolicyLab'),str(repo/'third_party/curobo')]+[
 str(repo/'third_party/IsaacLab/source'/x) for x in ['isaaclab','isaaclab_assets','isaaclab_tasks','isaaclab_rl']]
os.chdir(repo)
sys.argv=[str(Path(__file__).with_name(args.script)),'--repo',str(repo)]+remaining
runpy.run_path(sys.argv[0],run_name='__main__')
