"""Prepare the isolated image's source and read-only assets before Isaac starts."""
import argparse
import os
from pathlib import Path
import runpy
import sys

sys.path.insert(0, "/opt/capture")
from runtime_assets import prepare

p = argparse.ArgumentParser(add_help=False)
p.add_argument("--repo", default="/workspace/RoboDojo")
p.add_argument("--assets", default="/assets")
args, remaining = p.parse_known_args()
repo = Path(args.repo).resolve()
prepare(repo, args.assets)
os.environ["EXP_PATH"] = str(repo / "third_party/IsaacLab/apps")
os.environ["ROBODOJO_SIM_REPO"] = str(repo)
sys.path[:0] = ["/opt/robodojo-vr", str(repo), str(repo / "XPolicyLab"), str(repo / "third_party/curobo")] + [
    str(repo / "third_party/IsaacLab/source" / name)
    for name in ("isaaclab", "isaaclab_assets", "isaaclab_tasks", "isaaclab_rl")]
os.chdir(repo)
sys.argv = ["/opt/robodojo-vr/runner.py", "--repo", str(repo), *remaining]
runpy.run_path(sys.argv[0], run_name="__main__")
