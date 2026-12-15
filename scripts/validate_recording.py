"""Validate official-compatible HDF5, raw VR timing, and all three videos."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "robodojo_capture"))
from data_tools import validate_file, inside


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--require-motion", action="store_true")
    args = p.parse_args()
    import h5py
    import numpy as np
    result = {"run": str(args.run), "episodes": [], "passed": True}
    rows = [json.loads(line) for line in (args.run / "meta.jsonl").read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("No completed episodes")
    for record in rows:
        path = inside(args.run, record["hdf5"])
        item = {"episode_id": record["episode_id"], **validate_file(path, record["frames"])}
        with h5py.File(path, "r") as handle:
            raw = [json.loads(text) for text in handle["debug/vr/frames_json"].asstr()[:]]
            if len(raw) != record["frames"]:
                raise ValueError("Raw VR frame count mismatch")
            for row in raw:
                packet = row["input"]
                if packet["episode_id"] != record["episode_id"]:
                    raise ValueError("Old episode input recorded")
                if row["observation_monotonic_ns"] < packet["received_monotonic_ns"]:
                    raise ValueError("Inconsistent host timestamps")
                if packet["source"] != record["source"]:
                    raise ValueError("Mixed input source")
            for side in ("left", "right"):
                values = np.asarray([row["controller"][side]["actual_joint"] for row in raw])
                item[side + "_joint_range_rad"] = np.ptp(values, axis=0).tolist()
                if args.require_motion and max(item[side + "_joint_range_rad"]) < .003:
                    raise ValueError("Synthetic motion did not move the " + side + " arm")
                item[side + "_ik_status_counts"] = {status: sum(row["controller"][side]["ik_status"] == status for row in raw)
                    for status in {row["controller"][side]["ik_status"] for row in raw}}
        item["videos"] = {}
        for cam, name in record["videos"].items():
            video = inside(args.run, name)
            probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                "-show_entries", "stream=nb_read_frames,width,height,r_frame_rate", "-of", "json", str(video)], text=True))
            stream = probe["streams"][0]
            if int(stream["nb_read_frames"]) != record["frames"] or (stream["width"], stream["height"]) != (640, 480):
                raise ValueError("Video frame count/shape mismatch: " + cam)
            subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-f", "null", "-"], check=True, stdout=subprocess.DEVNULL)
            item["videos"][cam] = stream
        result["episodes"].append(item)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
