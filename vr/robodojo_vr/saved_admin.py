"""List or delete saved episodes from the command line.

    ./vr-teleop.sh saved
    ./vr-teleop.sh watch 2
    ./vr-teleop.sh drop
    ./vr-teleop.sh drop 2
    ./vr-teleop.sh drop run
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .index_lock import index_lock

INDEXES = ("meta.jsonl", "interrupted.jsonl")


def run_stamp(path):
    parts = path.name.split("_")
    serial = int(parts[4]) if len(parts) > 4 and parts[4].isdigit() else 0
    return (parts[2], parts[3], serial)


def run_dirs(root):
    found = []
    if not root.is_dir():
        return found
    for path in root.iterdir():
        parts = path.name.split("_")
        if (path.is_dir() and len(parts) >= 4 and parts[0] == "vr" and parts[1] in ("record", "trial")
                and len(parts[2]) == 8 and parts[2].isdigit() and len(parts[3]) == 6 and parts[3].isdigit()
                and "_作废" not in path.name):
            found.append(path)
    return sorted(found, key=run_stamp)


def read_index(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_index(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def episodes(run):
    rows = []
    for name in INDEXES:
        for row in read_index(run / name):
            item = dict(row)
            item["_index"] = name
            rows.append(item)
    return rows


def seed_of(row):
    scene = row.get("scene_key") or {}
    if isinstance(scene, dict) and scene.get("seed_dir") is not None:
        return scene["seed_dir"]
    if row.get("seed") is not None:
        return row["seed"]
    return "?"


def describe(number, row):
    if row.get("interrupted"):
        state = "中断"
    elif row.get("success"):
        state = "成功"
    else:
        state = "失败"
    return (f"{number}  {state}  {row.get('task', '?')}  种子 {seed_of(row)}  "
            f"布局 {row.get('layout_id', '?')}  {row.get('frames', '?')} 帧")


def video_file(run, row, camera):
    relative = (row.get("videos") or {}).get(camera)
    if relative:
        return run / relative
    return run / "episodes" / str(row.get("episode_id")) / f"{camera}.mp4"


def newest(root):
    found = run_dirs(root)
    return found[-1] if found else None


def resolve_run(root, name):
    if name is None:
        run = newest(root)
        if run is None:
            raise SystemExit(f"还没有采集目录：{root}")
        return run
    if "/" in name or name in (".", "..") or name.startswith("."):
        raise SystemExit("只写采集目录名，例如 vr_record_20261021_145622")
    path = root / name
    if not path.is_dir():
        raise SystemExit(f"没有这次采集：{name}")
    return path


def container_running(run_name):
    if shutil.which("docker") is None:
        return False
    try:
        result = subprocess.run(["docker", "ps", "--format", "{{.Names}}"],
                                capture_output=True, text=True, timeout=8)
    except subprocess.TimeoutExpired:
        raise SystemExit("确认仿真状态超时。整次改名请先停掉仿真，或直接再开始一次新采集。")
    if result.returncode != 0:
        raise SystemExit("确认仿真状态失败。整次改名请先停掉仿真，或直接再开始一次新采集。")
    return f"rdvr-dev-{run_name}" in result.stdout.split()


def show(root, name):
    run = resolve_run(root, name)
    rows = episodes(run)
    print(f"采集目录：{run}")
    if not rows:
        print("这次还没有保存的数据。")
        earlier = [item for item in run_dirs(root) if item != run and episodes(item)]
        if earlier:
            previous = earlier[-1]
            print(f"上一次有数据：{previous.name}，共 {len(episodes(previous))} 条。")
            print(f"查看：./vr-teleop.sh saved {previous.name}")
        return 0
    for number, row in enumerate(rows, 1):
        print(describe(number, row))
    print("看第 N 条视频：./vr-teleop.sh watch N")
    print("删刚刚保存的一条：./vr-teleop.sh drop")
    print("删第 N 条：./vr-teleop.sh drop N")
    print("这次整份不要了：./vr-teleop.sh drop run")
    return 0


def select_row(rows, selector):
    if selector in (None, "last"):
        saved = [(number, row) for number, row in enumerate(rows, 1) if row.get("_index") == "meta.jsonl"]
        if saved:
            return saved[-1]
        if rows:
            return len(rows), rows[-1]
        raise SystemExit("这次还没有保存的数据。")
    if selector.isdigit():
        number = int(selector)
        if number < 1 or number > len(rows):
            raise SystemExit(f"没有第 {selector} 条。先执行 ./vr-teleop.sh saved 看编号。")
        return number, rows[number - 1]
    matches = [(number, row) for number, row in enumerate(rows, 1) if str(row.get("episode_id", "")).startswith(selector)]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise SystemExit(f"没有编号是 {selector} 的数据。先执行 ./vr-teleop.sh saved 看编号。")
    print(f"{selector} 对应多条，请用编号：")
    for number, row in matches:
        print(describe(number, row))
    raise SystemExit(1)


def delete_episode(run, row):
    episode_id = row["episode_id"]
    with index_lock(run):
        for relative in (Path("episodes") / episode_id, Path(".pending") / episode_id):
            folder = run / relative
            if folder.exists():
                shutil.rmtree(folder)
        removed = False
        for name in INDEXES:
            path = run / name
            current = read_index(path)
            kept = [item for item in current if item.get("episode_id") != episode_id]
            if len(kept) != len(current):
                write_index(path, kept)
                removed = True
        if not removed:
            raise SystemExit("清单里已经没有这条。")


def retire_run(run):
    if container_running(run.name):
        raise SystemExit(
            f"仿真正在使用 {run.name}。\n"
            "整次重采直接再执行 ./vr-teleop.sh start --record，新数据会进入新文件夹。")
    destination = run.with_name(run.name + "_作废")
    number = 2
    while destination.exists():
        destination = run.with_name(f"{run.name}_作废{number}")
        number += 1
    log = run.parent / f"{run.name}.log"
    run.rename(destination)
    if log.is_file():
        log.rename(destination.parent / f"{destination.name}.log")
    print(f"已改名为：{destination}")
    print("再开始采集会进入新文件夹。")


def open_video(path):
    if not os.environ.get("DISPLAY") or shutil.which("xdg-open") is None:
        return False
    subprocess.Popen(["xdg-open", str(path)], stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    return True


def watch(root, selector, name):
    if name is None and selector and (selector.startswith("vr_record_") or selector.startswith("vr_trial_")):
        raise SystemExit("先写编号，例如 ./vr-teleop.sh watch 2")
    run = resolve_run(root, name)
    rows = episodes(run)
    if not rows:
        raise SystemExit(f"这次还没有保存的数据：{run.name}")
    number, row = select_row(rows, selector)
    print(describe(number, row))
    labels = (("cam_head", "头相机"), ("cam_left_wrist", "左手"), ("cam_right_wrist", "右手"))
    opened = False
    for camera, label in labels:
        path = video_file(run, row, camera)
        if not path.is_file():
            print(f"{label}：没有视频")
            continue
        print(f"{label}：{path}")
        if camera == "cam_head":
            opened = open_video(path)
    if opened:
        print(f"已打开头相机。看完要删这条：./vr-teleop.sh drop {number}" + (f" {run.name}" if name else ""))
        return 0
    print("到这台机器的桌面终端里执行同一条命令，会直接打开头相机。")
    return 0


def drop(root, selector, name):
    if name is None and selector and (selector.startswith("vr_record_") or selector.startswith("vr_trial_")):
        name = selector
        selector = "last"
    run = resolve_run(root, name)
    if selector == "run":
        retire_run(run)
        return 0
    rows = episodes(run)
    if not rows:
        print(f"这次还没有保存的数据：{run.name}")
        print("整次重采直接再执行 ./vr-teleop.sh start --record，新数据会进入新文件夹。")
        return 1
    number, row = select_row(rows, selector)
    text = describe(number, row)
    delete_episode(run, row)
    print(f"已删除：{text}")
    print(f"其余数据仍在：{run}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="列出或删除已保存的采集")
    parser.add_argument("--root", type=Path, required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    listed = sub.add_parser("saved")
    listed.add_argument("run", nargs="?")
    preview = sub.add_parser("watch")
    preview.add_argument("selector")
    preview.add_argument("run", nargs="?")
    remove = sub.add_parser("drop")
    remove.add_argument("selector", nargs="?", default="last")
    remove.add_argument("run", nargs="?")
    args = parser.parse_args(argv)
    if args.command == "saved":
        return show(args.root, args.run)
    if args.command == "watch":
        return watch(args.root, args.selector, args.run)
    return drop(args.root, args.selector, args.run)


if __name__ == "__main__":
    sys.exit(main())
