#!/usr/bin/env bash
# 从原始交付快照恢复本地依赖，保留仓库中已存在的文件。
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
source_bundle=${1:?Usage: scripts/restore_dependencies.sh /path/to/robodojo-vr-collection.bundle}
snapshot=6a61a1a8bedb76837a3098d05e80f81e067c2806
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git clone --quiet --bare --branch main -- "$source_bundle" "$tmp/source.git"
if [[ $(git -C "$tmp/source.git" rev-parse HEAD) != "$snapshot" ]]; then
    echo "交付快照版本不匹配，未写入项目。" >&2
    exit 1
fi
git -C "$tmp/source.git" archive "$snapshot" -- \
    bundle/RoboDojo/third_party bundle/RoboDojo/XPolicyLab \
    vr/fonts host_source/XRoboToolkit-PC-Service |
    tar -x --skip-old-files -C "$root"
printf '%s\n' '已恢复第三方源码和字体。仍需提供原生 SDK 动态库、仿真资产与基础镜像。'
