#!/usr/bin/env bash
# 一键：打补丁 + 安装工作流到 ComfyUI
set -euo pipefail
COMFY="${1:-$HOME/comfy-anime/ComfyUI}"
HERE="$(cd "$(dirname "$0")" && pwd)"

[ -d "$COMFY/comfy" ] || { echo "不是 ComfyUI 目录: $COMFY"; exit 1; }

echo "== 打补丁"
python3 "$HERE/patches/apply_patches.py" --comfyui "$COMFY" --apply

echo "== 安装工作流"
mkdir -p "$COMFY/user/default/workflows"
cp -v "$HERE/workflows/"*.json "$COMFY/user/default/workflows/"

echo
echo "完成。请重启 ComfyUI："
echo "  cd \"$(dirname "$COMFY")\" && EXTRA_ARGS=\"--fast-disk --disable-pinned-memory --cache-none\" ./start_comfyui.sh"
