#!/bin/bash
# Rebuild venvs/msvae_shim: MuQ and its pure-python deps symlinked out of a separate msvae venv, plus a torchvision stub
# (x_clip.visual_ssl imports torchvision.transforms at import time; MuQ never uses it, and the msvae-venv torchvision 0.21
# binary does not load under the trainer's torch 2.10). vae/msvae.py puts the shim on sys.path itself.
# usage: bash scripts/setup_msvae_shim.sh [MSVAE_VENV]   (default /root/envs/msvae-venv, built from requirements/msvae.txt)
set -e
cd "$(dirname "$0")/.."
VENV=${1:-/root/envs/msvae-venv}
# resolve each package through the venv's own interpreter: on the old host einops / lazy_loader / librosa came from the
# base conda env the venv inherits (include-system-site-packages), not from the venv's site-packages
mkdir -p venvs/msvae_shim/torchvision
for p in beartype easydict einops ftfy lazy_loader librosa muq nnAudio wcwidth x_clip; do
  d=$("$VENV/bin/python" -c "import os, $p; print(os.path.dirname($p.__file__))") ||
    { echo "$p not importable from $VENV: install requirements/msvae.txt there first" >&2; exit 1; }
  ln -sfn "$d" "venvs/msvae_shim/$p"
done
cat > venvs/msvae_shim/torchvision/__init__.py <<'EOF'
# stub: x_clip.visual_ssl imports torchvision.transforms at import time; MuQ never uses it (the msvae-venv torchvision 0.21
# binary does not load under torch 2.10)
import types, sys
transforms = types.ModuleType("torchvision.transforms"); sys.modules["torchvision.transforms"] = transforms
EOF
echo "venvs/msvae_shim rebuilt from $VENV"
