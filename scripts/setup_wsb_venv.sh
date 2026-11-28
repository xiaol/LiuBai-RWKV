#!/usr/bin/env bash
# One venv for every WildSongBench-protocol scorer in tools/wsb/score.py (aarch64 host: the bundle's own x86-64 uv/vLLM
# environments cannot be installed). Built like /root/envs/qwen-asr-venv: system-site venv on rwkv_py312 (torch 2.6 cu128,
# locally built), extra packages --no-deps at the WSB bundle's pinned versions (configs/metrics.installed.lock.txt) where an
# aarch64 wheel exists, so pip never touches torch.
set -euo pipefail
V=${WSB_VENV:-/root/envs/wsb-venv}
PY=/root/anaconda3/envs/rwkv_py312/bin/python
source /root/envs/env_rwkv >/dev/null 2>&1 || true
[ -x $V/bin/python ] || $PY -m venv --system-site-packages $V
$V/bin/pip install -q --no-deps \
  transformers==4.57.6 tokenizers==0.22.2 huggingface-hub==0.36.2 accelerate==1.12.0 \
  qwen-asr==0.0.6 nagisa==0.2.11 soynlp==0.0.493 dynet38==2.2 cython \
  muq==0.1.0 x-clip==0.14.4 nnaudio==0.3.4 easydict==1.13 beartype ftfy wcwidth torchaudio==2.6.0 torchvision==0.21.0 \
  g2p-en==2.1.0 pypinyin==0.55.0 nltk==3.9.4 distance==0.1.3 inflect==7.5.0 typeguard more-itertools \
  gin-config==0.5.0 lightning==2.6.5 lightning-utilities==0.15.3 torchmetrics==1.9.0 \
  sentence-transformers==5.1.2 omar-rq==0.2.1 \
  submitit cloudpickle
# g2p_en calls nltk.download() at import if its data is not on the nltk path (hangs offline): use the bundle's nltk_data
export NLTK_DATA=/models/rwkv-music/evalers/wsb_metrics/evaluation_models/nltk_data HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
timeout 600 $V/bin/python - <<'EOF'
import importlib
for m in ["qwen_asr", "transformers", "muq", "g2p_en", "pypinyin", "nltk", "gin", "lightning", "sentence_transformers",
          "x_clip", "nnAudio", "omar_rq", "torchaudio", "librosa", "soundfile", "safetensors", "yaml", "einops"]:
    x = importlib.import_module(m); print(f"{m:24s} {getattr(x, '__version__', '?')}")
import torch; print("torch", torch.__version__, torch.cuda.is_available())
EOF
