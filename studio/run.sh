#!/usr/bin/env bash
# Local 4090:  ./run.sh
# On a server: HOST=0.0.0.0 PORT=7860 STUDIO_TOKEN=... ./run.sh
set -euo pipefail
STUDIO="$(cd "$(dirname "$0")" && pwd)"
# studio sits at <root>/src/studio (the repo) or <root>/studio (beside a checkout)
SRC=""
d="$STUDIO"
while [[ -n "$d" && "$d" != "/" ]]; do
  if [[ -f "$d/tools/gen_song.py" ]]; then SRC="$d"; break; fi
  if [[ -f "$d/src/tools/gen_song.py" ]]; then SRC="$d/src"; break; fi
  d="$(dirname "$d")"
done
if [[ -z "$SRC" ]]; then
  echo "cannot find tools/gen_song.py above ${STUDIO}" >&2
  exit 1
fi
ROOT="$(dirname "$SRC")"
export PYTHONPATH="${SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export MSVAE_DIR="${MSVAE_DIR:-${ROOT}/msvae}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export STUDIO_CKPT="${STUDIO_CKPT:-${ROOT}/ckpt/M_ema_s340000.pt}"
if [[ -z "${STUDIO_DATA:-}" ]]; then
  if [[ -d /run/media/xiaol/B214449214445C0B/rwkv_music ]]; then
    export STUDIO_DATA="/run/media/xiaol/B214449214445C0B/rwkv_music/studio"
  else
    export STUDIO_DATA="${STUDIO}/data"
  fi
fi
mkdir -p "${STUDIO_DATA}"
if [[ -n "${STUDIO_PYTHON:-}" ]]; then
  PY="${STUDIO_PYTHON}"
elif [[ -x "${ROOT}/venv/v/bin/python" ]]; then
  PY="${ROOT}/venv/v/bin/python"
elif [[ -x "${SRC}/venvs/yue2/bin/python" ]]; then
  PY="${SRC}/venvs/yue2/bin/python"
else
  echo "no python found; set STUDIO_PYTHON" >&2
  exit 1
fi
exec "${PY}" "${STUDIO}/server.py"
