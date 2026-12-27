#!/bin/sh
set -eu
cd "$(dirname "$0")"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HOME="$PWD/data/live_home"
mkdir -p "$HOME"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
if [ "${1:-}" = "--test" ]; then
    exec .venv/bin/python smoke_ui.py
fi
exec .venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8517 --server.headless true --browser.gatherUsageStats false --server.fileWatcherType none
