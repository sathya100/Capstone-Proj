#!/bin/bash
# Double-click to run RxGuard at http://localhost:8501 (first run installs libraries, a few minutes).
cd "$(dirname "$0")" || exit 1
echo "== RxGuard =="
PY=""
for c in python3.13 python3.12 python3.11 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then
  if command -v conda >/dev/null 2>&1; then
    echo "No Python 3.11+ found; creating a conda environment (python 3.12)..."
    conda create -y -p ./.conda-env python=3.12 >/dev/null && PY="./.conda-env/bin/python"
  else
    echo "Python 3.11 or newer is needed. Install it from https://www.python.org/downloads/ and run this again."
    read -r -p "Press Enter to close."; exit 1
  fi
fi
echo "Using $($PY --version) ($PY)"
if [ ! -x .venv/bin/python ]; then
  echo "Creating virtual environment..."
  "$PY" -m venv .venv || { echo "Could not create .venv"; read -r -p "Press Enter to close."; exit 1; }
fi
source .venv/bin/activate
# (re)install libraries on the first run and whenever requirements.txt changes
REQ_HASH="$(shasum requirements.txt | cut -d' ' -f1)"
if [ ! -f .venv/.installed ] || [ "$(cat .venv/.installed 2>/dev/null)" != "$REQ_HASH" ]; then
  echo "Installing libraries (first run, or requirements changed)..."
  python -m pip install --upgrade pip -q
  python -m pip install -r requirements.txt && echo "$REQ_HASH" > .venv/.installed || { echo "Install failed - see the messages above."; read -r -p "Press Enter to close."; exit 1; }
fi
echo "Starting RxGuard at http://localhost:8501  (close this window or press Ctrl+C to stop)"
python -m streamlit run streamlit_app.py --server.port 8501
