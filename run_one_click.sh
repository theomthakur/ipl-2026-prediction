#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Virtual environment not found at .venv."
  echo "Create it first: python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt"
  exit 1
fi

"${PYTHON_BIN}" src/data/prepare_real_ipl_data.py
"${PYTHON_BIN}" src/train_model.py
"${PYTHON_BIN}" src/predict_ipl_2026.py --simulations 5000
"${PYTHON_BIN}" -m streamlit run src/ui/app.py
