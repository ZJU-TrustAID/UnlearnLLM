#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="${HUB_CONDA_ENV:-unlearning-toolkit}"
PYTHON_VERSION="${HUB_PYTHON_VERSION:-3.11}"

if ! command -v conda >/dev/null 2>&1; then
    echo "conda is required; install Miniconda or Anaconda first" >&2
    exit 1
fi

if conda env list | awk 'NF && $1 !~ /^#/ {print $1}' | grep -Fx -- "$ENV_NAME" >/dev/null; then
    echo "Using existing Conda environment: $ENV_NAME"
else
    echo "[hub-stage] 3"
    conda create -n "$ENV_NAME" "python=$PYTHON_VERSION" -y
fi

echo "[hub-stage] 4"
conda run --no-capture-output -n "$ENV_NAME" python -m pip install --no-input -e "$PROJECT_ROOT[model,train,test]" "rouge-score>=0.1.2" "scipy>=1.10"
echo "[hub-stage] 5"
conda run --no-capture-output -n "$ENV_NAME" python -m pip check
conda run --no-capture-output -n "$ENV_NAME" python -c "import torch, transformers, datasets, peft, unlearning_toolkit; print('CUDA available:', torch.cuda.is_available())"
