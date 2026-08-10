#!/bin/bash
#
# Create the conda environment for Mediator Learning.
#
# Usage:
#   bash env.sh                # create the environment
#   bash env.sh --recreate         # delete an existing environment of the same name first
#   bash env.sh --cuda=cpu         # CPU-only build of PyTorch
#   bash env.sh --name=my-env      # use a different environment name
#
set -e

ENV_NAME="mediator"
CUDA_TAG="cu121"
RECREATE=0
for arg in "$@"; do
    case "$arg" in
        --recreate) RECREATE=1 ;;
        --name=*)   ENV_NAME="${arg#*=}" ;;
        --cuda=*)   CUDA_TAG="${arg#*=}" ;;
        *) echo "Unknown option: $arg"; exit 1 ;;
    esac
done

echo "===================================================================="
echo "Building the [${ENV_NAME}] environment (PyTorch 2.2.2/ ${CUDA_TAG})"
echo "===================================================================="

# --------------------------------------------------------------------
# 1. Ignore packages installed in the user site directory, which often
#    shadow the environment and cause hard-to-debug import errors.
# --------------------------------------------------------------------
echo "--> [1/4] Isolating the environment from ~/.local"
export PYTHONNOUSERSITE=1

# --------------------------------------------------------------------
# 2. Create and activate the environment
# --------------------------------------------------------------------
echo "--> [2/4] Creating the conda environment"
source "$(conda info --base)/etc/profile.d/conda.sh"

if conda info --envs | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    if [ "${RECREATE}" -eq 1 ]; then
        echo "    Removing the existing environment '${ENV_NAME}' (--recreate)"
        conda env remove -n "${ENV_NAME}" -y
    else
        echo "    Environment '${ENV_NAME}' already exists."
        echo "    Re-run with --recreate to rebuild it, or use --name=<other>."
        exit 1
    fi
fi

conda create -n "${ENV_NAME}" python=3.10 -y
conda activate "${ENV_NAME}"

# --------------------------------------------------------------------
# 3. Dependencies
# --------------------------------------------------------------------
echo "--> [3/4] Installing PyTorch 2.2.2 and the remaining dependencies"
if [ "${CUDA_TAG}" = "cpu" ]; then
    pip install torch==2.2.2 --no-cache-dir
else
    pip install torch==2.2.2 \
        --index-url "https://download.pytorch.org/whl/${CUDA_TAG}" --no-cache-dir
fi

pip install "numpy>=1.24,<2.0" \
            "pandas>=2.0" \
            "tqdm>=4.65" \
            "requests>=2.31" \
            "sentence-transformers>=3.0" --no-cache-dir

# --------------------------------------------------------------------
# 4. Health check
# --------------------------------------------------------------------
echo "--> [4/4] Verifying the installation"
python - <<'PYTHON'
import torch
print('PyTorch          :', torch.__version__)
print('CUDA available   :', torch.cuda.is_available())
print('Compiled against : CUDA', torch.version.cuda)

import numpy
import pandas
print('NumPy / pandas   :', numpy.__version__, '/', pandas.__version__)

try:
    import sentence_transformers  # noqa: F401
    print('sentence-transformers: available (semantic score matches the paper)')
except ImportError:
    print('sentence-transformers: MISSING -- the semantic score will use a fallback')
PYTHON

echo "===================================================================="
echo "Done. Activate the environment with: conda activate ${ENV_NAME}"
echo "Next steps:"
echo "  cd src && python cameo.py"
echo "  python data_utils.py --regions ME EUR"
echo "  python train_mediator.py --dataset ME"
echo "===================================================================="
