#!/usr/bin/env bash
# Create the `shorepred` conda environment and install all dependencies.

set -euo pipefail

ENV_NAME="${1:-shorepred}"

conda create -y -n "$ENV_NAME" python=3.10
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

# Install PyTorch first so the CUDA build is resolved before the other packages.
# Adjust the index URL to match your CUDA version.
pip install torch==2.5.0 --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt

echo
echo "Environment '$ENV_NAME' is ready. Activate it with:"
echo "  conda activate $ENV_NAME"
