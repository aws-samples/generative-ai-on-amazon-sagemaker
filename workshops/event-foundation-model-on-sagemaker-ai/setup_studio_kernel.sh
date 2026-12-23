#!/bin/bash
# Creates the "Python 3.12 (pragma)" kernel in SageMaker Studio JupyterLab.
# @remote requires the same Python version in the notebook and in the job image (PyTorch 2.8 DLC = Python 3.12).
# Usage (JupyterLab terminal, from this folder):  bash setup_studio_kernel.sh
set -euo pipefail
ENV="$HOME/.conda/envs/pragma"
if [ ! -x "$ENV/bin/python" ]; then
  micromamba create -y -q -p "$ENV" -c conda-forge python=3.12 pip
fi
"$ENV/bin/pip" install -q -r "$(dirname "$0")/requirements.txt" ipykernel
"$ENV/bin/python" -m ipykernel install --user --name pragma --display-name "Python 3.12 (pragma)"
echo "ok: select the 'Python 3.12 (pragma)' kernel in the notebooks"
