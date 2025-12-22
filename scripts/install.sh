#!/usr/bin/env bash
set -e

python -m pip install --upgrade pip

# Keep numpy compatible with older torch wheels
python -m pip install "numpy<2.0"

# Pin torch/cu118 (known-good with your prior PyG wheels)
python -m pip install torch==2.0.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install PyG binary extensions that enable NeighborSampler
python -m pip install torch-scatter torch-sparse torch-cluster torch-spline-conv pyg-lib \
  -f https://data.pyg.org/whl/torch-2.0.0+cu118.html

# Install torch-geometric after extensions
python -m pip install torch-geometric

# Install the rest of your python deps
python -m pip install -r requirements.txt

# Install your package
python -m pip install -e .

# Verify backends
python - <<'PY'
import torch
print("torch:", torch.__version__, "cuda:", torch.version.cuda)
import pyg_lib, torch_sparse
print("pyg-lib OK, torch-sparse OK")
PY
