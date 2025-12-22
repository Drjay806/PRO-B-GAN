#!/usr/bin/env bash
set -e

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# -----------------------------
# Install PyG accelerator wheels
# Required for NeighborLoader/NeighborSampler:
# - pyg-lib OR torch-sparse (we install both)
# Must match the current torch + CUDA build
# -----------------------------
python - <<'PY'
import re
import torch

torch_ver = torch.__version__.split("+")[0]  # e.g., "2.4.1"
cuda_ver = torch.version.cuda                # e.g., "12.1" or None

if cuda_ver is None:
    tag = "cpu"
else:
    # "12.1" -> "cu121", "11.8" -> "cu118"
    tag = "cu" + re.sub(r"\.", "", cuda_ver)

url = f"https://data.pyg.org/whl/torch-{torch_ver}+{tag}.html"
print(url)
PY

PYG_WHL_URL=$(python - <<'PY'
import re
import torch
torch_ver = torch.__version__.split("+")[0]
cuda_ver = torch.version.cuda
if cuda_ver is None:
    tag = "cpu"
else:
    tag = "cu" + re.sub(r"\.", "", cuda_ver)
print(f"https://data.pyg.org/whl/torch-{torch_ver}+{tag}.html")
PY
)

# Install PyG binary extensions matched to Torch+CUDA
python -m pip install --no-cache-dir \
  pyg-lib torch-scatter torch-sparse torch-cluster torch-spline-conv \
  -f "${PYG_WHL_URL}"

# Ensure torch-geometric is installed after the extensions
python -m pip install --no-cache-dir torch-geometric

# Install your package
python -m pip install -e .

.
