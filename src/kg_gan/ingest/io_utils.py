from __future__ import annotations
import os
import json
import csv
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

def read_tsv_triples(path: str) -> np.ndarray:
    df = pd.read_csv(path, sep="\t", header=None, dtype=str)
    if df.shape[1] < 3:
        raise ValueError(f"Expected at least 3 columns in {path}")
    return df.iloc[:, :3].values

def write_csv_triples(path: str, triples: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["h", "r", "t"])
        for h, r, t in triples:
            w.writerow([int(h), int(r), int(t)])

def save_json(path: str, obj: Dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

def save_txt_lines(path: str, lines: List[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for i, s in enumerate(lines):
            f.write(f"{i}\t{s}\n")

def save_tensor_pt(path: str, x: torch.Tensor) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(x, path)

def save_npy(path: str, x: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, x)

def project_to_dim(x: torch.Tensor, out_dim: int) -> torch.Tensor:
    if x.dim() != 2:
        raise ValueError("Expected 2D embeddings")
    if x.size(1) == out_dim:
        return x
    proj = torch.nn.Linear(x.size(1), out_dim, bias=False)
    with torch.no_grad():
        torch.nn.init.xavier_uniform_(proj.weight)
    return proj(x)

def copytree_if_missing(src: str, dst: str) -> None:
    import shutil
    if os.path.exists(dst):
        return
    shutil.copytree(src, dst)
