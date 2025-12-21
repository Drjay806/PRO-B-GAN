from __future__ import annotations

import json
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


Triples = np.ndarray  # shape [N, 3] int64


class TripletDataset(Dataset):
    def __init__(self, triples: Triples):
        self.triples = triples

    def __len__(self) -> int:
        return self.triples.shape[0]

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.from_numpy(self.triples[idx])


def load_triples(path: str) -> np.ndarray:
    df = pd.read_csv(path)
    cols = list(df.columns)
    # Accept common variants: H,R,T or h,r,t
    if set(["H", "R", "T"]).issubset(cols):
        h, r, t = df["H"].values, df["R"].values, df["T"].values
    elif set(["h", "r", "t"]).issubset(cols):
        h, r, t = df["h"].values, df["r"].values, df["t"].values
    else:
        # fallback: first 3 columns
        h, r, t = df.iloc[:, 0].values, df.iloc[:, 1].values, df.iloc[:, 2].values
    triples = np.stack([h, r, t], axis=1).astype(np.int64)
    return triples


def load_embedding(path: str, expected_dim: int) -> torch.Tensor:
    if path.endswith(".pt"):
        x = torch.load(path, map_location="cpu")
        if isinstance(x, dict) and "emb" in x:
            x = x["emb"]
        if not isinstance(x, torch.Tensor):
            raise ValueError(f"Unsupported .pt embedding format: {path}")
        x = x.float()
    elif path.endswith(".npy"):
        x = torch.from_numpy(np.load(path)).float()
    else:
        raise ValueError(f"Unsupported embedding format: {path}")

    if x.dim() != 2:
        raise ValueError(f"Embedding must be 2D [N,D], got {tuple(x.shape)}")
    if x.shape[1] != expected_dim:
        raise ValueError(f"Embedding dim mismatch. expected {expected_dim}, got {x.shape[1]}")
    return x


def compute_num_entities_relations(*triple_arrays: np.ndarray) -> Tuple[int, int]:
    max_ent = -1
    max_rel = -1
    for arr in triple_arrays:
        if arr is None or arr.size == 0:
            continue
        max_ent = max(max_ent, int(arr[:, 0].max()), int(arr[:, 2].max()))
        max_rel = max(max_rel, int(arr[:, 1].max()))
    return max_ent + 1, max_rel + 1


def build_true_tails_map(triples: np.ndarray) -> Dict[Tuple[int, int], np.ndarray]:
    """
    Map (h,r) -> sorted unique tails that are true in the given triple set.
    Used for filtered negatives and filtered eval.
    """
    m: Dict[Tuple[int, int], List[int]] = {}
    for h, r, t in triples:
        key = (int(h), int(r))
        if key not in m:
            m[key] = []
        m[key].append(int(t))
    out: Dict[Tuple[int, int], np.ndarray] = {}
    for k, v in m.items():
        out[k] = np.unique(np.array(v, dtype=np.int64))
    return out


def load_meta(path: str) -> Dict[str, Any]:
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return {}

