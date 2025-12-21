from __future__ import annotations

import json
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


Triples = np.ndarray  # [N,3] int64


class TripletDataset(Dataset):
    def __init__(self, triples: Triples):
        self.triples = triples

    def __len__(self) -> int:
        return int(self.triples.shape[0])

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.from_numpy(self.triples[idx])


def load_triples(path: str) -> Triples:
    df = pd.read_csv(path)
    cols = set(df.columns)

    if {"H", "R", "T"}.issubset(cols):
        h, r, t = df["H"].to_numpy(), df["R"].to_numpy(), df["T"].to_numpy()
    elif {"h", "r", "t"}.issubset(cols):
        h, r, t = df["h"].to_numpy(), df["r"].to_numpy(), df["t"].to_numpy()
    else:
        h, r, t = df.iloc[:, 0].to_numpy(), df.iloc[:, 1].to_numpy(), df.iloc[:, 2].to_numpy()

    return np.stack([h, r, t], axis=1).astype(np.int64)


def load_meta(path: str) -> Dict[str, Any]:
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return {}


def load_embedding(path: str, expected_dim: int) -> torch.Tensor:
    if path.endswith(".pt"):
        x = torch.load(path, map_location="cpu")
        if isinstance(x, dict) and "emb" in x:
            x = x["emb"]
        if not isinstance(x, torch.Tensor):
            raise ValueError(f"Unsupported .pt format: {path}")
        x = x.float()
    elif path.endswith(".npy"):
        x = torch.from_numpy(np.load(path)).float()
    else:
        raise ValueError(f"Unsupported embedding format: {path}")

    if x.ndim != 2 or x.shape[1] != expected_dim:
        raise ValueError(f"Embedding shape mismatch: got {tuple(x.shape)} expected (*,{expected_dim})")
    return x


def load_node_types(path: str, num_entities: int) -> np.ndarray:
    x = np.load(path).astype(np.int64)
    if x.ndim != 1 or x.shape[0] != num_entities:
        raise ValueError("node_types must be 1D of length num_entities")
    return x


def compute_num_entities_relations(*triple_arrays: Triples) -> Tuple[int, int]:
    max_ent = -1
    max_rel = -1
    for arr in triple_arrays:
        if arr is None or arr.size == 0:
            continue
        max_ent = max(max_ent, int(arr[:, 0].max()), int(arr[:, 2].max()))
        max_rel = max(max_rel, int(arr[:, 1].max()))
    return max_ent + 1, max_rel + 1


def build_true_tails_map(triples: Triples) -> Dict[Tuple[int, int], np.ndarray]:
    m: Dict[Tuple[int, int], list[int]] = {}
    for h, r, t in triples:
        key = (int(h), int(r))
        m.setdefault(key, []).append(int(t))
    out: Dict[Tuple[int, int], np.ndarray] = {}
    for k, v in m.items():
        out[k] = np.unique(np.asarray(v, dtype=np.int64))
    return out
