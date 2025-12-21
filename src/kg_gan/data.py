from __future__ import annotations

from typing import Dict, List, Tuple, Any
import os
import pandas as pd
import torch
from torch.utils.data import Dataset


Triples = List[Tuple[int, int, int]]


class TripletDataset(Dataset):
    def __init__(self, triples: Triples):
        self.triples = triples

    def __len__(self) -> int:
        return len(self.triples)

    def __getitem__(self, idx: int):
        return self.triples[idx]


def load_triples(path: str) -> Triples:
    # Replace this with your real logic from kg_gan_train.py
    df = pd.read_csv(path)
    return list(zip(df["h"].astype(int), df["r"].astype(int), df["t"].astype(int)))


def load_meta(path: str) -> Dict[str, Any]:
    if not path:
        return {}
    if not os.path.exists(path):
        return {}
    # Replace with your real meta loading logic
    return {}
