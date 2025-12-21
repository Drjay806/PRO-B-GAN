from __future__ import annotations

import os
import json
import time
import random
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import torch


# ======================================================================================
# Utilities
# ======================================================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    return x / (x.norm(p=2, dim=dim, keepdim=True) + eps)


def now_str() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


# ======================================================================================
# Config
# ======================================================================================

@dataclass
class Config:
    # Paths
    base_path: str = "./runs"
    run_name: str = "kg_gan"

    # Inputs: processed triples and embeddings
    data_dir: str = "./data/processed"

    # Triples files (CSV) with columns: H,R,T
    train_file: str = "train.csv"
    val_file: str = "val.csv"
    test_file: str = "test.csv"

    # Embeddings for entities and relations
    ent_emb_path: str = "ent_emb.pt"   # can be .pt or .npy
    rel_emb_path: str = "rel_emb.pt"   # can be .pt or .npy

    # Optional meta.json
    meta_file: str = "meta.json"

    # Output
    output_dir: str = ""  # if empty, auto-created under base_path/run_name_timestamp
    save_every: int = 1

    # Model dims
    embed_dim: int = 500
    noise_dim: int = 64
    context_dim: int = 500   # context output dim (often = embed_dim)

    # Generator
    gen_hidden: int = 1024
    gen_dropout: float = 0.1
    gen_use_context: bool = True
    gen_use_self_attn: bool = False

    # Discriminator
    use_discriminator: bool = True
    disc_hidden: int = 1024
    disc_dropout: float = 0.1
    label_smoothing_real: float = 0.9
    label_smoothing_fake: float = 0.1

    # Training
    seed: int = 42
    device: str = ""  # "", "cpu", "cuda"
    batch_size: int = 256
    lr_gen: float = 1e-4
    lr_disc: float = 2e-4
    weight_decay: float = 0.0

    # Phases
    pretrain_epochs: int = 10
    adversarial_epochs: int = 120

    # Negative sampling
    neg_k: int = 1024
    hard_frac: float = 0.25
    medium_frac: float = 0.50
    easy_frac: float = 0.25

    # Filtering negatives (avoid sampling known positives)
    use_filtered_negatives: bool = True
    use_filtered_eval: bool = True
    eval_chunk_size: int = 100000

    # Type-constrained negatives (optional, from meta.json)
    use_type_constrained_negs: bool = True

    # Neighbor context cache
    max_neighbors_per_rel: int = 64

    # Misc
    log_every: int = 100
    resume_path: str = ""


def resolve_device(device_str: str) -> torch.device:
    if device_str is None or device_str.strip() == "":
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device_str)


def build_config(overrides: Optional[Dict[str, Any]] = None) -> Config:
    cfg = Config()
    if overrides:
        for k, v in overrides.items():
            if not hasattr(cfg, k):
                raise ValueError(f"Unknown config field: {k}")
            setattr(cfg, k, v)
    return cfg
