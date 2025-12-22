from __future__ import annotations

import os
import time
import random
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def now_str() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def resolve_device(device_str: str) -> torch.device:
    if not device_str:
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device_str)


@dataclass
class Config:
    base_path: str = "./runs"
    run_name: str = "kg_gan"
    output_dir: str = ""

    data_dir: str = "./data/processed"
    train_file: str = "train.csv"
    val_file: str = "val.csv"
    test_file: str = "test.csv"
    meta_file: str = "meta.json"

    embed_dim: int = 500
    noise_dim: int = 64
    context_dim: int = 500

    # Updated defaults to match ingestion outputs
    ent_rgcn_path: str = "ent_semantic_rgcn.pt"
    ent_bert_path: str = "ent_bert.pt"
    rel_emb_path: str = "rel_rgcn.pt"

    node_types_path: str = ""  # optional .npy int64 of length num_entities
    use_type_fusion: bool = False

    fusion_mode: str = "per_relation"  # "global" | "per_relation" | "per_type"
    fusion_init_alpha: float = 0.5

    gen_hidden: int = 1024
    gen_dropout: float = 0.1
    gen_use_context: bool = True

    use_discriminator: bool = True
    disc_hidden: int = 1024
    disc_dropout: float = 0.1
    label_smoothing_real: float = 0.9
    label_smoothing_fake: float = 0.1

    seed: int = 42
    device: str = ""
    batch_size: int = 256
    lr_gen: float = 1e-4
    lr_disc: float = 2e-4
    lr_fusion: float = 1e-4
    weight_decay: float = 0.0

    pretrain_epochs: int = 10
    adversarial_epochs: int = 120

    use_filtered_negatives: bool = True
    use_filtered_eval: bool = True
    eval_chunk_size: int = 5000

    use_type_constrained_negs: bool = True

    neg_k: int = 1024
    neg_easy_frac: float = 0.50
    neg_medium_frac: float = 0.30
    neg_hard_frac: float = 0.20

    hard_miner_refresh_epochs: int = 5
    hard_miner_pool_mult: int = 8  # candidate pool = hard_k * mult

    context_neighbor_dropout: float = 0.40
    context_mask_leave_one_out: bool = True
    max_neighbors_per_rel: int = 64
    no_context_learned: bool = True

    retrieval_margin: float = 0.2
    retrieval_neg_k: int = 128

    manifold_loss_weight: float = 0.05
    norm_target: float = 1.0

    use_faiss: bool = False
    faiss_k: int = 10

    log_every: int = 100
    save_every: int = 1
    resume_path: str = ""


def build_config(overrides: Optional[Dict[str, Any]] = None) -> Config:
    cfg = Config()
    if overrides:
        for k, v in overrides.items():
            if not hasattr(cfg, k):
                raise ValueError(f"Unknown config field: {k}")
            setattr(cfg, k, v)

    if not cfg.output_dir:
        cfg.output_dir = os.path.join(cfg.base_path, f"{cfg.run_name}_{now_str()}")
    ensure_dir(cfg.output_dir)

    set_seed(cfg.seed)
    return cfg
