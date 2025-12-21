from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, Optional
import os
import random
import numpy as np
import torch
from datetime import datetime


def now_str() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class Config:
    # Paste your actual fields from kg_gan_train.py here
    base_path: str = "."
    run_name: str = "run"
    output_dir: str = ""

    data_dir: str = ""
    train_file: str = "train.csv"
    val_file: str = "val.csv"
    test_file: str = "test.csv"
    meta_file: str = ""

    embed_dim: int = 500
    noise_dim: int = 64
    batch_size: int = 256

    pretrain_epochs: int = 10
    adversarial_epochs: int = 120

    seed: int = 42
    device: str = ""  # "cuda" or "cpu"
    resume_path: str = ""


def build_config(overrides: Optional[Dict[str, Any]] = None) -> Config:
    cfg = Config()
    if overrides:
        for k, v in overrides.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
            else:
                raise ValueError(f"Unknown config field: {k}")

    if not cfg.output_dir:
        cfg.output_dir = os.path.join(cfg.base_path, f"{cfg.run_name}_{now_str()}")
    ensure_dir(cfg.output_dir)

    if not cfg.device:
        cfg.device = "cuda" if torch.cuda.is_available() else "cpu"

    set_seed(cfg.seed)
    return cfg
