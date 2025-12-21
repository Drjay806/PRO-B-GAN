# kg_gan_full.py
"""
KG-GAN Full Script (data download + preprocess + GAN training + eval)

This file includes:
- Data download and preprocessing for:
  1) ProtHGT split .pt files (provided by you via Google Drive folder URL)
  2) FB15k-237 and WN18RR from KG-BERT GitHub raw files
- GAN model (Generator, Discriminator)
- Training loop (pretrain + adversarial)
- Full ranking evaluation over all entities
- Filtered evaluation masking (standard in KGC papers)
- Optional filtered negative sampling (avoid sampling known true tails)

Designed for Colab:
- You can import and call `run(cfg)` or `main()` from another cell.
- You can also call `preprocess(cfg)` separately in a dedicated cell.

NOTE:
- This file expects you to pass already-split ProtHGT .pt files via a Google Drive folder URL,
  OR use FB15k-237 / WN18RR which it will download automatically.
"""

from __future__ import annotations

import os
import json
import time
import math
import shutil
import argparse
import subprocess
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Set, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Optional transformers for KG-BERT style text embedding initialization
try:
    from transformers import BertTokenizer, BertModel  # type: ignore
except Exception:
    BertTokenizer = None
    BertModel = None


# -------------------------
# Utils
# -------------------------

def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)

def save_json(path: str, obj) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

def l2norm(x: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    return x / (x.norm(p=2, dim=-1, keepdim=True).clamp_min(eps))

def _run_cmd(cmd: List[str]) -> Tuple[int, str, str]:
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return p.returncode, p.stdout, p.stderr

def wget_if_missing(url: str, out_path: str) -> None:
    if os.path.exists(out_path):
        return
    ensure_dir(os.path.dirname(out_path))
    # -q quiet
    os.system(f"wget -q '{url}' -O '{out_path}'")

def read_tsv_triples(path: str) -> List[Tuple[str, str, str]]:
    triples: List[Tuple[str, str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            h, r, t = parts[0], parts[1], parts[2]
            triples.append((h, r, t))
    return triples

def build_true_tails_lookup(triples: torch.LongTensor) -> Dict[Tuple[int, int], Set[int]]:
    lookup: Dict[Tuple[int, int], Set[int]] = {}
    h = triples[:, 0].tolist()
    r = triples[:, 1].tolist()
    t = triples[:, 2].tolist()
    for hi, ri, ti in zip(h, r, t):
        key = (hi, ri)
        if key not in lookup:
            lookup[key] = set()
        lookup[key].add(ti)
    return lookup


# -------------------------
# Config
# -------------------------

@dataclass
class Config:
    # Paths and dataset
    base_path: str = "/content/data"
    dataset: str = "ProtHGT"  # "ProtHGT", "FB15k-237", "WN18RR"
    prothgt_gdrive_folder_url: str = ""  # you provide this if dataset is ProtHGT
    remove_reverse: bool = True

    # Model dims
    embed_dim: int = 500
    noise_dim: int = 64

    # Training
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size: int = 256
    lr_g: float = 1e-4
    lr_d: float = 1e-4
    weight_decay: float = 0.0

    # Schedule
    pretrain_epochs: int = 10
    adversarial_epochs: int = 120
    d_steps_per_g: int = 1
    freeze_embeds_epochs: int = 0

    # Neg sampling
    neg_k: int = 1024
    use_filtered_negatives: bool = True

    # Loss weights
    w_adv: float = 1.0
    w_match: float = 1.0
    w_distmult: float = 0.0
    label_smooth_real: float = 0.9
    label_smooth_fake: float = 0.1

    # Evaluation
    eval_every: int = 1
    eval_chunk_size: int = 100_000
    use_filtered_eval: bool = True

    # Early stopping (validation only)
    early_stop_patience: int = 6
    early_stop_min_delta: float = 0.0

    # Logging
    print_every_steps: int = 10000

    # Internal
    extra: Dict = field(default_factory=dict)


# -------------------------
# Data download and preprocess
# -------------------------

def download_gdrive_folder_if_missing(folder_url: str, out_dir: str) -> None:
    """
    Downloads a Google Drive folder using gdown if out_dir is empty or missing expected files.
    You must provide a folder URL (not a file URL).
    """
    ensure_dir(out_dir)
    # Heuristic: if any .pt exists, assume present
    has_pt = any(fn.endswith(".pt") for fn in os.listdir(out_dir)) if os.path.exists(out_dir) else False
    if has_pt:
        return

    if not folder_url:
        raise ValueError("ProtHGT requires cfg.prothgt_gdrive_folder_url (a Google Drive folder URL).")

    try:
        import gdown  # type: ignore
    except Exception as e:
        raise ImportError("gdown not installed. In Colab run: !pip -q install gdown") from e

    # gdown download_folder needs a folder URL
    gdown.download_folder(url=folder_url, output=out_dir, quiet=False, use_cookies=False)

def get_dataset_dir(cfg: Config) -> str:
    return os.path.join(cfg.base_path, cfg.dataset)

def processed_paths(ds_dir: str) -> Dict[str, str]:
    return {
        "train_triples": os.path.join(ds_dir, "train_triples.npy"),
        "val_triples": os.path.join(ds_dir, "val_triples.npy"),
        "test_triples": os.path.join(ds_dir, "test_triples.npy"),
        "entity_embeddings": os.path.join(ds_dir, "entity_embeddings.npy"),
        "relation_ids": os.path.join(ds_dir, "relation_ids.npy"),
        "entity_ids": os.path.join(ds_dir, "entity_ids.npy"),
        "meta": os.path.join(ds_dir, "meta.json"),
    }

def preprocess_kgbert_text(cfg: Config, dataset: str) -> None:
    """
    Downloads KG-BERT raw files for FB15k-237 or WN18RR and preprocesses to:
    - train_triples.npy / val_triples.npy / test_triples.npy (ids)
    - entity_ids.npy / relation_ids.npy (string lists)
    (No embeddings are forced here, but you can later build embeddings if desired.)
    """
    base_path = cfg.base_path
    ds_dir = os.path.join(base_path, dataset)
    ensure_dir(ds_dir)
    paths = processed_paths(ds_dir)

    # If already processed, skip
    if os.path.exists(paths["train_triples"]) and os.path.exists(paths["test_triples"]) and os.path.exists(paths["relation_ids"]):
        return

    github_base = "https://raw.githubusercontent.com/yao8839836/kg-bert/master/data"
    files = ["train.tsv", "dev.tsv", "test.tsv", "entity2text.txt", "relation2text.txt"]

    for fn in files:
        url = f"{github_base}/{dataset}/{fn}"
        out = os.path.join(ds_dir, fn)
        wget_if_missing(url, out)

    train_raw = read_tsv_triples(os.path.join(ds_dir, "train.tsv"))
    val_raw = read_tsv_triples(os.path.join(ds_dir, "dev.tsv"))
    test_raw = read_tsv_triples(os.path.join(ds_dir, "test.tsv"))

    entities: Set[str] = set()
    relations: Set[str] = set()

    for (h, r, t) in train_raw + val_raw + test_raw:
        entities.add(h); entities.add(t); relations.add(r)

    ent_list = sorted(list(entities))
    rel_list = sorted(list(relations))

    np.save(paths["entity_ids"], np.array(ent_list, dtype=object))
    np.save(paths["relation_ids"], np.array(rel_list, dtype=object))

    e2i = {e: i for i, e in enumerate(ent_list)}
    r2i = {r: i for i, r in enumerate(rel_list)}

    def to_idx(trips: List[Tuple[str, str, str]]) -> np.ndarray:
        return np.array([[e2i[h], r2i[r], e2i[t]] for (h, r, t) in trips], dtype=np.int64)

    np.save(paths["train_triples"], to_idx(train_raw))
    np.save(paths["val_triples"], to_idx(val_raw))
    np.save(paths["test_triples"], to_idx(test_raw))

    meta = {
        "dataset": dataset,
        "num_entities": len(ent_list),
        "num_relations": len(rel_list),
        "note": "Processed from KG-BERT raw files. No entity_embeddings.npy produced here.",
    }
    save_json(paths["meta"], meta)

def preprocess_prothgt_from_split_pts(cfg: Config) -> None:
    """
    ProtHGT preprocessing assumes you have three split .pt files:
    - train.pt
    - val.pt
    - test.pt
    in the downloaded folder.

    This function is intentionally conservative. It does not try to be clever about every
    possible PyG/HGT object shape. It expects the common patterns:
    - HeteroData with edge_index_dict and node features in x_dict
    - or dict-like containers

    Output:
    - train_triples.npy / val_triples.npy / test_triples.npy
    - entity_embeddings.npy (built from node features by concatenation across node types)
    - relation_ids.npy: stringified edge types retained after optional reverse removal
    - meta.json
    """
    ds_dir = get_dataset_dir(cfg)
    ensure_dir(ds_dir)
    paths = processed_paths(ds_dir)

    # If already processed, skip
    if os.path.exists(paths["train_triples"]) and os.path.exists(paths["entity_embeddings"]) and os.path.exists(paths["relation_ids"]):
        return

    # Download folder if needed
    download_gdrive_folder_if_missing(cfg.prothgt_gdrive_folder_url, ds_dir)

    # Find split files
    train_pt = os.path.join(ds_dir, "train.pt")
    val_pt = os.path.join(ds_dir, "val.pt")
    test_pt = os.path.join(ds_dir, "test.pt")
    if not (os.path.exists(train_pt) and os.path.exists(val_pt) and os.path.exists(test_pt)):
        # fallback: try glob
        import glob
        pts = glob.glob(os.path.join(ds_dir, "*.pt"))
        raise FileNotFoundError(
            "ProtHGT split files not found as train.pt/val.pt/test.pt. Found: " + ", ".join([os.path.basename(x) for x in pts])
        )

    train_data = torch.load(train_pt, map_location="cpu", weights_only=False)
    val_data = torch.load(val_pt, map_location="cpu", weights_only=False)
    test_data = torch.load(test_pt, map_location="cpu", weights_only=False)

    # --- Helpers to robustly extract node features and edges ---

    def get_node_types(data) -> List[str]:
        if hasattr(data, "node_types"):
            return list(data.node_types)
        if hasattr(data, "x_dict"):
            return list(data.x_dict.keys())
        if isinstance(data, dict):
            # assume dict of node_type -> object with x
            return list(data.keys())
        raise ValueError("Unsupported object format for node features")

    def get_x_for_type(data, nt: str) -> torch.Tensor:
        if hasattr(data, "x_dict") and nt in data.x_dict:
            return data.x_dict[nt]
        if hasattr(data, nt) and hasattr(getattr(data, nt), "x"):
            return getattr(data, nt).x
        if isinstance(data, dict) and nt in data and hasattr(data[nt], "x"):
            return data[nt].x
        raise ValueError(f"Could not find x for node type: {nt}")

    def get_edge_index_dict(data) -> Dict[Tuple[str, str, str], torch.Tensor]:
        if hasattr(data, "edge_index_dict"):
            return dict(data.edge_index_dict)
        if hasattr(data, "edge_index") and isinstance(data.edge_index, dict):
            return dict(data.edge_index)
        if isinstance(data, dict) and "edge_index_dict" in data:
            return dict(data["edge_index_dict"])
        raise ValueError("Unsupported object format for edges")

    # Build global entity id offsets by concatenating node types
    node_types = get_node_types(train_data)
    offsets: Dict[str, int] = {}
    total = 0
    feats: List[np.ndarray] = []
    dims: Dict[str, int] = {}

    for nt in node_types:
        x = get_x_for_type(train_data, nt)
        if not torch.is_tensor(x):
            x = torch.tensor(x)
        x = x.detach().cpu().float()
        offsets[nt] = total
        total += x.size(0)
        feats.append(x.numpy())
        dims[nt] = x.size(1)

    # Pad/Project to a single dim if needed
    # Simple approach: pad smaller dims with zeros up to max dim
    out_dim = cfg.embed_dim
    max_dim = max(dims.values()) if dims else out_dim

    concat = []
    for arr in feats:
        if arr.shape[1] < max_dim:
            pad = np.zeros((arr.shape[0], max_dim - arr.shape[1]), dtype=arr.dtype)
            arr = np.concatenate([arr, pad], axis=1)
        concat.append(arr)
    entity_embeddings = np.concatenate(concat, axis=0).astype(np.float32)

    # Optionally project to cfg.embed_dim
    if entity_embeddings.shape[1] != out_dim:
        # linear projection using a fixed random matrix for reproducibility
        rng = np.random.default_rng(cfg.seed)
        W = rng.normal(scale=1.0 / math.sqrt(entity_embeddings.shape[1]), size=(entity_embeddings.shape[1], out_dim)).astype(np.float32)
        entity_embeddings = entity_embeddings @ W

    np.save(paths["entity_embeddings"], entity_embeddings)

    # Extract triples from edge_index_dict
    edge_dict = get_edge_index_dict(train_data)
    edge_types = list(edge_dict.keys())

    def is_reverse_edge(et: Tuple[str, str, str]) -> bool:
        # heuristic: relation name contains "rev" or "reverse"
        rel = str(et[1]).lower()
        return ("rev" in rel) or ("reverse" in rel)

    kept_edge_types = []
    for et in edge_types:
        if cfg.remove_reverse and is_reverse_edge(et):
            continue
        kept_edge_types.append(et)

    np.save(paths["relation_ids"], np.array([str(et) for et in kept_edge_types], dtype=object))

    rel_map = {et: i for i, et in enumerate(kept_edge_types)}

    def to_triples(data) -> np.ndarray:
        ed = get_edge_index_dict(data)
        triples_list = []
        for et in kept_edge_types:
            if et not in ed:
                continue
            ei = ed[et]  # [2, E]
            if not torch.is_tensor(ei):
                ei = torch.tensor(ei)
            ei = ei.long()
            src_type, _, dst_type = et
            src_off = offsets[src_type]
            dst_off = offsets[dst_type]
            r_id = rel_map[et]
            h = (ei[0].detach().cpu().numpy() + src_off).astype(np.int64)
            t = (ei[1].detach().cpu().numpy() + dst_off).astype(np.int64)
            r = np.full((h.shape[0],), r_id, dtype=np.int64)
            triples_list.append(np.stack([h, r, t], axis=1))
        if len(triples_list) == 0:
            return np.zeros((0, 3), dtype=np.int64)
        return np.vstack(triples_list).astype(np.int64)

    train_tr = to_triples(train_data)
    val_tr = to_triples(val_data)
    test_tr = to_triples(test_data)

    np.save(paths["train_triples"], train_tr)
    np.save(paths["val_triples"], val_tr)
    np.save(paths["test_triples"], test_tr)

    meta = {
        "dataset": "ProtHGT",
        "num_entities": int(entity_embeddings.shape[0]),
        "num_relations": int(len(kept_edge_types)),
        "entity_dim": int(entity_embeddings.shape[1]),
        "remove_reverse": bool(cfg.remove_reverse),
        "note": "Processed from provided split .pt files",
    }
    save_json(paths["meta"], meta)

def preprocess(cfg: Config) -> None:
    """
    Convenience: preprocess based on cfg.dataset.
    """
    if cfg.dataset == "ProtHGT":
        preprocess_prothgt_from_split_pts(cfg)
        return
    if cfg.dataset in ["FB15k-237", "WN18RR"]:
        preprocess_kgbert_text(cfg, cfg.dataset)
        return
    raise ValueError(f"Unknown dataset: {cfg.dataset}")

def load_processed(cfg: Config) -> Tuple[torch.LongTensor, torch.LongTensor, torch.LongTensor, int, int, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Loads processed arrays and returns:
      train_triples, val_triples, test_triples (LongTensor on CPU)
      num_entities, num_relations
      init_ent_emb, init_rel_emb (optional)
    """
    ds_dir = get_dataset_dir(cfg)
    paths = processed_paths(ds_dir)

    if not os.path.exists(paths["train_triples"]):
        raise FileNotFoundError("Processed dataset not found. Run preprocess(cfg) first.")

    train = torch.from_numpy(np.load(paths["train_triples"])).long()
    val = torch.from_numpy(np.load(paths["val_triples"])).long()
    test = torch.from_numpy(np.load(paths["test_triples"])).long()

    relation_ids = np.load(paths["relation_ids"], allow_pickle=True)
    num_relations = int(len(relation_ids))

    init_ent = None
    init_rel = None

    if os.path.exists(paths["entity_embeddings"]):
        ent_np = np.load(paths["entity_embeddings"])
        init_ent = torch.from_numpy(ent_np).float()

        num_entities = int(ent_np.shape[0])
    else:
        # If no entity embeddings saved (FB15k-237/WN18RR path), infer num_entities from ids
        entity_ids = np.load(paths["entity_ids"], allow_pickle=True)
        num_entities = int(len(entity_ids))

    # Relation embeddings: if not provided, we let them be learned from scratch
    return train, val, test, num_entities, num_relations, init_ent, init_rel


# -------------------------
# GAN Model
# -------------------------

class DualModeGenerator(nn.Module):
    def __init__(self, embed_dim: int, noise_dim: int):
        super().__init__()
        in_dim = embed_dim + embed_dim + noise_dim
        hidden = max(256, embed_dim)

        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, embed_dim)

        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.skip_linear = nn.Linear(in_dim, embed_dim)

    def forward(self, h: torch.Tensor, r: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        x = torch.cat([h, r, z], dim=-1)
        skip = self.skip_linear(x)

        x = self.fc1(x)
        x = self.norm1(F.gelu(x))
        x = self.fc2(x)
        x = self.norm2(F.gelu(x))
        x = self.fc3(x)
        return x + skip


class UnifiedDiscriminator(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        in_dim = embed_dim * 3
        hidden = max(256, embed_dim)

        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, 1)

        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)

    def forward(self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        x = torch.cat([h, r, t], dim=-1)
        x = self.norm1(F.gelu(self.fc1(x)))
        x = self.norm2(F.gelu(self.fc2(x)))
        return self.fc3(x).squeeze(-1)


def distmult_score(h: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return (h * r * t).sum(dim=-1)


# -------------------------
# Trainer
# -------------------------

class KGGANTrainer:
    def __init__(
        self,
        cfg: Config,
        num_entities: int,
        num_relations: int,
        train_triples: torch.LongTensor,
        val_triples: Optional[torch.LongTensor] = None,
        test_triples: Optional[torch.LongTensor] = None,
        init_ent_emb: Optional[torch.Tensor] = None,
        init_rel_emb: Optional[torch.Tensor] = None,
    ) -> None:
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        self.device = torch.device(cfg.device)
        self.num_entities = int(num_entities)
        self.num_relations = int(num_relations)

        self.train_triples = train_triples.to(self.device)
        self.val_triples = val_triples.to(self.device) if val_triples is not None else None
        self.test_triples = test_triples.to(self.device) if test_triples is not None else None

        self.ent_emb = nn.Embedding(self.num_entities, cfg.embed_dim)
        self.rel_emb = nn.Embedding(self.num_relations, cfg.embed_dim)

        if init_ent_emb is not None:
            if init_ent_emb.shape != (self.num_entities, cfg.embed_dim):
                raise ValueError("init_ent_emb has wrong shape")
            self.ent_emb.weight.data.copy_(init_ent_emb.to(self.device))

        if init_rel_emb is not None:
            if init_rel_emb.shape != (self.num_relations, cfg.embed_dim):
                raise ValueError("init_rel_emb has wrong shape")
            self.rel_emb.weight.data.copy_(init_rel_emb.to(self.device))

        self.G = DualModeGenerator(cfg.embed_dim, cfg.noise_dim).to(self.device)
        self.D = UnifiedDiscriminator(cfg.embed_dim).to(self.device)

        self.opt_g = torch.optim.AdamW(
            list(self.G.parameters()) + list(self.ent_emb.parameters()) + list(self.rel_emb.parameters()),
            lr=cfg.lr_g,
            weight_decay=cfg.weight_decay,
        )
        self.opt_d = torch.optim.AdamW(
            self.D.parameters(),
            lr=cfg.lr_d,
            weight_decay=cfg.weight_decay,
        )

        self.true_tails: Dict[Tuple[int, int], Set[int]] = {}
        if cfg.use_filtered_eval or cfg.use_filtered_negatives:
            all_trips = [self.train_triples]
            if self.val_triples is not None:
                all_trips.append(self.val_triples)
            if self.test_triples is not None:
                all_trips.append(self.test_triples)
            all_cat = torch.cat(all_trips, dim=0).detach().cpu()
            self.true_tails = build_true_tails_lookup(all_cat)

        self._best_val = -1e18
        self._bad_epochs = 0

    def _set_embedding_freeze(self, freeze: bool) -> None:
        for p in self.ent_emb.parameters():
            p.requires_grad = not freeze
        for p in self.rel_emb.parameters():
            p.requires_grad = not freeze

    def _batch_iter(self, triples: torch.LongTensor) -> Iterable[torch.LongTensor]:
        idx = torch.randperm(triples.size(0), device=triples.device)
        for start in range(0, triples.size(0), self.cfg.batch_size):
            yield triples[idx[start : start + self.cfg.batch_size]]

    def _sample_negatives(self, h_idx: torch.LongTensor, r_idx: torch.LongTensor, k: int) -> torch.LongTensor:
        B = h_idx.size(0)
        neg = torch.randint(0, self.num_entities, (B, k), device=self.device)
        if not self.cfg.use_filtered_negatives or not self.true_tails:
            return neg

        h_list = h_idx.detach().cpu().tolist()
        r_list = r_idx.detach().cpu().tolist()
        for i in range(B):
            key = (h_list[i], r_list[i])
            if key not in self.true_tails:
                continue
            bad = self.true_tails[key]
            for j in range(k):
                tries = 0
                while int(neg[i, j].item()) in bad and tries < 50:
                    neg[i, j] = torch.randint(0, self.num_entities, (1,), device=self.device)
                    tries += 1
        return neg

    def pretrain_step(self, batch: torch.LongTensor) -> Dict[str, float]:
        cfg = self.cfg
        h_idx, r_idx, t_idx = batch[:, 0], batch[:, 1], batch[:, 2]

        h_v = l2norm(self.ent_emb(h_idx))
        r_v = l2norm(self.rel_emb(r_idx))
        t_v = l2norm(self.ent_emb(t_idx))

        z = torch.randn(h_v.size(0), cfg.noise_dim, device=self.device)
        pred = l2norm(self.G(h_v, r_v, z))

        neg_ids = self._sample_negatives(h_idx, r_idx, cfg.neg_k)
        neg_v = l2norm(self.ent_emb(neg_ids))

        true_score = (pred * t_v).sum(dim=-1, keepdim=True)
        neg_scores = torch.einsum("bd,bkd->bk", pred, neg_v)
        logits = torch.cat([true_score, neg_scores], dim=1)
        labels = torch.zeros(h_v.size(0), dtype=torch.long, device=self.device)
        ce = F.cross_entropy(logits, labels)

        match = 1.0 - (pred * t_v).sum(dim=-1).mean()
        loss = ce + cfg.w_match * match

        self.opt_g.zero_grad(set_to_none=True)
        loss.backward()
        self.opt_g.step()

        return {"loss": float(loss.item()), "ce": float(ce.item()), "match": float(match.item())}

    def discriminator_step(self, batch: torch.LongTensor) -> Dict[str, float]:
        cfg = self.cfg
        h_idx, r_idx, t_idx = batch[:, 0], batch[:, 1], batch[:, 2]

        h_v = l2norm(self.ent_emb(h_idx))
        r_v = l2norm(self.rel_emb(r_idx))
        t_v = l2norm(self.ent_emb(t_idx))

        z = torch.randn(h_v.size(0), cfg.noise_dim, device=self.device)
        with torch.no_grad():
            pred = l2norm(self.G(h_v, r_v, z))

        corrupt_idx = torch.randint(0, self.num_entities, (h_v.size(0),), device=self.device)
        corrupt_v = l2norm(self.ent_emb(corrupt_idx))

        y_real = torch.full((h_v.size(0),), cfg.label_smooth_real, device=self.device)
        y_fake = torch.full((h_v.size(0),), cfg.label_smooth_fake, device=self.device)

        logit_real = self.D(h_v, r_v, t_v)
        logit_fake_g = self.D(h_v, r_v, pred)
        logit_fake_c = self.D(h_v, r_v, corrupt_v)

        loss_real = F.binary_cross_entropy_with_logits(logit_real, y_real)
        loss_fake_g = F.binary_cross_entropy_with_logits(logit_fake_g, y_fake)
        loss_fake_c = F.binary_cross_entropy_with_logits(logit_fake_c, y_fake)

        loss = loss_real + 0.5 * (loss_fake_g + loss_fake_c)

        self.opt_d.zero_grad(set_to_none=True)
        loss.backward()
        self.opt_d.step()

        return {"d_loss": float(loss.item())}

    def generator_step(self, batch: torch.LongTensor) -> Dict[str, float]:
        cfg = self.cfg
        h_idx, r_idx, t_idx = batch[:, 0], batch[:, 1], batch[:, 2]

        h_v = l2norm(self.ent_emb(h_idx))
        r_v = l2norm(self.rel_emb(r_idx))
        t_v = l2norm(self.ent_emb(t_idx))

        z = torch.randn(h_v.size(0), cfg.noise_dim, device=self.device)
        pred = l2norm(self.G(h_v, r_v, z))

        y_real = torch.full((h_v.size(0),), cfg.label_smooth_real, device=self.device)
        logit = self.D(h_v, r_v, pred)
        adv = F.binary_cross_entropy_with_logits(logit, y_real)

        match = 1.0 - (pred * t_v).sum(dim=-1).mean()

        neg_ids = self._sample_negatives(h_idx, r_idx, cfg.neg_k)
        neg_v = l2norm(self.ent_emb(neg_ids))

        true_score = (pred * t_v).sum(dim=-1, keepdim=True)
        neg_scores = torch.einsum("bd,bkd->bk", pred, neg_v)
        logits = torch.cat([true_score, neg_scores], dim=1)
        labels = torch.zeros(h_v.size(0), dtype=torch.long, device=self.device)
        ce = F.cross_entropy(logits, labels)

        distm = torch.tensor(0.0, device=self.device)
        if cfg.w_distmult > 0.0:
            distm = -distmult_score(h_v, r_v, pred).mean()

        loss = cfg.w_adv * adv + ce + cfg.w_match * match + cfg.w_distmult * distm

        self.opt_g.zero_grad(set_to_none=True)
        loss.backward()
        self.opt_g.step()

        return {"g_loss": float(loss.item()), "g_adv": float(adv.item()), "g_ce": float(ce.item()), "g_match": float(match.item())}

    @torch.no_grad()
    def evaluate_full_filtered(self, triples: torch.LongTensor) -> Dict[str, float]:
        cfg = self.cfg
        E = l2norm(self.ent_emb.weight)  # [E, D]

        hits1 = 0
        hits3 = 0
        hits10 = 0
        mrr_sum = 0.0
        n = 0

        z0 = torch.zeros(cfg.batch_size, cfg.noise_dim, device=self.device)

        for batch in self._batch_iter(triples):
            h_idx, r_idx, t_idx = batch[:, 0], batch[:, 1], batch[:, 2]
            h_v = l2norm(self.ent_emb(h_idx))
            r_v = l2norm(self.rel_emb(r_idx))

            z = z0[: h_v.size(0)]
            pred = l2norm(self.G(h_v, r_v, z))

            B = pred.size(0)
            scores_all = torch.empty(B, self.num_entities, device=self.device)

            for start in range(0, self.num_entities, cfg.eval_chunk_size):
                end = min(start + cfg.eval_chunk_size, self.num_entities)
                scores_all[:, start:end] = pred @ E[start:end].t()

            if cfg.use_filtered_eval and self.true_tails:
                h_list = h_idx.detach().cpu().tolist()
                r_list = r_idx.detach().cpu().tolist()
                t_list = t_idx.detach().cpu().tolist()
                for i in range(B):
                    key = (h_list[i], r_list[i])
                    if key not in self.true_tails:
                        continue
                    for tt in self.true_tails[key]:
                        if tt != t_list[i]:
                            scores_all[i, tt] = -1e9

            true_scores = scores_all[torch.arange(B, device=self.device), t_idx]
            ranks = (scores_all > true_scores.view(-1, 1)).sum(dim=1) + 1

            for rk in ranks.tolist():
                n += 1
                mrr_sum += 1.0 / float(rk)
                if rk <= 1:
                    hits1 += 1
                if rk <= 3:
                    hits3 += 1
                if rk <= 10:
                    hits10 += 1

        return {
            "mrr": float(mrr_sum / max(1, n)),
            "hit@1": float(hits1 / max(1, n)),
            "hit@3": float(hits3 / max(1, n)),
            "hit@10": float(hits10 / max(1, n)),
        }

    def fit(self) -> Dict[str, float]:
        cfg = self.cfg

        if cfg.freeze_embeds_epochs > 0:
            self._set_embedding_freeze(True)

        # Pretrain
        for epoch in range(cfg.pretrain_epochs):
            if cfg.freeze_embeds_epochs > 0 and epoch >= cfg.freeze_embeds_epochs:
                self._set_embedding_freeze(False)

            for step, batch in enumerate(self._batch_iter(self.train_triples), start=1):
                out = self.pretrain_step(batch)
                if cfg.print_every_steps > 0 and (step % cfg.print_every_steps == 0):
                    print(f"[pretrain e{epoch+1}] step {step} loss={out['loss']:.4f} ce={out['ce']:.4f}")

            if self.val_triples is not None and (epoch + 1) % cfg.eval_every == 0:
                val_metrics = self.evaluate_full_filtered(self.val_triples)
                print(f"[pretrain e{epoch+1}] val mrr={val_metrics['mrr']:.4f} hit@10={val_metrics['hit@10']:.4f}")

        # Adversarial
        for epoch in range(cfg.adversarial_epochs):
            for step, batch in enumerate(self._batch_iter(self.train_triples), start=1):
                for _ in range(cfg.d_steps_per_g):
                    self.discriminator_step(batch)
                g_out = self.generator_step(batch)
                if cfg.print_every_steps > 0 and (step % cfg.print_every_steps == 0):
                    print(f"[adv e{epoch+1}] step {step} g_loss={g_out['g_loss']:.4f} adv={g_out['g_adv']:.4f} ce={g_out['g_ce']:.4f}")

            # Validation for early stopping
            if self.val_triples is not None and (epoch + 1) % cfg.eval_every == 0:
                val_metrics = self.evaluate_full_filtered(self.val_triples)
                val_mrr = val_metrics["mrr"]
                print(f"[adv e{epoch+1}] val mrr={val_mrr:.4f} hit@10={val_metrics['hit@10']:.4f}")

                if val_mrr > self._best_val + cfg.early_stop_min_delta:
                    self._best_val = val_mrr
                    self._bad_epochs = 0
                else:
                    self._bad_epochs += 1
                    if self._bad_epochs >= cfg.early_stop_patience:
                        print("[early stop] patience reached")
                        break

        # Final test eval once
        final = {}
        if self.test_triples is not None:
            final = self.evaluate_full_filtered(self.test_triples)
            print(f"[final test] mrr={final['mrr']:.4f} hit@10={final['hit@10']:.4f}")
        return final


# -------------------------
# Main entry points for Colab
# -------------------------

def run(cfg: Config, do_preprocess: bool = True, do_train: bool = True) -> Dict[str, float]:
    """
    Colab-friendly entry point.
    You can call this from another cell after importing.
    """
    if do_preprocess:
        preprocess(cfg)

    train, val, test, num_entities, num_relations, init_ent, init_rel = load_processed(cfg)

    trainer = KGGANTrainer(
        cfg=cfg,
        num_entities=num_entities,
        num_relations=num_relations,
        train_triples=train,
        val_triples=val,
        test_triples=test,
        init_ent_emb=init_ent,
        init_rel_emb=init_rel,
    )

    if not do_train:
        return {}

    return trainer.fit()

def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_path", default="/content/data")
    ap.add_argument("--dataset", default="ProtHGT", choices=["ProtHGT", "FB15k-237", "WN18RR"])
    ap.add_argument("--prothgt_gdrive_folder_url", default="")
    ap.add_argument("--remove_reverse", action="store_true")

    ap.add_argument("--embed_dim", type=int, default=500)
    ap.add_argument("--noise_dim", type=int, default=64)

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--pretrain_epochs", type=int, default=10)
    ap.add_argument("--neg_k", type=int, default=1024)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr_g", type=float, default=1e-4)
    ap.add_argument("--lr_d", type=float, default=1e-4)

    ap.add_argument("--eval_chunk_size", type=int, default=100000)
    ap.add_argument("--no_filtered_eval", action="store_true")
    ap.add_argument("--no_filtered_neg", action="store_true")

    ap.add_argument("--early_stop_patience", type=int, default=6)
    ap.add_argument("--early_stop_min_delta", type=float, default=0.0)

    ap.add_argument("--mode", default="train", choices=["preprocess", "train"])
    args = ap.parse_args(argv)

    cfg = Config(
        base_path=args.base_path,
        dataset=args.dataset,
        prothgt_gdrive_folder_url=args.prothgt_gdrive_folder_url,
        remove_reverse=args.remove_reverse,
        embed_dim=args.embed_dim,
        noise_dim=args.noise_dim,
        seed=args.seed,
        adversarial_epochs=args.epochs,
        pretrain_epochs=args.pretrain_epochs,
        neg_k=args.neg_k,
        batch_size=args.batch_size,
        lr_g=args.lr_g,
        lr_d=args.lr_d,
        eval_chunk_size=args.eval_chunk_size,
        use_filtered_eval=not args.no_filtered_eval,
        use_filtered_negatives=not args.no_filtered_neg,
        early_stop_patience=args.early_stop_patience,
        early_stop_min_delta=args.early_stop_min_delta,
    )

    if args.mode == "preprocess":
        preprocess(cfg)
        print("Preprocess complete:", get_dataset_dir(cfg))
        return

    _ = run(cfg, do_preprocess=True, do_train=True)

def main(cfg_or_dict):
    """
    Colab-friendly entrypoint.

    Usage:
        main({...})       # dict
        main(Config(...)) # Config
    """
    # 1) If user passes a Config, run directly
    if isinstance(cfg_or_dict, Config):
        cfg = cfg_or_dict
        return run(cfg)

    # 2) If user passes a dict, convert to Config then run
    if not isinstance(cfg_or_dict, dict):
        raise TypeError("main(...) expects a dict or a Config object.")

    d = cfg_or_dict

    # --- map your dict keys to your Config fields ---
    # If your Config uses the exact same names, you can skip mapping entirely.
    mapped = dict(d)

    # OPTIONAL: only if your Config uses embed_dim instead of hidden_dim
    if "hidden_dim" in mapped and "embed_dim" not in mapped:
        mapped["embed_dim"] = mapped.pop("hidden_dim")

    # OPTIONAL: only if your Config uses adversarial_epochs instead of epochs
    if "epochs" in mapped and "adversarial_epochs" not in mapped:
        mapped["adversarial_epochs"] = mapped.pop("epochs")

    # OPTIONAL: only if your Config uses lr_g/lr_d instead of lr
    if "lr" in mapped and ("lr_g" not in mapped and "lr_d" not in mapped):
        mapped["lr_g"] = mapped["lr"]
        mapped["lr_d"] = mapped["lr"]
        mapped.pop("lr", None)

    # --- filter out keys that Config does not support (prevents crashes) ---
    cfg_fields = set(getattr(Config, "__dataclass_fields__", {}).keys())
    if cfg_fields:
        mapped = {k: v for k, v in mapped.items() if k in cfg_fields}

    cfg = Config(**mapped)
    return run(cfg)


