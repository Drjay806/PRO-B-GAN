# src/kg_gan/ingest/pretrain_rgcn.py
from __future__ import annotations

import os
import json
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import RGCNConv

from kg_gan.data import load_triples


class RGCNEncoder(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hid_dim: int,
        num_relations: int,
        num_bases: Optional[int] = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.conv1 = RGCNConv(in_dim, hid_dim, num_relations=num_relations, num_bases=num_bases)
        self.conv2 = RGCNConv(hid_dim, hid_dim, num_relations=num_relations, num_bases=num_bases)
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x, edge_index, edge_type)
        x = F.relu(x)
        if self.dropout > 0.0:
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index, edge_type)
        return x


def _maybe_make_semantic_init(
    processed_dir: str,
    semantic_filename: str,
    num_entities: int,
    embed_dim: int,
    allow_random: bool,
) -> torch.Tensor:
    sem_path = os.path.join(processed_dir, semantic_filename)
    if os.path.exists(sem_path):
        x = torch.load(sem_path, map_location="cpu")
        if not isinstance(x, torch.Tensor):
            raise ValueError(f"{semantic_filename} must be a torch.Tensor")
        if x.dim() != 2:
            raise ValueError(f"{semantic_filename} must be 2D [num_entities, dim]")
        if x.size(0) != num_entities:
            raise ValueError(f"{semantic_filename} num_entities mismatch: got {x.size(0)} expected {num_entities}")
        if x.size(1) != embed_dim:
            raise ValueError(f"{semantic_filename} embed_dim mismatch: got {x.size(1)} expected {embed_dim}")
        return x.float().contiguous()

    if not allow_random:
        raise FileNotFoundError(
            f"Missing {semantic_filename} in {processed_dir}. "
            f"Either create it first or set allow_random_semantic_init=True."
        )

    x = torch.empty(num_entities, embed_dim, dtype=torch.float32)
    nn.init.normal_(x, mean=0.0, std=0.02)
    torch.save(x, sem_path)
    return x


def _ensure_rel_emb(processed_dir: str, num_relations: int, embed_dim: int) -> torch.Tensor:
    rel_path = os.path.join(processed_dir, "rel_emb.pt")
    if os.path.exists(rel_path):
        x = torch.load(rel_path, map_location="cpu")
        if isinstance(x, torch.Tensor) and x.ndim == 2 and x.shape[0] == num_relations and x.shape[1] == embed_dim:
            return x.float().contiguous()
    x = torch.empty(num_relations, embed_dim, dtype=torch.float32)
    nn.init.normal_(x, mean=0.0, std=0.02)
    torch.save(x, rel_path)
    return x


def pretrain_rgcn(
    processed_dir: str,
    embed_dim: int,
    device: str = "cuda",
    epochs: int = 30,
    lr: float = 1e-3,
    semantic_filename: str = "ent_semantic.pt",
    output_entity_filename: str = "ent_semantic_rgcn.pt",
    output_relation_filename: str = "rel_rgcn.pt",
    allow_random_semantic_init: bool = False,
    # Mini-batch sampling knobs
    batch_size: int = 2048,
    num_neighbors: Sequence[int] = (25, 15),
    num_workers: int = 0,
    num_bases: Optional[int] = 32,
    dropout: float = 0.0,
    use_fp16: bool = True,
    pin_memory: bool = True,
) -> None:
    dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))

    train_path = os.path.join(processed_dir, "train.csv")
    meta_path = os.path.join(processed_dir, "meta.json")
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Missing train.csv in {processed_dir}")

    tr_np = load_triples(train_path)
    tr = torch.as_tensor(tr_np, dtype=torch.long)

    if tr.numel() == 0:
        raise ValueError("train.csv is empty")
    if tr.ndim != 2 or tr.shape[1] != 3:
        raise ValueError(f"train triples must have shape [N,3], got {tuple(tr.shape)}")

    if os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            meta = json.load(f)
        num_entities = int(meta["num_entities"])
        num_relations = int(meta["num_relations"])
    else:
        num_entities = int(torch.max(torch.stack([tr[:, 0], tr[:, 2]])).item()) + 1
        num_relations = int(tr[:, 1].max().item()) + 1

    # Load or create semantic init on CPU
    x_sem = _maybe_make_semantic_init(
        processed_dir=processed_dir,
        semantic_filename=semantic_filename,
        num_entities=num_entities,
        embed_dim=embed_dim,
        allow_random=allow_random_semantic_init,
    )

    # Build PyG graph on CPU for NeighborLoader
    src = tr[:, 0].contiguous()
    rel = tr[:, 1].contiguous()
    dst = tr[:, 2].contiguous()
    edge_index = torch.stack([src, dst], dim=0).contiguous()
    edge_type = rel.contiguous()

    data = Data(
        x=x_sem,
        edge_index=edge_index,
        edge_type=edge_type,
        num_nodes=num_entities,
    )

    # Seed nodes: train over all nodes in mini-batches
    input_nodes = torch.arange(num_entities, dtype=torch.long)

    loader = NeighborLoader(
        data,
        input_nodes=input_nodes,
        num_neighbors=list(num_neighbors),
        batch_size=int(batch_size),
        shuffle=True,
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
    )

    model = RGCNEncoder(
        in_dim=embed_dim,
        hid_dim=embed_dim,
        num_relations=num_relations,
        num_bases=num_bases,
        dropout=dropout,
    ).to(dev)

    opt = Adam(model.parameters(), lr=float(lr))

    scaler = torch.cuda.amp.GradScaler(enabled=(use_fp16 and dev.type == "cuda"))

    model.train()
    for _epoch in range(int(epochs)):
        for batch in loader:
            # batch is a sampled subgraph; it includes n_id mapping to global node ids
            batch = batch.to(dev, non_blocking=True)

            opt.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=(use_fp16 and dev.type == "cuda")):
                out = model(batch.x, batch.edge_index, batch.edge_type)

                # Loss on the sampled edges
                e_src = batch.edge_index[0]
                e_dst = batch.edge_index[1]
                loss = (out[e_src] - out[e_dst]).pow(2).mean()

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

    # Build embeddings for ALL nodes via batched inference using the same NeighborLoader idea.
    # We keep only outputs for the seed nodes in each batch.
    model.eval()
    out_all = torch.empty((num_entities, embed_dim), dtype=torch.float32, device="cpu")

    infer_loader = NeighborLoader(
        data,
        input_nodes=input_nodes,
        num_neighbors=list(num_neighbors),
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
    )

    with torch.no_grad():
        for batch in infer_loader:
            seed_n = int(batch.batch_size)
            global_ids = batch.n_id[:seed_n].cpu()

            batch = batch.to(dev, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=(use_fp16 and dev.type == "cuda")):
                out = model(batch.x, batch.edge_index, batch.edge_type)

            out_seed = out[:seed_n].detach().float().cpu()
            out_all[global_ids] = out_seed

    torch.save(out_all, os.path.join(processed_dir, output_entity_filename))

    # Ensure a relation embedding table exists for DistMult
    rel_emb = _ensure_rel_emb(processed_dir, num_relations=num_relations, embed_dim=embed_dim)

    # Save a copy as rel_rgcn.pt for consistency with your training configs
    torch.save(rel_emb, os.path.join(processed_dir, output_relation_filename))
