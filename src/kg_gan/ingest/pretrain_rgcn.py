from __future__ import annotations

import json
import os
from typing import List, Optional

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
    return x.float().contiguous()


def _device_from_str(device: str) -> torch.device:
    d = (device or "").strip().lower()
    if d == "":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if d == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(d)


def pretrain_rgcn(
    processed_dir: str,
    embed_dim: int,
    device: str = "cuda",
    epochs: int = 10,
    lr: float = 1e-3,
    semantic_filename: str = "ent_bert.pt",
    output_entity_filename: str = "ent_semantic_rgcn.pt",
    output_relation_filename: str = "rel_rgcn.pt",
    allow_random_semantic_init: bool = False,
    batch_size: int = 2048,
    num_neighbors: Optional[List[int]] = None,
    num_workers: int = 0,
    num_bases: Optional[int] = 32,
    dropout: float = 0.0,
    use_fp16: bool = True,
    pin_memory: bool = True,
    shuffle: bool = True,
) -> None:
    """
    Mini-batch RGCN pretraining using neighbor sampling (GPU-safe).
    It keeps the full graph on CPU and moves sampled subgraphs to GPU.

    Writes into processed_dir:
      - output_entity_filename: refined entity embeddings
      - output_relation_filename: relation weights or conv state (conv only keys)
      - rel_emb.pt: created if missing for downstream compatibility
    """
    if num_neighbors is None:
        num_neighbors = [25, 15]  # good for a 40 GB GPU; reduce if needed

    dev = _device_from_str(device)

    train_path = os.path.join(processed_dir, "train.csv")
    meta_path = os.path.join(processed_dir, "meta.json")

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Missing train.csv in {processed_dir}")

    train_tr = load_triples(train_path)
    tr = train_tr if isinstance(train_tr, torch.Tensor) else torch.as_tensor(train_tr)

    if tr.numel() == 0:
        raise ValueError("train.csv is empty")
    if tr.dtype != torch.long:
        tr = tr.long()

    if os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            meta = json.load(f)
        num_entities = int(meta["num_entities"])
        num_relations = int(meta["num_relations"])
    else:
        num_entities = int(torch.max(torch.stack([tr[:, 0], tr[:, 2]])).item()) + 1
        num_relations = int(tr[:, 1].max().item()) + 1

    # semantic init stays on CPU
    x_sem = _maybe_make_semantic_init(
        processed_dir=processed_dir,
        semantic_filename=semantic_filename,
        num_entities=num_entities,
        embed_dim=embed_dim,
        allow_random=allow_random_semantic_init,
    )

    # full edge list stays on CPU
    src = tr[:, 0].contiguous()
    rel = tr[:, 1].contiguous()
    dst = tr[:, 2].contiguous()

    edge_index = torch.stack([src, dst], dim=0).contiguous()
    edge_type = rel

    data = Data(x=x_sem, edge_index=edge_index, edge_type=edge_type, num_nodes=num_entities)

    model = RGCNEncoder(
        in_dim=embed_dim,
        hid_dim=embed_dim,
        num_relations=num_relations,
        num_bases=num_bases,
        dropout=dropout,
    ).to(dev)

    opt = Adam(model.parameters(), lr=lr)

    scaler = torch.cuda.amp.GradScaler(enabled=(use_fp16 and dev.type == "cuda"))

    seed_nodes = torch.arange(num_entities, dtype=torch.long)

    train_loader = NeighborLoader(
        data,
        input_nodes=seed_nodes,
        num_neighbors=num_neighbors,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=(pin_memory and dev.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    model.train()
    for epoch in range(int(epochs)):
        for batch in train_loader:
            batch = batch.to(dev, non_blocking=True)

            opt.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=(use_fp16 and dev.type == "cuda")):
                out = model(batch.x, batch.edge_index, batch.edge_type)

                # edge reconstruction-ish objective on sampled edges
                s = batch.edge_index[0]
                t = batch.edge_index[1]
                loss = (out[s] - out[t]).pow(2).mean()

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

        # uncomment if you want logs
        # print(f"[RGCN] epoch {epoch+1}/{epochs} loss={loss.item():.6f}")

    # Inference: compute embeddings for all nodes, still in mini-batches
    model.eval()
    out_all = torch.empty((num_entities, embed_dim), dtype=torch.float32)

    infer_loader = NeighborLoader(
        data,
        input_nodes=seed_nodes,
        num_neighbors=num_neighbors,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(pin_memory and dev.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    with torch.no_grad():
        for batch in infer_loader:
            batch = batch.to(dev, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=(use_fp16 and dev.type == "cuda")):
                out = model(batch.x, batch.edge_index, batch.edge_type)

            seed_n_id = batch.n_id[: batch.batch_size].cpu()
            out_seed = out[: batch.batch_size].detach().float().cpu()
            out_all[seed_n_id] = out_seed

    torch.save(out_all, os.path.join(processed_dir, output_entity_filename))

    # Save relation params
    rel_path = os.path.join(processed_dir, output_relation_filename)
    state = model.state_dict()
    if "conv2.weight" in state:
        torch.save(state["conv2.weight"].detach().cpu(), rel_path)
    else:
        # if num_bases is used, weight may be composed, so save conv-related state
        torch.save({k: v.detach().cpu() for k, v in state.items() if "conv" in k}, rel_path)

    # Ensure rel_emb.pt exists
    rel_emb_path = os.path.join(processed_dir, "rel_emb.pt")
    if not os.path.exists(rel_emb_path):
        rel_emb = torch.empty(num_relations, embed_dim, dtype=torch.float32)
        nn.init.normal_(rel_emb, mean=0.0, std=0.02)
        torch.save(rel_emb, rel_emb_path)
