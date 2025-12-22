from __future__ import annotations

import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

from torch_geometric.nn import RGCNConv

from kg_gan.data import load_triples


class RGCNEncoder(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int, num_relations: int):
        super().__init__()
        self.conv1 = RGCNConv(in_dim, hid_dim, num_relations=num_relations)
        self.conv2 = RGCNConv(hid_dim, hid_dim, num_relations=num_relations)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x, edge_index, edge_type)
        x = F.relu(x)
        x = self.conv2(x, edge_index, edge_type)
        return x


def _maybe_make_semantic_init(
    processed_dir: str,
    semantic_filename: str,
    num_entities: int,
    embed_dim: int,
    allow_random: bool,
    device: torch.device,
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
        return x.to(device)

    if not allow_random:
        raise FileNotFoundError(
            f"Missing {semantic_filename} in {processed_dir}. "
            f"Either create it first or set allow_random_semantic_init=True."
        )

    x = torch.empty(num_entities, embed_dim, dtype=torch.float32)
    nn.init.normal_(x, mean=0.0, std=0.02)
    torch.save(x, sem_path)
    return x.to(device)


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
) -> None:
    dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))

    train_path = os.path.join(processed_dir, "train.csv")
    meta_path = os.path.join(processed_dir, "meta.json")

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Missing train.csv in {processed_dir}")

    train_tr = load_triples(train_path)

    if isinstance(train_tr, torch.Tensor):
        tr = train_tr
    else:
        tr = torch.as_tensor(train_tr)
    
    if tr.numel() == 0:
        raise ValueError("train.csv is empty")
    
    if tr.dtype != torch.long:
        tr = tr.long()


    if os.path.exists(meta_path):
        import json
        with open(meta_path, "r") as f:
            meta = json.load(f)
        num_entities = int(meta["num_entities"])
        num_relations = int(meta["num_relations"])
    else:
        num_entities = int(torch.max(torch.stack([tr[:, 0], tr[:, 2]])).item()) + 1
        num_relations = int(tr[:, 1].max().item()) + 1


    x_sem = _maybe_make_semantic_init(
        processed_dir=processed_dir,
        semantic_filename=semantic_filename,
        num_entities=num_entities,
        embed_dim=embed_dim,
        allow_random=allow_random_semantic_init,
        device=dev,
    )

    src = tr[:, 0].to(dev)
    rel = tr[:, 1].to(dev)
    dst = tr[:, 2].to(dev)

    edge_index = torch.stack([src, dst], dim=0)
    edge_type = rel

    model = RGCNEncoder(in_dim=embed_dim, hid_dim=embed_dim, num_relations=num_relations).to(dev)
    opt = Adam(model.parameters(), lr=lr)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        out = model(x_sem, edge_index, edge_type)
        loss = (out[src] - out[dst]).pow(2).mean()
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        out = model(x_sem, edge_index, edge_type).cpu()

    torch.save(out, os.path.join(processed_dir, output_entity_filename))

    rel_w = model.conv2.weight.detach().cpu()
    torch.save(rel_w, os.path.join(processed_dir, output_relation_filename))

    if not os.path.exists(os.path.join(processed_dir, "rel_emb.pt")):
        rel_emb = torch.empty(num_relations, embed_dim, dtype=torch.float32)
        nn.init.normal_(rel_emb, mean=0.0, std=0.02)
        torch.save(rel_emb, os.path.join(processed_dir, "rel_emb.pt"))

