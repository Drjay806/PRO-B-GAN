from __future__ import annotations

import os
import torch
import torch.nn as nn
from torch.optim import Adam
from torch_geometric.nn import RGCNConv

from kg_gan.data import load_triples


class RGCNEncoder(nn.Module):
    def __init__(self, num_entities, num_relations, in_dim, hidden_dim):
        super().__init__()
        self.conv1 = RGCNConv(in_dim, hidden_dim, num_relations)
        self.conv2 = RGCNConv(hidden_dim, hidden_dim, num_relations)

    def forward(self, x, edge_index, edge_type):
        x = self.conv1(x, edge_index, edge_type).relu()
        x = self.conv2(x, edge_index, edge_type)
        return x


def pretrain_rgcn(
    processed_dir: str,
    embed_dim: int,
    device: str = "cuda",
    epochs: int = 30,
    lr: float = 1e-3,
) -> None:

    device = torch.device(device)

    ent_sem_path = os.path.join(processed_dir, "ent_bert.pt")
    if not os.path.exists(ent_sem_path):
        raise FileNotFoundError("Missing semantic embeddings (ent_bert.pt)")

    ent_sem = torch.load(ent_sem_path, map_location="cpu").to(device)

    train_triples = load_triples(os.path.join(processed_dir, "train.csv"))
    num_entities = ent_sem.size(0)
    num_relations = int(train_triples[:, 1].max()) + 1

    src = train_triples[:, 0]
    rel = train_triples[:, 1]
    dst = train_triples[:, 2]

    edge_index = torch.stack([src, dst], dim=0).to(device)
    edge_type = rel.to(device)

    model = RGCNEncoder(
        num_entities=num_entities,
        num_relations=num_relations,
        in_dim=embed_dim,
        hidden_dim=embed_dim,
    ).to(device)

    optimizer = Adam(model.parameters(), lr=lr)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        out = model(ent_sem, edge_index, edge_type)
        loss = ((out[src] - out[dst]) ** 2).mean()
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        ent_rgcn = model(ent_sem, edge_index, edge_type).cpu()

    torch.save(ent_rgcn, os.path.join(processed_dir, "ent_semantic_rgcn.pt"))
    torch.save(model.conv2.weight.cpu(), os.path.join(processed_dir, "rel_rgcn.pt"))
