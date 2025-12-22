# src/kg_gan/ingest/ingest_prothgt.py
from __future__ import annotations

import json
import os
from typing import Dict, Any, List, Tuple, Optional

import torch


def _torch_load_graph(path: str):
    # PyTorch 2.6+ defaults weights_only=True which breaks loading PyG graph objects.
    # Only do this if you trust the source of the .pt file.
    return torch.load(path, map_location="cpu", weights_only=False)


def _pad_or_truncate(x: torch.Tensor, embed_dim: int) -> torch.Tensor:
    if x.size(-1) == embed_dim:
        return x
    if x.size(-1) > embed_dim:
        return x[:, :embed_dim].contiguous()
    pad = torch.zeros(x.size(0), embed_dim - x.size(1), dtype=x.dtype)
    return torch.cat([x, pad], dim=1)


def _infer_node_feat(data_obj, ntype: str, embedding_key_map: Dict[str, List[str]]) -> torch.Tensor:
    keys = embedding_key_map.get(ntype, ["x", "feat", "emb", "embedding"])
    store = data_obj[ntype]
    for k in keys:
        if hasattr(store, k) and getattr(store, k) is not None:
            v = getattr(store, k)
            if isinstance(v, torch.Tensor):
                return v
        if k in store:
            v = store[k]
            if isinstance(v, torch.Tensor):
                return v
    raise KeyError(f"Could not find embedding tensor for node type={ntype} using keys={keys}")


def _heuristic_inverse_rel_name(rel: str) -> Optional[str]:
    # Common conventions
    if rel.startswith("rev_"):
        return rel[4:]
    if rel.endswith("_reverse"):
        return rel[: -len("_reverse")]
    # If no obvious pattern, return None
    return None


def _remove_inverse_edges(
    triples: List[Tuple[int, int, int]],
    rel_id2name: List[str],
    overlap_threshold: float,
) -> List[Tuple[int, int, int]]:
    # Heuristic: if relation has a detected inverse name, and overlap is high between
    # r(h,t) and inv(t,h), drop the inverse relation edges.
    rel_to_pairs = {}
    for h, r, t in triples:
        rel_to_pairs.setdefault(r, set()).add((h, t))

    name_to_id = {n: i for i, n in enumerate(rel_id2name)}
    to_drop_rel_ids = set()

    for r_id, r_name in enumerate(rel_id2name):
        inv_name = _heuristic_inverse_rel_name(r_name)
        if inv_name is None:
            continue
        if inv_name not in name_to_id:
            continue
        inv_id = name_to_id[inv_name]

        r_pairs = rel_to_pairs.get(r_id, set())
        inv_pairs = rel_to_pairs.get(inv_id, set())
        if not r_pairs or not inv_pairs:
            continue

        # compute overlap between r_pairs and swapped inv_pairs
        swapped_inv = {(t, h) for (h, t) in inv_pairs}
        inter = len(r_pairs.intersection(swapped_inv))
        denom = max(1, min(len(r_pairs), len(inv_pairs)))
        overlap = inter / denom

        # If this looks like a true inverse, drop the "rev_" or "_reverse" one.
        if overlap >= overlap_threshold:
            if r_name.startswith("rev_") or r_name.endswith("_reverse"):
                to_drop_rel_ids.add(r_id)

    if not to_drop_rel_ids:
        return triples

    out = [(h, r, t) for (h, r, t) in triples if r not in to_drop_rel_ids]
    return out


def ingest_prothgt_split_graphs(
    train_pt: str,
    val_pt: str,
    test_pt: str,
    out_dir_processed: str,
    embed_dim: int,
    embedding_key_map: Dict[str, List[str]] | None = None,
    remove_inverses_variant: bool = False,
    overlap_threshold: float = 0.5,
) -> Dict[str, Any]:
    os.makedirs(out_dir_processed, exist_ok=True)
    embedding_key_map = embedding_key_map or {}

    train_hd = _torch_load_graph(train_pt)
    val_hd = _torch_load_graph(val_pt)
    test_hd = _torch_load_graph(test_pt)

    # Expect HeteroData-like interface: node_types and edge_types
    node_types = list(train_hd.node_types)
    edge_types = list(train_hd.edge_types)  # (src_type, rel, dst_type)

    # global entity id offsets per node type
    offsets = {}
    total = 0
    per_type_sizes = {}
    for nt in node_types:
        n = train_hd[nt].num_nodes
        offsets[nt] = total
        per_type_sizes[nt] = int(n)
        total += int(n)

    # relation mapping
    rel_names = []
    for (s, r, t) in edge_types:
        rel_names.append(f"{s}::{r}::{t}")
    rel_name2id = {n: i for i, n in enumerate(rel_names)}
    num_relations = len(rel_names)

    def to_triples(hd) -> List[Tuple[int, int, int]]:
        triples = []
        for (s, r, t) in edge_types:
            rel_name = f"{s}::{r}::{t}"
            r_id = rel_name2id[rel_name]
            ei = hd[(s, r, t)].edge_index
            if not isinstance(ei, torch.Tensor):
                continue
            if ei.numel() == 0:
                continue
            src = ei[0].tolist()
            dst = ei[1].tolist()
            s_off = offsets[s]
            t_off = offsets[t]
            for hs, ts in zip(src, dst):
                triples.append((s_off + int(hs), r_id, t_off + int(ts)))
        return triples

    train_tr = to_triples(train_hd)
    val_tr = to_triples(val_hd)
    test_tr = to_triples(test_hd)

    if remove_inverses_variant:
        train_tr = _remove_inverse_edges(train_tr, rel_names, overlap_threshold)
        val_tr = _remove_inverse_edges(val_tr, rel_names, overlap_threshold)
        test_tr = _remove_inverse_edges(test_tr, rel_names, overlap_threshold)

    def write_csv(path: str, triples: List[Tuple[int, int, int]]):
        with open(path, "w") as f:
            for h, r, t in triples:
                f.write(f"{h},{r},{t}\n")

    write_csv(os.path.join(out_dir_processed, "train.csv"), train_tr)
    write_csv(os.path.join(out_dir_processed, "val.csv"), val_tr)
    write_csv(os.path.join(out_dir_processed, "test.csv"), test_tr)

    # Build entity embeddings by concatenating per-type node features (semantic init)
    ent_sem = torch.zeros(total, embed_dim, dtype=torch.float32)

    for nt in node_types:
        x = _infer_node_feat(train_hd, nt, embedding_key_map).float()
        x = _pad_or_truncate(x, embed_dim)
        off = offsets[nt]
        ent_sem[off : off + x.size(0)] = x

    torch.save(ent_sem, os.path.join(out_dir_processed, "ent_semantic.pt"))

    rel_emb = torch.empty(num_relations, embed_dim, dtype=torch.float32)
    torch.nn.init.normal_(rel_emb, mean=0.0, std=0.02)
    torch.save(rel_emb, os.path.join(out_dir_processed, "rel_emb.pt"))

    meta = {
        "source": "prothgt",
        "num_entities": int(total),
        "num_relations": int(num_relations),
        "node_types": node_types,
        "node_type_sizes": per_type_sizes,
        "node_type_offsets": offsets,
        "rel_id2name": rel_names,
        "embed_dim": int(embed_dim),
        "remove_inverses_variant": bool(remove_inverses_variant),
    }
    with open(os.path.join(out_dir_processed, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    return meta
