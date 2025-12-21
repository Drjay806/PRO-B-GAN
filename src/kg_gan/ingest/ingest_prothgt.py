from __future__ import annotations
import os
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import torch

from .io_utils import write_csv_triples, save_json, save_tensor_pt, save_npy, project_to_dim

def _build_type_offsets(hd) -> Tuple[Dict[str,int], Dict[int,str], np.ndarray]:
    node_types = list(hd.node_types)
    offsets: Dict[str,int] = {}
    id2type: Dict[int,str] = {}
    node_type_vecs: List[np.ndarray] = []
    total = 0
    for type_id, nt in enumerate(node_types):
        offsets[nt] = total
        id2type[type_id] = nt
        n = int(hd[nt].num_nodes)
        node_type_vecs.append(np.full((n,), type_id, dtype=np.int64))
        total += n
    node_types_arr = np.concatenate(node_type_vecs, axis=0)
    return offsets, id2type, node_types_arr

def _extract_rel_schema_and_triples(hd, offsets: Dict[str,int]) -> Tuple[np.ndarray, List[str], List[Tuple[str,str,str]]]:
    rel_map: Dict[Tuple[str,str,str], int] = {}
    rel_names: List[str] = []
    rel_schema: List[Tuple[str,str,str]] = []
    triples_list: List[np.ndarray] = []

    for et in list(hd.edge_types):
        src_t, rel, dst_t = et
        if et not in rel_map:
            rid = len(rel_names)
            rel_map[et] = rid
            rel_names.append(f"{src_t}:{rel}:{dst_t}")
            rel_schema.append((src_t, rel, dst_t))
        rid = rel_map[et]
        ei = hd[et].edge_index
        src = ei[0].cpu().numpy().astype(np.int64) + offsets[src_t]
        dst = ei[1].cpu().numpy().astype(np.int64) + offsets[dst_t]
        r = np.full((src.shape[0],), rid, dtype=np.int64)
        triples_list.append(np.stack([src, r, dst], axis=1))

    triples = np.concatenate(triples_list, axis=0) if len(triples_list) else np.zeros((0,3), dtype=np.int64)
    return triples, rel_names, rel_schema

def _build_relation_tail_ranges(
    offsets: Dict[str,int],
    hd,
    rel_schema: List[Tuple[str,str,str]],
) -> Dict[str, List[int]]:
    out: Dict[str, List[int]] = {}
    for rid, (_, _, dst_t) in enumerate(rel_schema):
        start = offsets[dst_t]
        end = offsets[dst_t] + int(hd[dst_t].num_nodes)
        out[str(rid)] = [int(start), int(end)]
    return out

def _build_id2entity(hd, offsets: Dict[str,int]) -> List[str]:
    node_types = list(hd.node_types)
    total = sum(int(hd[nt].num_nodes) for nt in node_types)
    id2e = [""] * total
    for nt in node_types:
        off = offsets[nt]
        n = int(hd[nt].num_nodes)
        for local_id in range(n):
            global_id = off + local_id
            id2e[global_id] = f"{nt}:{local_id}"
    return id2e

def _select_embedding(store, key_candidates: List[str]) -> Optional[torch.Tensor]:
    for k in key_candidates:
        if k in store and store[k] is not None:
            v = store[k]
            if isinstance(v, torch.Tensor) and v.dim() == 2:
                return v
    return None

def build_ent_semantic(
    hd,
    embed_dim: int,
    embedding_key_map: Dict[str, List[str]],
    default_candidates: List[str],
) -> torch.Tensor:
    chunks: List[torch.Tensor] = []
    for nt in list(hd.node_types):
        store = hd[nt]
        candidates = embedding_key_map.get(nt, default_candidates)
        x = _select_embedding(store, candidates)
        if x is None:
            x = torch.zeros((int(store.num_nodes), embed_dim), dtype=torch.float32)
        x = x.to(torch.float32)
        x = project_to_dim(x, embed_dim)
        chunks.append(x)
    return torch.cat(chunks, dim=0)

def ingest_prothgt_split_graphs(
    train_pt: str,
    val_pt: str,
    test_pt: str,
    out_dir_processed: str,
    embed_dim: int,
    embedding_key_map: Dict[str, List[str]],
    default_candidates: Optional[List[str]] = None,
) -> Dict[str, Any]:
    try:
        import torch_geometric  # noqa
    except Exception as e:
        raise RuntimeError("torch-geometric is required for ProtHGT ingestion") from e

    if default_candidates is None:
        default_candidates = ["x", "feat", "features", "embedding", "emb", "node_emb"]

    train_hd = torch.load(train_pt, map_location="cpu", weights_only=False)
    val_hd = torch.load(val_pt, map_location="cpu", weights_only=False)
    test_hd = torch.load(test_pt, map_location="cpu", weights_only=False)


    offsets, id2type, node_types_arr = _build_type_offsets(train_hd)

    train_triples, rel_names, rel_schema = _extract_rel_schema_and_triples(train_hd, offsets)
    val_triples, _, _ = _extract_rel_schema_and_triples(val_hd, offsets)
    test_triples, _, _ = _extract_rel_schema_and_triples(test_hd, offsets)

    relation_tail_ranges = _build_relation_tail_ranges(offsets, train_hd, rel_schema)
    id2entity = _build_id2entity(train_hd, offsets)

    ent_semantic = build_ent_semantic(train_hd, embed_dim, embedding_key_map, default_candidates)
    ent_struct = torch.zeros_like(ent_semantic)

    meta: Dict[str, Any] = {
        "source": "prothgt",
        "embed_dim": int(embed_dim),
        "num_entities": int(ent_semantic.size(0)),
        "num_relations": int(len(rel_names)),
        "node_type_names": [id2type[i] for i in sorted(id2type.keys())],
        "relation_names": rel_names,
        "relation_schema": [{"src_type": s, "rel": r, "dst_type": d} for (s, r, d) in rel_schema],
        "type_offsets": {k: int(v) for k, v in offsets.items()},
        "relation_tail_ranges": relation_tail_ranges,
        "embedding_key_map": embedding_key_map,
        "default_embedding_candidates": default_candidates,
        "split_files": {"train": train_pt, "val": val_pt, "test": test_pt},
    }

    os.makedirs(out_dir_processed, exist_ok=True)
    write_csv_triples(os.path.join(out_dir_processed, "train.csv"), train_triples)
    write_csv_triples(os.path.join(out_dir_processed, "val.csv"), val_triples)
    write_csv_triples(os.path.join(out_dir_processed, "test.csv"), test_triples)

    save_npy(os.path.join(out_dir_processed, "node_types.npy"), node_types_arr)

    with open(os.path.join(out_dir_processed, "id2entity.txt"), "w") as f:
        for i, s in enumerate(id2entity):
            f.write(f"{i}\t{s}\n")

    with open(os.path.join(out_dir_processed, "id2relation.txt"), "w") as f:
        for i, s in enumerate(rel_names):
            f.write(f"{i}\t{s}\n")

    save_tensor_pt(os.path.join(out_dir_processed, "ent_semantic.pt"), ent_semantic)
    save_tensor_pt(os.path.join(out_dir_processed, "ent_struct.pt"), ent_struct)
    save_json(os.path.join(out_dir_processed, "meta.json"), meta)
    save_json(os.path.join(out_dir_processed, "relation_schema.json"), meta["relation_schema"])

    return meta
