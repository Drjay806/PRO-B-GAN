from __future__ import annotations

import os
from typing import Dict, List, Tuple, Optional

import torch
from transformers import AutoTokenizer, AutoModel


def _read_entity2text(path: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2:
                continue
            out[parts[0]] = parts[1]
    return out


def _read_id_list(path: str) -> List[str]:
    ids: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                ids.append(s)
    return ids


def _mean_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
    summed = (last_hidden * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1.0)
    return summed / denom


@torch.no_grad()
def encode_texts(
    texts: List[str],
    model_name: str,
    batch_size: int,
    max_length: int,
    device: str,
    use_cls: bool = False,
) -> torch.Tensor:
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    mdl = AutoModel.from_pretrained(model_name)
    mdl.eval()
    mdl.to(device)

    outs: List[torch.Tensor] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tok(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        out = mdl(**enc)
        if use_cls:
            pooled = out.last_hidden_state[:, 0, :]
        else:
            pooled = _mean_pool(out.last_hidden_state, enc["attention_mask"])
        outs.append(pooled.detach().cpu())
    return torch.cat(outs, dim=0)


def build_entity_semantic_embeddings_from_kgbert_folder(
    raw_dir: str,
    processed_dir: str,
    id2entity_path: str,
    model_name: str,
    batch_size: int = 64,
    max_length: int = 64,
    device: str = "cuda",
    prefer_long: bool = True,
    use_cls: bool = False,
    output_filename: str = "ent_semantic.pt",
) -> str:
    e2t_long = os.path.join(raw_dir, "entity2textlong.txt")
    e2t = os.path.join(raw_dir, "entity2text.txt")

    if prefer_long and os.path.exists(e2t_long):
        e2t_path = e2t_long
    elif os.path.exists(e2t):
        e2t_path = e2t
    else:
        raise FileNotFoundError("No entity2text.txt or entity2textlong.txt found in raw_dir")

    entity2text = _read_entity2text(e2t_path)
    id2entity: List[str] = []
    with open(id2entity_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2:
                continue
            id2entity.append(parts[1])

    texts: List[str] = []
    missing = 0
    for ent in id2entity:
        txt = entity2text.get(ent)
        if txt is None:
            missing += 1
            txt = ent
        texts.append(txt)

    emb = encode_texts(
        texts=texts,
        model_name=model_name,
        batch_size=batch_size,
        max_length=max_length,
        device=device,
        use_cls=use_cls,
    )

    os.makedirs(processed_dir, exist_ok=True)
    out_path = os.path.join(processed_dir, output_filename)
    torch.save(emb, out_path)

    meta_path = os.path.join(processed_dir, "meta.json")
    if os.path.exists(meta_path):
        import json
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        meta["text_embedding"] = {
            "entity2text_path": os.path.basename(e2t_path),
            "model_name": model_name,
            "batch_size": int(batch_size),
            "max_length": int(max_length),
            "use_cls": bool(use_cls),
            "missing_entity_texts": int(missing),
            "output_file": output_filename,
            "embedding_dim": int(emb.size(1)),
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    return out_path
