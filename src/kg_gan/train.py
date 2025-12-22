from __future__ import annotations

import os
import json
from dataclasses import asdict
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import Config, ensure_dir, resolve_device, set_seed
from .data import (
    TripletDataset,
    build_true_tails_map,
    compute_num_entities_relations,
    load_embedding,
    load_node_types,
)
from .models import (
    DualModeGenerator,
    EmbeddingFusion,
    RelationGatedNeighborhoodContext,
    UnifiedDiscriminator,
    l2norm,
)


def distmult_score(h: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return (h * r * t).sum(dim=-1)


def _pick_first_existing(data_dir: str, candidates: list[str]) -> Optional[str]:
    for fn in candidates:
        p = os.path.join(data_dir, fn)
        if os.path.exists(p):
            return p
    return None


class KGGANTrainer:
    def __init__(self, cfg: Config, train_triples: np.ndarray, val_triples: np.ndarray, test_triples: np.ndarray, meta: Dict[str, Any]):
        self.cfg = cfg
        set_seed(cfg.seed)
        self.device = resolve_device(cfg.device)

        self.train_triples = train_triples
        self.val_triples = val_triples
        self.test_triples = test_triples
        self.meta = meta or {}

        self.num_entities, self.num_relations = compute_num_entities_relations(train_triples, val_triples, test_triples)

        ensure_dir(cfg.output_dir)
        with open(os.path.join(cfg.output_dir, "config.json"), "w") as f:
            json.dump(asdict(cfg), f, indent=2)

        self.relation_tail_ranges: Dict[int, Tuple[int, int]] = {}
        rtr = self.meta.get("relation_tail_ranges", None)
        if isinstance(rtr, dict):
            for k, v in rtr.items():
                rid = int(k)
                self.relation_tail_ranges[rid] = (int(v[0]), int(v[1]))

        # -----------------------------
        # Embedding file auto-selection
        # -----------------------------
        # RGCN branch (structural-refined preferred)
        ent_rgcn_path = _pick_first_existing(
            cfg.data_dir,
            [
                cfg.ent_rgcn_path,              # usually ent_semantic_rgcn.pt
                "ent_semantic_rgcn.pt",
                "ent_rgcn.pt",
                "ent_semantic.pt",              # ProtHGT
                "ent_bert.pt",                  # KG-BERT fallback
            ],
        )
        if ent_rgcn_path is None:
            raise FileNotFoundError(
                f"No entity embeddings found in {cfg.data_dir}. "
                f"Tried: {cfg.ent_rgcn_path}, ent_semantic_rgcn.pt, ent_rgcn.pt, ent_semantic.pt, ent_bert.pt"
            )

        # BERT/semantic branch (KG-BERT preferred, but fall back to ProtHGT semantic or RGCN if needed)
        ent_bert_path = _pick_first_existing(
            cfg.data_dir,
            [
                cfg.ent_bert_path,             
                "ent_bert.pt",
                "ent_semantic.pt",
                "ent_semantic_rgcn.pt",
                "ent_rgcn.pt",
            ],
        )
        if ent_bert_path is None:
            # As a last resort, reuse the rgcn branch path
            ent_bert_path = ent_rgcn_path

        # Relation embeddings
        rel_path = _pick_first_existing(
            cfg.data_dir,
            [
                cfg.rel_emb_path,               
                "rel_rgcn.pt",
                "rel_emb.pt",
            ],
        )
        if rel_path is None:
            raise FileNotFoundError(
                f"No relation embeddings found in {cfg.data_dir}. Tried: {cfg.rel_emb_path}, rel_rgcn.pt, rel_emb.pt"
            )

        self.ent_rgcn = load_embedding(ent_rgcn_path, cfg.embed_dim).to(self.device)
        self.ent_bert = load_embedding(ent_bert_path, cfg.embed_dim).to(self.device)
        self.rel_emb = load_embedding(rel_path, cfg.embed_dim).to(self.device)

        self.node_types: Optional[np.ndarray] = None
        self.num_types: int = 1
        if cfg.node_types_path:
            self.node_types = load_node_types(os.path.join(cfg.data_dir, cfg.node_types_path), self.num_entities)
            self.num_types = int(self.node_types.max()) + 1

        self.fusion = EmbeddingFusion(
            embed_dim=cfg.embed_dim,
            num_relations=self.num_relations,
            num_types=self.num_types,
            mode=cfg.fusion_mode,
            init_alpha=cfg.fusion_init_alpha,
            use_layernorm=True,
        ).to(self.device)

        self.context_net = RelationGatedNeighborhoodContext(cfg.embed_dim, cfg.context_dim, learned_no_ctx=cfg.no_context_learned).to(self.device)

        self.generator = DualModeGenerator(
            embed_dim=cfg.embed_dim,
            noise_dim=cfg.noise_dim,
            hidden_dim=cfg.gen_hidden,
            dropout=cfg.gen_dropout,
            use_context=cfg.gen_use_context,
            context_dim=cfg.context_dim,
        ).to(self.device)

        self.discriminator: Optional[UnifiedDiscriminator] = None
        if cfg.use_discriminator:
            self.discriminator = UnifiedDiscriminator(
                embed_dim=cfg.embed_dim,
                hidden_dim=cfg.disc_hidden,
                dropout=cfg.disc_dropout,
                context_dim=cfg.context_dim,
            ).to(self.device)

        self.opt_g = torch.optim.Adam(self.generator.parameters(), lr=cfg.lr_gen, weight_decay=cfg.weight_decay)
        self.opt_c = torch.optim.Adam(self.context_net.parameters(), lr=cfg.lr_gen, weight_decay=cfg.weight_decay)
        self.opt_f = torch.optim.Adam(self.fusion.parameters(), lr=cfg.lr_fusion, weight_decay=cfg.weight_decay)

        self.opt_d: Optional[torch.optim.Optimizer] = None
        if self.discriminator is not None:
            self.opt_d = torch.optim.Adam(self.discriminator.parameters(), lr=cfg.lr_disc, weight_decay=cfg.weight_decay)

        self.bce = nn.BCEWithLogitsLoss()

        self.neigh_cache: Dict[Tuple[int, int], np.ndarray] = {}
        self.true_tails_train = build_true_tails_map(self.train_triples)
        self.true_tails_all = build_true_tails_map(np.concatenate([self.train_triples, self.val_triples, self.test_triples], axis=0))

        self.miner_ent_snapshot: Optional[torch.Tensor] = None
        self.miner_rel_snapshot: Optional[torch.Tensor] = None
        self.miner_epoch_last_refresh: int = -10

        self.start_epoch = 0
        if cfg.resume_path:
            self._load_checkpoint(cfg.resume_path)

        self._maybe_init_faiss()

    def _maybe_init_faiss(self) -> None:
        self.faiss = None
        if not self.cfg.use_faiss:
            return
        try:
            import faiss  # type: ignore
        except Exception:
            self.cfg.use_faiss = False
            return
        self.faiss = faiss

    def _save_checkpoint(self, epoch: int, tag: str) -> str:
        path = os.path.join(self.cfg.output_dir, f"ckpt_{tag}.pt")
        payload = {
            "epoch": epoch,
            "generator": self.generator.state_dict(),
            "context_net": self.context_net.state_dict(),
            "fusion": self.fusion.state_dict(),
            "opt_g": self.opt_g.state_dict(),
            "opt_c": self.opt_c.state_dict(),
            "opt_f": self.opt_f.state_dict(),
            "ent_rgcn": self.ent_rgcn.detach().cpu(),
            "ent_bert": self.ent_bert.detach().cpu(),
            "rel_emb": self.rel_emb.detach().cpu(),
            "neigh_cache": self.neigh_cache,
            "miner_epoch_last_refresh": self.miner_epoch_last_refresh,
        }
        if self.discriminator is not None and self.opt_d is not None:
            payload["discriminator"] = self.discriminator.state_dict()
            payload["opt_d"] = self.opt_d.state_dict()

        torch.save(payload, path)
        return path

    def _load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location="cpu")
        self.start_epoch = int(ckpt.get("epoch", 0)) + 1

        self.generator.load_state_dict(ckpt["generator"])
        self.context_net.load_state_dict(ckpt["context_net"])
        self.fusion.load_state_dict(ckpt["fusion"])

        self.opt_g.load_state_dict(ckpt["opt_g"])
        self.opt_c.load_state_dict(ckpt["opt_c"])
        self.opt_f.load_state_dict(ckpt["opt_f"])

        self.ent_rgcn = ckpt["ent_rgcn"].to(self.device)
        self.ent_bert = ckpt["ent_bert"].to(self.device)
        self.rel_emb = ckpt["rel_emb"].to(self.device)

        self.neigh_cache = ckpt.get("neigh_cache", {})
        self.miner_epoch_last_refresh = int(ckpt.get("miner_epoch_last_refresh", -10))

        if self.discriminator is not None and self.opt_d is not None and "discriminator" in ckpt:
            self.discriminator.load_state_dict(ckpt["discriminator"])
            self.opt_d.load_state_dict(ckpt["opt_d"])

    # The rest of your file stays unchanged below this point.
    # Keep all remaining methods exactly as they are in your current trainer.py.
