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

        ent_rgcn_path = os.path.join(cfg.data_dir, cfg.ent_rgcn_path)
        ent_bert_path = os.path.join(cfg.data_dir, cfg.ent_bert_path)
        rel_path = os.path.join(cfg.data_dir, cfg.rel_emb_path)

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

    def build_neighbor_cache(self) -> None:
        cfg = self.cfg
        temp: Dict[Tuple[int, int], list[int]] = {}
        for h, r, t in self.train_triples:
            key = (int(h), int(r))
            temp.setdefault(key, []).append(int(t))

        for key, tails in temp.items():
            uniq = np.unique(np.asarray(tails, dtype=np.int64))
            if uniq.shape[0] > cfg.max_neighbors_per_rel:
                idx = np.random.choice(uniq.shape[0], cfg.max_neighbors_per_rel, replace=False)
                uniq = uniq[idx]
            self.neigh_cache[key] = uniq

    def _entity_emb(self, e_ids: torch.Tensor, r_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        rg = self.ent_rgcn[e_ids]
        be = self.ent_bert[e_ids]

        if self.cfg.fusion_mode == "per_type":
            if self.node_types is None:
                raise ValueError("node_types required for per_type fusion")
            type_ids = torch.from_numpy(self.node_types[e_ids.detach().cpu().numpy()]).to(self.device).long()
            return self.fusion(rg, be, type_ids=type_ids)
        if self.cfg.fusion_mode == "per_relation":
            if r_ids is None:
                raise ValueError("r_ids required for per_relation fusion")
            return self.fusion(rg, be, r_ids=r_ids)
        return self.fusion(rg, be)

    def _mask_and_dropout_neighbors(self, tails: np.ndarray, exclude_t: Optional[int]) -> Optional[np.ndarray]:
        if tails is None or tails.size == 0:
            return None

        out = tails
        if self.cfg.context_mask_leave_one_out and exclude_t is not None:
            out = out[out != int(exclude_t)]
            if out.size == 0:
                return None

        p = float(self.cfg.context_neighbor_dropout)
        if p > 0.0 and out.size > 1:
            keep = np.random.rand(out.size) > p
            if keep.sum() == 0:
                return None
            out = out[keep]

        if out.size == 0:
            return None
        return out

    def _get_context_masked(self, h: torch.Tensor, r: torch.Tensor, true_t: Optional[torch.Tensor]) -> torch.Tensor:
        bsz = h.shape[0]
        h_emb = self._entity_emb(h, r_ids=r)
        r_emb = self.rel_emb[r]

        tail_lists = []
        max_k = 0
        for i in range(bsz):
            key = (int(h[i].item()), int(r[i].item()))
            tails = self.neigh_cache.get(key, None)
            ex = int(true_t[i].item()) if true_t is not None else None
            masked = self._mask_and_dropout_neighbors(tails, ex)
            tail_lists.append(masked)
            if masked is not None:
                max_k = max(max_k, int(masked.size))

        if max_k == 0:
            return self.context_net(h_emb, r_emb, None)

        neigh_tail_embs = torch.zeros((bsz, max_k, self.cfg.embed_dim), device=self.device, dtype=h_emb.dtype)
        for i, tails in enumerate(tail_lists):
            if tails is None:
                continue
            ids = torch.from_numpy(tails).to(self.device).long()
            k = ids.shape[0]
            neigh_tail_embs[i, :k, :] = self._entity_emb(ids, r_ids=r[i].repeat(k))

        return self.context_net(h_emb, r_emb, neigh_tail_embs)

    def _sample_type_constrained(self, r: torch.Tensor, n: int) -> torch.Tensor:
        bsz = r.shape[0]
        out = torch.empty((bsz, n), device=self.device, dtype=torch.long)
        for i in range(bsz):
            rid = int(r[i].item())
            if self.cfg.use_type_constrained_negs and rid in self.relation_tail_ranges:
                lo, hi = self.relation_tail_ranges[rid]
                out[i] = torch.randint(low=lo, high=hi + 1, size=(n,), device=self.device)
            else:
                out[i] = torch.randint(low=0, high=self.num_entities, size=(n,), device=self.device)
        return out

    def _filter_known_true(self, h: torch.Tensor, r: torch.Tensor, cand_t: torch.Tensor) -> torch.Tensor:
        if not self.cfg.use_filtered_negatives:
            return cand_t
        bsz, k = cand_t.shape
        out = cand_t.clone()
        for i in range(bsz):
            key = (int(h[i].item()), int(r[i].item()))
            true_t = self.true_tails_train.get(key, None)
            if true_t is None or true_t.size == 0:
                continue
            true_set = set(true_t.tolist())
            for j in range(k):
                if int(out[i, j].item()) in true_set:
                    tries = 0
                    while tries < 50:
                        rid = int(r[i].item())
                        if self.cfg.use_type_constrained_negs and rid in self.relation_tail_ranges:
                            lo, hi = self.relation_tail_ranges[rid]
                            new_t = int(torch.randint(low=lo, high=hi + 1, size=(1,), device=self.device).item())
                        else:
                            new_t = int(torch.randint(low=0, high=self.num_entities, size=(1,), device=self.device).item())
                        if new_t not in true_set:
                            out[i, j] = new_t
                            break
                        tries += 1
        return out

    def _refresh_hard_miner_snapshot(self, epoch: int) -> None:
        if (epoch - self.miner_epoch_last_refresh) < self.cfg.hard_miner_refresh_epochs:
            return
        with torch.no_grad():
            all_ids = torch.arange(self.num_entities, device=self.device)
            rg = self.ent_rgcn[all_ids]
            be = self.ent_bert[all_ids]
            if self.cfg.fusion_mode == "per_relation":
                r0 = torch.zeros((self.num_entities,), device=self.device, dtype=torch.long)
                fused = self.fusion(rg, be, r_ids=r0)
            elif self.cfg.fusion_mode == "per_type":
                if self.node_types is None:
                    fused = self.fusion(rg, be)
                else:
                    type_ids = torch.from_numpy(self.node_types).to(self.device).long()
                    fused = self.fusion(rg, be, type_ids=type_ids)
            else:
                fused = self.fusion(rg, be)

            self.miner_ent_snapshot = l2norm(fused).detach().cpu()
            self.miner_rel_snapshot = self.rel_emb.detach().cpu()
            self.miner_epoch_last_refresh = epoch

    def _mine_hard_distmult(self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor, hard_k: int, epoch: int) -> torch.Tensor:
        self._refresh_hard_miner_snapshot(epoch)
        assert self.miner_ent_snapshot is not None and self.miner_rel_snapshot is not None

        bsz = h.shape[0]
        pool_k = max(hard_k * self.cfg.hard_miner_pool_mult, hard_k)

        cand = self._sample_type_constrained(r, pool_k)
        cand = self._filter_known_true(h, r, cand)

        ent_snap = self.miner_ent_snapshot.to(self.device)
        rel_snap = self.miner_rel_snapshot.to(self.device)

        h_e = ent_snap[h]
        r_e = rel_snap[r]
        cand_e = ent_snap[cand.reshape(-1)].reshape(bsz, pool_k, -1)

        hr = (h_e * r_e).unsqueeze(1)
        scores = (hr * cand_e).sum(dim=-1)

        top = torch.topk(scores, k=hard_k, dim=1).indices
        hard = torch.gather(cand, 1, top)
        return hard

    def _mixed_negatives(self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor, total_k: int, epoch: int) -> torch.Tensor:
        easy_k = int(total_k * self.cfg.neg_easy_frac)
        med_k = int(total_k * self.cfg.neg_medium_frac)
        hard_k = total_k - easy_k - med_k

        easy = self._filter_known_true(h, r, self._sample_type_constrained(r, easy_k)) if easy_k > 0 else None

        med = None
        if med_k > 0:
            cand = self._sample_type_constrained(r, max(med_k * 4, 64))
            cand = self._filter_known_true(h, r, cand)
            t_e = l2norm(self._entity_emb(t, r_ids=r))
            cand_e = l2norm(self._entity_emb(cand.reshape(-1), r_ids=r.repeat_interleave(cand.shape[1])).reshape(h.shape[0], -1, self.cfg.embed_dim))
            sims = torch.einsum("bd,bkd->bk", t_e, cand_e)
            order = torch.argsort(sims, dim=1, descending=True)
            mid_start = max((cand.shape[1] // 2) - (med_k // 2), 0)
            pick = order[:, mid_start:mid_start + med_k]
            med = torch.gather(cand, 1, pick)

        hard = self._mine_hard_distmult(h, r, t, hard_k, epoch) if hard_k > 0 else None

        parts = [x for x in [easy, med, hard] if x is not None and x.numel() > 0]
        if not parts:
            return self._filter_known_true(h, r, self._sample_type_constrained(r, total_k))
        out = torch.cat(parts, dim=1)
        if out.shape[1] != total_k:
            out = out[:, :total_k]
        return out

    def _retrieval_margin_loss(self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor, pred: torch.Tensor, epoch: int) -> torch.Tensor:
        neg = self._mixed_negatives(h, r, t, self.cfg.retrieval_neg_k, epoch)
        t_e = l2norm(self._entity_emb(t, r_ids=r))
        neg_e = l2norm(self._entity_emb(neg.reshape(-1), r_ids=r.repeat_interleave(neg.shape[1])).reshape(h.shape[0], -1, self.cfg.embed_dim))

        pred_n = l2norm(pred)
        pos = torch.einsum("bd,bd->b", pred_n, t_e)
        neg_s = torch.einsum("bd,bkd->bk", pred_n, neg_e)
        hardest = neg_s.max(dim=1).values
        margin = float(self.cfg.retrieval_margin)
        return F.relu(margin - pos + hardest).mean()

    def _manifold_regularizer(self, pred: torch.Tensor, t: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        pred_n = l2norm(pred)
        real_n = l2norm(self._entity_emb(t, r_ids=r))

        mean_loss = (pred_n.mean(dim=0) - real_n.mean(dim=0)).pow(2).mean()
        std_loss = (pred_n.std(dim=0) - real_n.std(dim=0)).pow(2).mean()

        norm_loss = (pred.norm(dim=-1) - float(self.cfg.norm_target)).abs().mean()
        return mean_loss + std_loss + 0.1 * norm_loss

    @torch.no_grad()
    def eval_hits_at_k(self, triples: np.ndarray, k: int = 10) -> float:
        self.generator.eval()
        self.context_net.eval()
        self.fusion.eval()

        total = int(triples.shape[0])
        hits = 0

        all_ids = torch.arange(self.num_entities, device=self.device)
        if self.cfg.fusion_mode == "per_relation":
            r0 = torch.zeros((self.num_entities,), device=self.device, dtype=torch.long)
            ent_all = l2norm(self._entity_emb(all_ids, r_ids=r0))
        elif self.cfg.fusion_mode == "per_type":
            ent_all = l2norm(self._entity_emb(all_ids))
        else:
            ent_all = l2norm(self._entity_emb(all_ids))

        faiss_index = None
        if self.cfg.use_faiss and self.faiss is not None:
            import numpy as _np
            xb = ent_all.detach().cpu().numpy().astype(_np.float32)
            faiss_index = self.faiss.IndexFlatIP(self.cfg.embed_dim)
            faiss_index.add(xb)

        for start in range(0, total, self.cfg.eval_chunk_size):
            end = min(start + self.cfg.eval_chunk_size, total)
            batch = triples[start:end]
            h = torch.from_numpy(batch[:, 0]).to(self.device).long()
            r = torch.from_numpy(batch[:, 1]).to(self.device).long()
            t = torch.from_numpy(batch[:, 2]).to(self.device).long()

            ctx = self._get_context_masked(h, r, true_t=None)
            z = torch.randn((h.shape[0], self.cfg.noise_dim), device=self.device)
            pred = self.generator(self._entity_emb(h, r_ids=r), self.rel_emb[r], z, ctx)
            pred = l2norm(pred)

            if faiss_index is not None:
                import numpy as _np
                q = pred.detach().cpu().numpy().astype(_np.float32)
                _, I = faiss_index.search(q, k)
                topk = torch.from_numpy(I).to(self.device).long()
            else:
                scores = pred @ ent_all.t()
                if self.cfg.use_filtered_eval:
                    for i in range(h.shape[0]):
                        key = (int(h[i].item()), int(r[i].item()))
                        true_tails = self.true_tails_all.get(key, None)
                        if true_tails is None or true_tails.size == 0:
                            continue
                        target = int(t[i].item())
                        for tt in true_tails.tolist():
                            if tt != target:
                                scores[i, tt] = -1e9
                topk = torch.topk(scores, k=k, dim=1).indices

            hits += (topk == t.unsqueeze(1)).any(dim=1).sum().item()

        self.generator.train()
        self.context_net.train()
        self.fusion.train()
        return float(hits) / float(total + 1e-9)

    def pretrain_epoch(self, loader: DataLoader, epoch: int) -> float:
        cfg = self.cfg
        self.generator.train()
        self.context_net.train()
        self.fusion.train()

        total_loss = 0.0
        steps = 0

        for step, batch in enumerate(loader):
            batch = batch.to(self.device)
            h = batch[:, 0].long()
            r = batch[:, 1].long()
            t = batch[:, 2].long()

            ctx = self._get_context_masked(h, r, true_t=t)

            z = torch.randn((h.shape[0], cfg.noise_dim), device=self.device)
            h_e = self._entity_emb(h, r_ids=r)
            r_e = self.rel_emb[r]
            pred = self.generator(h_e, r_e, z, ctx)

            t_e = self._entity_emb(t, r_ids=r)

            mse = F.mse_loss(pred, t_e)
            cos = 1.0 - F.cosine_similarity(pred, t_e, dim=-1).mean()
            rank = self._retrieval_margin_loss(h, r, t, pred, epoch)
            manifold = self._manifold_regularizer(pred, t, r) * float(cfg.manifold_loss_weight)

            loss = mse + cos + rank + manifold

            self.opt_g.zero_grad(set_to_none=True)
            self.opt_c.zero_grad(set_to_none=True)
            self.opt_f.zero_grad(set_to_none=True)
            loss.backward()
            self.opt_g.step()
            self.opt_c.step()
            self.opt_f.step()

            total_loss += float(loss.item())
            steps += 1

            if cfg.log_every > 0 and (step + 1) % cfg.log_every == 0:
                print(f"[Pretrain] epoch {epoch} step {step+1} loss={loss.item():.4f}")

        return total_loss / max(steps, 1)

    def adversarial_epoch(self, loader: DataLoader, epoch: int) -> Dict[str, float]:
        cfg = self.cfg
        self.generator.train()
        self.context_net.train()
        self.fusion.train()
        if self.discriminator is not None:
            self.discriminator.train()

        g_total = 0.0
        d_total = 0.0
        steps = 0

        for step, batch in enumerate(loader):
            batch = batch.to(self.device)
            h = batch[:, 0].long()
            r = batch[:, 1].long()
            t = batch[:, 2].long()

            ctx = self._get_context_masked(h, r, true_t=t)

            h_e = self._entity_emb(h, r_ids=r)
            r_e = self.rel_emb[r]
            t_e = self._entity_emb(t, r_ids=r)

            if self.discriminator is not None and self.opt_d is not None:
                with torch.no_grad():
                    z = torch.randn((h.shape[0], cfg.noise_dim), device=self.device)
                    fake = self.generator(h_e, r_e, z, ctx)

                real_logit = self.discriminator(h_e, r_e, t_e, ctx)
                fake_logit = self.discriminator(h_e, r_e, fake, ctx)

                real_y = torch.full_like(real_logit, float(cfg.label_smoothing_real))
                fake_y = torch.full_like(fake_logit, float(cfg.label_smoothing_fake))

                d_loss = self.bce(real_logit, real_y) + self.bce(fake_logit, fake_y)

                self.opt_d.zero_grad(set_to_none=True)
                d_loss.backward()
                self.opt_d.step()
                d_total += float(d_loss.item())

            z = torch.randn((h.shape[0], cfg.noise_dim), device=self.device)
            pred = self.generator(h_e, r_e, z, ctx)

            mse = F.mse_loss(pred, t_e)
            cos = 1.0 - F.cosine_similarity(pred, t_e, dim=-1).mean()
            rank = self._retrieval_margin_loss(h, r, t, pred, epoch)
            manifold = self._manifold_regularizer(pred, t, r) * float(cfg.manifold_loss_weight)

            if self.discriminator is not None:
                adv_logit = self.discriminator(h_e, r_e, pred, ctx)
                adv = self.bce(adv_logit, torch.ones_like(adv_logit))
            else:
                adv = torch.tensor(0.0, device=self.device)

            g_loss = mse + cos + rank + manifold + adv

            self.opt_g.zero_grad(set_to_none=True)
            self.opt_c.zero_grad(set_to_none=True)
            self.opt_f.zero_grad(set_to_none=True)
            g_loss.backward()
            self.opt_g.step()
            self.opt_c.step()
            self.opt_f.step()

            g_total += float(g_loss.item())
            steps += 1

            if cfg.log_every > 0 and (step + 1) % cfg.log_every == 0:
                d_avg = d_total / max(steps, 1)
                print(f"[Adv] epoch {epoch} step {step+1} g_loss={g_loss.item():.4f} d_loss={d_avg:.4f}")

        return {"g_loss": g_total / max(steps, 1), "d_loss": d_total / max(steps, 1)}

    def train(self) -> None:
        cfg = self.cfg
        print("Phase A: neighbor cache")
        self.build_neighbor_cache()

        loader = DataLoader(TripletDataset(self.train_triples), batch_size=cfg.batch_size, shuffle=True, drop_last=True)

        for e in range(self.start_epoch, self.start_epoch + cfg.pretrain_epochs):
            loss = self.pretrain_epoch(loader, e)
            if (e + 1) % cfg.save_every == 0:
                self._save_checkpoint(e, "pretrain_last")
            val_h10 = self.eval_hits_at_k(self.val_triples, k=10)
            print(f"[Pretrain] epoch {e} loss={loss:.4f} val_hit@10={val_h10:.4f}")

        adv_start = self.start_epoch + cfg.pretrain_epochs
        for e in range(adv_start, adv_start + cfg.adversarial_epochs):
            stats = self.adversarial_epoch(loader, e)
            if (e + 1) % cfg.save_every == 0:
                self._save_checkpoint(e, "last")
            val_h10 = self.eval_hits_at_k(self.val_triples, k=10)
            print(f"[Adv] epoch {e} g_loss={stats['g_loss']:.4f} d_loss={stats['d_loss']:.4f} val_hit@10={val_h10:.4f}")

        val_h10 = self.eval_hits_at_k(self.val_triples, k=10)
        test_h10 = self.eval_hits_at_k(self.test_triples, k=10)
        print(f"final_val hit@10={val_h10:.4f}")
        print(f"final_test hit@10={test_h10:.4f}")
        self._save_checkpoint(adv_start + cfg.adversarial_epochs - 1, "final")
