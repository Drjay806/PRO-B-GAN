from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    return x / (x.norm(p=2, dim=dim, keepdim=True) + eps)


class EmbeddingFusion(nn.Module):
    """
    Normalize both sources before fusion.
    alpha can be global, per relation, or per type.
    fused = sigmoid(alpha) * norm(bert) + (1-sigmoid(alpha)) * norm(rgcn)
    """
    def __init__(
        self,
        embed_dim: int,
        num_relations: int,
        num_types: int,
        mode: str,
        init_alpha: float,
        use_layernorm: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.mode = mode

        self.ln_bert = nn.LayerNorm(embed_dim) if use_layernorm else None
        self.ln_rgcn = nn.LayerNorm(embed_dim) if use_layernorm else None

        init_logit = torch.logit(torch.tensor(float(init_alpha)).clamp(1e-4, 1 - 1e-4))

        if mode == "global":
            self.alpha = nn.Parameter(init_logit.clone().view(1))
        elif mode == "per_relation":
            self.alpha = nn.Parameter(init_logit.clone().repeat(num_relations))
        elif mode == "per_type":
            self.alpha = nn.Parameter(init_logit.clone().repeat(num_types))
        else:
            raise ValueError("fusion_mode must be global, per_relation, or per_type")

    def forward(
        self,
        e_rgcn: torch.Tensor,
        e_bert: torch.Tensor,
        r_ids: Optional[torch.Tensor] = None,
        type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.ln_rgcn is not None:
            e_rgcn = self.ln_rgcn(e_rgcn)
            e_bert = self.ln_bert(e_bert)
        else:
            e_rgcn = l2norm(e_rgcn)
            e_bert = l2norm(e_bert)

        if self.mode == "global":
            a = torch.sigmoid(self.alpha).view(1, 1)
        elif self.mode == "per_relation":
            if r_ids is None:
                raise ValueError("r_ids required for per_relation fusion")
            a = torch.sigmoid(self.alpha[r_ids]).unsqueeze(-1)
        else:
            if type_ids is None:
                raise ValueError("type_ids required for per_type fusion")
            a = torch.sigmoid(self.alpha[type_ids]).unsqueeze(-1)

        return a * e_bert + (1.0 - a) * e_rgcn


class RelationGatedNeighborhoodContext(nn.Module):
    def __init__(self, embed_dim: int, context_dim: int, learned_no_ctx: bool):
        super().__init__()
        self.embed_dim = embed_dim
        self.context_dim = context_dim

        self.lin_neigh = nn.Linear(embed_dim, context_dim)
        self.lin_hr = nn.Linear(embed_dim * 2, context_dim)
        self.gate = nn.Linear(context_dim, context_dim)

        self.no_ctx = nn.Parameter(torch.zeros(context_dim)) if learned_no_ctx else None

    def forward(
        self,
        h_emb: torch.Tensor,
        r_emb: torch.Tensor,
        neigh_tail_embs: Optional[torch.Tensor],
    ) -> torch.Tensor:
        bsz = h_emb.shape[0]

        if neigh_tail_embs is None:
            if self.no_ctx is not None:
                return self.no_ctx.view(1, -1).repeat(bsz, 1)
            return torch.zeros((bsz, self.context_dim), device=h_emb.device, dtype=h_emb.dtype)

        neigh_agg = neigh_tail_embs.mean(dim=1)
        neigh_feat = self.lin_neigh(neigh_agg)
        hr_feat = self.lin_hr(torch.cat([h_emb, r_emb], dim=-1))
        g = torch.sigmoid(self.gate(torch.tanh(hr_feat)))
        return g * neigh_feat


class DualModeGenerator(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        noise_dim: int,
        hidden_dim: int,
        dropout: float,
        use_context: bool,
        context_dim: int,
    ):
        super().__init__()
        self.use_context = use_context

        in_dim = embed_dim * 2 + noise_dim + (context_dim if use_context else 0)

        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, embed_dim)
        self.drop = nn.Dropout(dropout)

        self.proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(
        self,
        h_emb: torch.Tensor,
        r_emb: torch.Tensor,
        z: torch.Tensor,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.use_context:
            if context is None:
                raise ValueError("context required when use_context=True")
            x = torch.cat([h_emb, r_emb, z, context], dim=-1)
        else:
            x = torch.cat([h_emb, r_emb, z], dim=-1)

        x = self.drop(F.relu(self.fc1(x)))
        x = self.drop(F.relu(self.fc2(x)))
        out = self.fc3(x)
        out = out + 0.1 * self.proj(out)
        return out


class UnifiedDiscriminator(nn.Module):
    def __init__(self, embed_dim: int, hidden_dim: int, dropout: float, context_dim: int):
        super().__init__()
        in_dim = embed_dim * 3 + context_dim
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        h_emb: torch.Tensor,
        r_emb: torch.Tensor,
        t_emb: torch.Tensor,
        ctx: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([h_emb, r_emb, t_emb, ctx], dim=-1)
        x = self.drop(F.relu(self.fc1(x)))
        x = self.drop(F.relu(self.fc2(x)))
        return self.fc3(x).squeeze(-1)
