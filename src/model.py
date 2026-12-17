"""Support-conditioned grader (Section III-E/F of the paper), written from scratch.

    h  = Proj(MeanPool(Enc("Question: q Reference Answer: r Student Answer: a")))
    e_k = psi(y_k)                     psi: 1 -> 128 -> d
    s_k = rho([h_k ; e_k])             rho: Linear(2d, d) + LN + GELU + Dropout
    c_q, alpha = MHA(query=h_q, key=value={s_k})            8 heads, dropout 0.1
    c_s = sum_k alpha_k s_k
    u  = Dropout(GELU(LN(W [h_q ; c_q ; c_s (; z)])))
    y_hat = sigmoid(MLP(u))            d -> 256 -> 1           (use_prior=False)

Support-grade prior (use_prior=True, DEFAULT):
    p_k   = softmax(cos(r_q - mu, r_k - mu) / tau)     r = mean-pooled encoder output,
                                                       mu = mean of the K support r_k,
                                                       tau learnable (init 0.05)
    y0    = sum_k p_k y_k                              similarity-weighted support grade
    y_hat = sigmoid(logit(y0) + MLP(u))                last MLP layer zero-initialized
At initialization the model therefore equals a similarity-weighted kNN over the supports,
and training learns a correction. Without it the trained model only matched the
training-free kNN baseline on AR-ASAG (sanity runs, validation QWK).

Switches (for the ablation):
  use_xattn=False -> c_q = h_q, c_s = mean_k s_k           (paper's "support baseline")
  k == 0          -> c_q = h_q, c_s = 0, no prior            (query-only baseline)
  use_prior=False -> no support-grade prior (the output layer of the final model)
  grade_stats     -> z = MLP([mean, std, min, max, range] of support grades), 5 -> 64 -> d
  fuse_query=True -> h_q is concatenated in the fusion (DEFAULT). The earlier fusion
                     used only [c_q ; c_s]: then the query reaches the prediction ONLY through the
                     attention weights over 7 supports. In tests/test_model.py that model cannot
                     even fit its training set (prediction spread stays ~0.02 while the target
                     spread is 0.26), while the version with h_q fits it. The K=0 and no-cross-
                     attention variants already use h_q, so including it also makes the ablation
                     consistent. Use --no-fuse-query to reproduce the old Eq. (10).

The query and support responses share ONE encoder. Only the last `n_trainable` transformer
layers are trained. Frozen layers have requires_grad=False, so autograd stores no
activations for them (memory is saved without any custom forward).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_text(question: str, reference: str, answer: str, prefix: str = "") -> str:
    return f"{prefix}Question: {question} Reference Answer: {reference} Student Answer: {answer}"


class SharedEncoder(nn.Module):
    def __init__(self, backbone: nn.Module, n_trainable: int = 8):
        super().__init__()
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad = False
        layers = self.backbone.encoder.layer
        if n_trainable > len(layers):
            raise ValueError(f"n_trainable={n_trainable} > {len(layers)} layers")
        self.trainable_layers = list(layers[len(layers) - n_trainable:]) if n_trainable > 0 else []
        for layer in self.trainable_layers:
            for p in layer.parameters():
                p.requires_grad = True
        self.dim = self.backbone.config.hidden_size

    def forward(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        return (h * m).sum(1) / m.sum(1).clamp(min=1.0)


def _block(i, o, p=0.10):
    return nn.Sequential(nn.Linear(i, o), nn.LayerNorm(o), nn.GELU(), nn.Dropout(p))


class SupportGrader(nn.Module):
    def __init__(self, encoder: SharedEncoder, use_xattn=True, grade_stats=False, fuse_query=True,
                 use_prior=True, tau_init=0.05, n_heads=8, dropout=0.10):
        super().__init__()
        self.use_prior = use_prior
        self.log_tau = nn.Parameter(torch.tensor(float(torch.log(torch.tensor(tau_init)))))
        d = encoder.dim
        self.encoder = encoder
        self.use_xattn, self.grade_stats, self.fuse_query = use_xattn, grade_stats, fuse_query
        self.answer_proj = _block(d, d, dropout)
        self.grade_emb = nn.Sequential(nn.Linear(1, 128), nn.GELU(), nn.Linear(128, d))
        self.support_proj = _block(2 * d, d, dropout)
        self.mha = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        n_in = 2 + int(grade_stats) + int(fuse_query)
        if grade_stats:
            self.stats_mlp = nn.Sequential(nn.Linear(5, 64), nn.GELU(), nn.Linear(64, d))
        self.fusion = _block(n_in * d, d, dropout)
        self.head = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, 1))
        if use_prior:  # start exactly at the prior: correction = 0
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    def encode_raw(self, input_ids, attention_mask):
        return self.encoder(input_ids, attention_mask)

    def encode(self, input_ids, attention_mask):
        return self.answer_proj(self.encoder(input_ids, attention_mask))

    def prior(self, rq, rs, ys):
        mu = rs.mean(0, keepdim=True)              # supports only: no dependence between queries
        a = F.normalize((rq - mu).float(), dim=-1)
        b = F.normalize((rs - mu).float(), dim=-1)
        p = torch.softmax(a @ b.T / self.log_tau.exp().float(), dim=-1)
        return p @ ys.float()

    def forward_from_reps(self, hq, hs=None, ys=None, rq=None, rs=None):
        """hq: [B, d] projected query reps; hs: [K, d] projected support reps of THE SAME
        question; ys: [K] support grades; rq / rs: raw (pre-projection) reps, needed for the
        prior. All queries in a call belong to one question (they share its support set)."""
        B, d = hq.shape
        if hs is None or hs.shape[0] == 0:
            cq, cs, alpha = hq, torch.zeros_like(hq), None
            z = torch.zeros_like(hq) if self.grade_stats else None
        else:
            s = self.support_proj(torch.cat([hs, self.grade_emb(ys.view(-1, 1).to(hs.dtype))], -1))  # [K, d]
            if self.use_xattn:
                kv = s.unsqueeze(0).expand(B, -1, -1)
                cq, w = self.mha(hq.unsqueeze(1), kv, kv, need_weights=True, average_attn_weights=True)
                cq, alpha = cq.squeeze(1), w.squeeze(1)                    # [B, d], [B, K]
                cs = alpha @ s
            else:
                cq, cs, alpha = hq, s.mean(0, keepdim=True).expand(B, -1), None
            if self.grade_stats:
                y = ys.float()
                std = y.std(unbiased=False) if y.numel() > 1 else y.new_zeros(())
                v = torch.stack([y.mean(), std, y.min(), y.max(), y.max() - y.min()]).to(hq.dtype)
                z = self.stats_mlp(v).unsqueeze(0).expand(B, -1)
        parts = ([hq] if self.fuse_query else []) + [cq, cs]
        if self.grade_stats:
            parts.append(z)
        u = self.fusion(torch.cat(parts, -1))
        delta = self.head(u).squeeze(-1).float()
        if self.use_prior and hs is not None and hs.shape[0] > 0:
            if rq is None or rs is None:
                raise ValueError("use_prior needs the raw reps rq and rs")
            y0 = self.prior(rq, rs, ys).clamp(0.02, 0.98)
            return torch.sigmoid(torch.log(y0) - torch.log1p(-y0) + delta), alpha
        return torch.sigmoid(delta), alpha


class CrossGrader(nn.Module):
    """Comparative cross-encoder (exploration candidate).

    Each (query, graded support) pair is read JOINTLY by the encoder:
        <s> Question + Reference + Student Answer: a_q </s></s> Graded Answer: a_k </s>
    so token-level differences between the two answers are visible to attention.
    For every pair k the model outputs
        vote_k = sigmoid(logit(y_k) + delta_k)      "a_q deserves y_k corrected by delta_k"
        w_k                                          how informative this comparison is
    and predicts y_hat = sum_k softmax(w)_k * vote_k.
    The last layers of both heads are zero-initialized, so at the start y_hat equals the
    support mean and training learns the comparisons. An auxiliary loss asks every vote to
    match the query grade (each comparison is its own training signal).
    """

    arch = "cross"

    def __init__(self, encoder: SharedEncoder, dropout=0.10):
        super().__init__()
        d = encoder.dim
        self.encoder = encoder
        self.grade_emb = nn.Sequential(nn.Linear(1, 128), nn.GELU(), nn.Linear(128, d))
        self.pair = _block(2 * d, d, dropout)
        self.delta = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, 1))
        self.weight = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, 1))
        for head in (self.delta, self.weight):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, input_ids, attention_mask, ys, n_queries):
        """input_ids: [B*K, L] pairs ordered query-major (q0s0, q0s1, ..., q1s0, ...)."""
        K = ys.shape[0]
        v = self.encoder(input_ids, attention_mask).view(n_queries, K, -1)
        g = self.grade_emb(ys.view(-1, 1).to(v.dtype)).unsqueeze(0).expand(n_queries, -1, -1)
        h = self.pair(torch.cat([v, g], -1))
        y0 = ys.float().clamp(0.02, 0.98)
        votes = torch.sigmoid(torch.log(y0) - torch.log1p(-y0) + self.delta(h).squeeze(-1).float())
        pi = torch.softmax(self.weight(h).squeeze(-1).float(), dim=-1)
        return (pi * votes).sum(-1), votes, pi
