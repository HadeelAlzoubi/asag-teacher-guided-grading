"""Train and evaluate the support-conditioned grader on the SAME question-level splits and
support sets that run_experiments.py produced (so the main model, the simple baselines and
the LLM are compared on identical supports and queries).

Hyperparameters follow Section III-H of the paper, with two changes made after the first
sanity run (decided from the VALIDATION curve only): with ~29 updates per epoch on AR-ASAG,
a fixed 200-update warm-up lasted ~7 epochs (validation QWK stayed near 0 until epoch 6)
and validation QWK was still rising at the 15-epoch cap. Hence:
  AdamW (wd 0.01, not applied to biases/LayerNorm), last 8 encoder layers trained with
  layer-wise LR decay (top layer 1e-5, x0.90 per lower layer), task layers 2e-4,
  linear warm-up over the first 6% of planned updates, LR x0.5 after 2 epochs without
  validation-QWK gain, batch 16 queries x 2 accumulation steps, grad-norm clip 1.0, <= 30 epochs,
  early stop after 3 epochs without gain, EMA decay min(0.999, (1+t)/(10+t)),
  validation and test with the EMA weights, Smooth L1 loss (+ optional pairwise loss).

Leakage guards (checked, the run stops if violated):
  * train / val / test question sets are disjoint;
  * a query is never in its own support set;
  * test questions are only touched once, after training, with the selected checkpoint.

Batching: every mini-batch holds queries of ONE question, so its support set is encoded
once per step (mathematically the same model, about 3x cheaper than re-encoding the
supports for every query).

Resumable: each (config, strategy, seed, draw, fold) writes its own prediction file; a
re-run skips the files that exist. Safe with Colab disconnects.

Examples
  # main model, diversity supports from round 2, 3 seeds, E5 backbone
  python train_model.py --data data/ar_asag.csv --results results_e5/ar_asag --strategy diversity \
      --seeds 0 1 2 --backbone intfloat/multilingual-e5-large --name main_e5 --out model_runs/ar_asag
  # ablation: no cross-attention
  python train_model.py ... --no-xattn --name noxattn_e5
  # query-only (K = 0)
  python train_model.py ... --k 0 --name k0_e5
  # cross-dataset: train on all AR-ASAG questions, test on ASASG with its own supports
  python train_model.py --data data/ar_asag.csv --results results_e5/ar_asag --strategy diversity \
      --target-data data/asasg.csv --target-results results_e5/asasg --seeds 0 1 2 --name xfer_e5 \
      --out model_runs/xfer_asasg
  # summary table of everything in an output folder
  python train_model.py --summarize model_runs/ar_asag
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import metrics as M
import support_selection as SS
from data import filter_min_responses, load_dataset
from model import CrossGrader, SharedEncoder, SupportGrader, build_text


# ----------------------------------------------------------------------------- utils
def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def check_split(split, rec):
    a, b, c = map(set, (split["train"], split["val"], split["test"]))
    assert not (a & b or a & c or b & c), "question overlap between train/val/test"
    for q in a | b | c:
        if q in rec:
            s, qq = set(rec[q]["support"]), set(rec[q]["query"])
            assert not (s & qq), f"query inside its own support set (question {q})"


class Tok:
    """Pre-tokenizes every response once; collates batches with dynamic padding."""

    def __init__(self, tokenizer, df, max_length, prefix):
        texts = [build_text(q, r, a, prefix) for q, r, a in zip(df.question, df.reference, df.answer)]
        enc = tokenizer(texts, truncation=True, max_length=max_length)
        self.ids = dict(zip(df.response_id, enc["input_ids"]))
        # same input WITHOUT the reference answer (used only by --ref-dropout during training)
        nr = [f"{prefix}Question: {q} Student Answer: {a}" for q, a in zip(df.question, df.answer)]
        self.ids_noref = dict(zip(df.response_id, tokenizer(nr, truncation=True, max_length=max_length)["input_ids"]))
        self.pad = tokenizer.pad_token_id

    def batch(self, rids, device, noref=False):
        src = self.ids_noref if noref else self.ids
        seqs = [src[r] for r in rids]
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), self.pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
            mask[i, :len(s)] = 1
        return ids.to(device), mask.to(device)


class PairTok:
    """Cross-encoder inputs: <s> A </s></s> B </s>, A = question + reference + query answer,
    B = graded support answer. Pieces are tokenized once and joined per batch."""

    def __init__(self, tokenizer, df, max_a=224, max_b=96, prefix=""):
        a_txt = [build_text(q, r, a, prefix) for q, r, a in zip(df.question, df.reference, df.answer)]
        b_txt = [f"Graded Answer: {a}" for a in df.answer]
        A = tokenizer(a_txt, add_special_tokens=False, truncation=True, max_length=max_a)["input_ids"]
        Bt = tokenizer(b_txt, add_special_tokens=False, truncation=True, max_length=max_b)["input_ids"]
        self.a, self.b = dict(zip(df.response_id, A)), dict(zip(df.response_id, Bt))
        self.bos, self.eos, self.pad = tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id
        if self.bos is None:
            self.bos = tokenizer.cls_token_id
        if self.eos is None:
            self.eos = tokenizer.sep_token_id

    def pairs(self, query_ids, support_ids, device):
        seqs = [[self.bos] + self.a[q] + [self.eos, self.eos] + self.b[s] + [self.eos]
                for q in query_ids for s in support_ids]
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), self.pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
            mask[i, :len(s)] = 1
        return ids.to(device), mask.to(device)


class EMA:
    def __init__(self, model):
        self.params = {n: p for n, p in model.named_parameters() if p.requires_grad}
        self.shadow = {n: p.detach().clone() for n, p in self.params.items()}
        self.backup = None

    @torch.no_grad()
    def update(self, t):
        d = min(0.999, (1 + t) / (10 + t))
        for n, p in self.params.items():
            self.shadow[n].mul_(d).add_(p.detach(), alpha=1 - d)

    def apply(self):
        self.backup = {n: p.detach().clone() for n, p in self.params.items()}
        for n, p in self.params.items():
            p.data.copy_(self.shadow[n])

    def restore(self):
        for n, p in self.params.items():
            p.data.copy_(self.backup[n])
        self.backup = None


def trainable_state(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def load_trainable_state(model, state):
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in state:
                p.copy_(state[n].to(p.device))


def param_groups(model, a):
    layers = model.encoder.trainable_layers
    groups, seen = [], set()

    def add(params, lr):
        # standard rule: no weight decay on 1-D tensors (biases, LayerNorm weights)
        dec = [p for n, p in params if p.requires_grad and p.ndim > 1]
        nodec = [p for n, p in params if p.requires_grad and p.ndim <= 1]
        for ps, wd in ((dec, a.weight_decay), (nodec, 0.0)):
            if ps:
                groups.append({"params": ps, "lr": lr, "base_lr": lr, "weight_decay": wd})
        seen.update(id(p) for _, p in params)

    for depth, layer in enumerate(reversed(layers)):           # depth 0 = top layer
        add(list(layer.named_parameters()), a.lr_encoder * (a.lr_decay ** depth))
    rest = [(n, p) for n, p in model.named_parameters() if p.requires_grad and id(p) not in seen]
    add(rest, a.lr_head)
    n_groups = sum(len(g["params"]) for g in groups)
    n_train = sum(1 for p in model.parameters() if p.requires_grad)
    assert n_groups == n_train, "some trainable parameters are missing from the optimizer"
    return groups


def build_model(a, device):
    from transformers import AutoModel
    try:
        backbone = AutoModel.from_pretrained(a.backbone, add_pooling_layer=False)
    except TypeError:
        backbone = AutoModel.from_pretrained(a.backbone)
    enc = SharedEncoder(backbone, n_trainable=a.n_trainable)
    if a.arch == "cross":
        if a.k == 0:
            raise ValueError("the cross-encoder needs supports (k > 0)")
        return CrossGrader(enc).to(device)
    return SupportGrader(enc, use_xattn=not a.no_xattn, grade_stats=a.grade_stats,
                         fuse_query=not a.no_fuse_query, use_prior=not a.no_prior).to(device)


def pairwise_loss(y_hat, y):
    """Within-question ranking loss (all queries of a batch belong to one question)."""
    dy = y.unsqueeze(0) - y.unsqueeze(1)
    dp = y_hat.unsqueeze(0) - y_hat.unsqueeze(1)
    m = dy != 0
    if not m.any():
        return y_hat.sum() * 0
    return F.softplus(-torch.sign(dy[m]) * dp[m]).mean()


# ----------------------------------------------------------------------------- core
def make_batches(rec, questions, bs, rng, max_per_q=0):
    """max_per_q > 0: use a fresh random subset of at most max_per_q training queries per
    question in every epoch (for datasets with ~300-600 answers per question)."""
    out = []
    for q in questions:
        if q not in rec:
            continue
        qs = list(rng.permutation(rec[q]["query"]))
        if max_per_q:
            qs = qs[:max_per_q]
        out += [(q, qs[i:i + bs]) for i in range(0, len(qs), bs)]
    rng.shuffle(out)
    return out


def step_forward(model, tok, rec, q, query_ids, yv, k, device, noref=False):
    """Returns (y_hat, extra); extra = per-pair votes for the cross-encoder, else attention."""
    sup = rec[q]["support"] if k > 0 else []
    if getattr(model, "arch", "bi") == "cross":
        ids, mask = tok.pairs(list(query_ids), list(sup), device)
        ys = torch.tensor([yv[r] for r in sup], device=device)
        y_hat, votes, _ = model(ids, mask, ys, len(query_ids))
        return y_hat, votes
    ids, mask = tok.batch(list(sup) + list(query_ids), device, noref=noref)
    raw = model.encode_raw(ids, mask)
    reps = model.answer_proj(raw)
    n = len(sup)
    ys = torch.tensor([yv[r] for r in sup], device=device) if sup else None
    y_hat, alpha = model.forward_from_reps(reps[n:], reps[:n] if sup else None, ys,
                                           rq=raw[n:], rs=raw[:n] if sup else None)
    return y_hat, alpha


@torch.no_grad()
def predict(model, tok, rec, questions, df_idx, k, device, amp, bs=64, which="query"):
    model.eval()
    if which == "support" and k != 0:
        raise ValueError("support answers can only be scored by a K=0 model (otherwise they see their own grade)")
    if getattr(model, "arch", "bi") == "cross":
        bs = 8
    yv = df_idx["y"]
    rows = []
    for q in questions:
        if q not in rec:
            continue
        qs = rec[q][which]
        for i in range(0, len(qs), bs):
            chunk = qs[i:i + bs]
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                y_hat, _ = step_forward(model, tok, rec, q, chunk, yv, k, device)
            for r, p in zip(chunk, y_hat.float().cpu().numpy()):
                rows.append({"question_id": q, "response_id": r, "y": float(yv[r]),
                             "y_hat": float(p), "max_grade": float(df_idx.loc[r, "max_grade"])})
    return pd.DataFrame(rows)


def train_fold(a, df_idx, tok, rec, split, device, seed, log_path):
    set_seed(seed)
    amp = device.type == "cuda" and not a.no_amp
    model = build_model(a, device)
    ema = None if a.no_ema else EMA(model)
    opt = torch.optim.AdamW(param_groups(model, a))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    rng = np.random.default_rng(seed)
    yv = df_idx["y"]
    step, plateau_factor, best, best_state, bad, plateau_bad = 0, 1.0, -1e9, None, 0, 0
    log = []
    n_batches = len(make_batches(rec, split["train"], a.batch_size, np.random.default_rng(0), a.max_train_per_q))
    updates_per_epoch = math.ceil(n_batches / a.accum)
    warmup = max(1, round(a.warmup_ratio * a.epochs * updates_per_epoch)) if a.warmup_ratio > 0 else a.warmup
    print(f"    {n_batches} batches/epoch, {updates_per_epoch} updates/epoch, warm-up {warmup} updates", flush=True)
    for epoch in range(1, a.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        batches = make_batches(rec, split["train"], a.batch_size, rng, a.max_train_per_q)
        if a.limit_batches:
            batches = batches[:a.limit_batches]
        opt.zero_grad(set_to_none=True)
        for i, (q, query_ids) in enumerate(batches):
            y = torch.tensor([yv[r] for r in query_ids], device=device, dtype=torch.float32)
            noref = a.ref_dropout > 0 and rng.random() < a.ref_dropout
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                y_hat, extra = step_forward(model, tok, rec, q, query_ids, yv, a.k, device, noref=noref)
            y_hat = y_hat.float()
            loss = F.smooth_l1_loss(y_hat, y)
            if a.arch == "cross" and a.aux_vote > 0:
                loss = loss + a.aux_vote * F.smooth_l1_loss(extra.float(), y.unsqueeze(1).expand_as(extra))
            if a.pairwise:
                loss = loss + a.lambda_pair * pairwise_loss(y_hat, y)
            scaler.scale(loss / a.accum).backward()
            losses.append(loss.item())
            if (i + 1) % a.accum == 0 or i + 1 == len(batches):
                step += 1
                warm = min(1.0, step / warmup)
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * warm * plateau_factor
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if ema:
                    ema.update(step)
        # ---- validation with EMA weights
        if ema:
            ema.apply()
        pv = predict(model, tok, rec, split["val"], df_idx, a.k, device, amp)
        val_qwk = M.qwk_normalized(pv.y, pv.y_hat)
        val_mae = float(np.mean(np.abs(pv.y - pv.y_hat)))
        in_warmup = step < warmup
        if val_qwk > best + 1e-4:
            best, bad, plateau_bad = val_qwk, 0, 0
            best_state = trainable_state(model)
        elif not in_warmup and epoch > a.min_epochs:
            # patience counters run only after warm-up: during warm-up validation QWK is
            # near 0 and noisy, and stopping there gives a collapsed model
            bad += 1
            plateau_bad += 1
        if ema:
            ema.restore()
        if plateau_bad >= a.lr_patience:
            plateau_factor *= 0.5
            plateau_bad = 0
        log.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_qwk": float(val_qwk),
                    "val_mae": val_mae, "lr_factor": plateau_factor, "sec": round(time.time() - t0, 1)})
        print(f"    epoch {epoch:2d} loss {np.mean(losses):.4f} val QWK {val_qwk:.4f} MAE {val_mae:.4f} "
              f"lr x{plateau_factor:g} ({time.time() - t0:.0f}s)", flush=True)
        if bad >= a.patience:
            break
    load_trainable_state(model, best_state)
    with open(log_path, "w") as f:
        json.dump({"best_val_qwk": best, "epochs": log}, f, indent=1)
    return model, amp


def run(a):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(a.backbone)
    prefix = "query: " if "e5" in a.backbone.lower() else ""
    out_dir = os.path.join(a.out, a.name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(vars(a), f, indent=1)

    K_FILE = a.k if a.k > 0 else 7       # K=0 uses the K=7 query sets, so test queries are identical
    df = filter_min_responses(load_dataset(a.data), K_FILE)
    # multi-source training: ALL questions of other datasets are added to the TRAINING set of
    # every fold (never to validation or test). Their question ids get a dataset prefix.
    extra = []
    for spec in a.extra_train or []:
        name, csv, res = spec.split(",")
        e = filter_min_responses(load_dataset(csv), K_FILE)
        e["question_id"] = name + "::" + e["question_id"]
        if set(e.response_id) & set(df.response_id):
            raise ValueError(f"response ids of {name} collide with the main dataset")
        extra.append((name, e, res))
        df = pd.concat([df, e], ignore_index=True)
    df_idx = df.set_index("response_id")
    TokC = (lambda tk, d, ml, px: PairTok(tk, d, prefix=px)) if a.arch == "cross" else Tok
    tok = TokC(tokenizer, df, a.max_length, prefix)
    if a.target_data:
        tdf = filter_min_responses(load_dataset(a.target_data), K_FILE)
        if set(tdf.response_id) & set(df.response_id):
            raise ValueError("source and target datasets share response ids")
        tdf_idx = tdf.set_index("response_id")
        ttok = TokC(tokenizer, tdf, a.max_length, prefix)

    for seed in a.seeds:
        rec = SS.load(os.path.join(a.results, "supports", f"{a.strategy}_k{K_FILE}_seed{seed}_draw{a.draw}.json"))
        assert rec["k"] == K_FILE
        rec_q = dict(rec["questions"])
        extra_q = []
        for name, e, res in extra:
            er = SS.load(os.path.join(res, "supports", f"{a.strategy}_k{K_FILE}_seed{seed}_draw{a.draw}.json"))
            for q, v in er["questions"].items():
                rec_q[name + "::" + q] = v
                extra_q.append(name + "::" + q)
        if a.target_data:
            qs = sorted(rec["questions"])   # validation from the main source; extra datasets train only
            r = np.random.default_rng(seed)
            perm = list(r.permutation(qs))
            n_val = max(1, int(round(0.15 * len(qs))))
            splits = [{"name": "all", "train": sorted(perm[n_val:]), "val": sorted(perm[:n_val]), "test": []}]
            trec = SS.load(os.path.join(a.target_results, "supports",
                                        f"{a.strategy}_k{K_FILE}_seed{seed}_draw{a.draw}.json"))["questions"]
        else:
            with open(os.path.join(a.results, f"splits_seed{seed}.json")) as f:
                splits = json.load(f)
        for fi, sp in enumerate(splits):
            if a.only_fold >= 0 and fi != a.only_fold:
                continue
            tag = f"{a.strategy}_seed{seed}_draw{a.draw}_{sp['name'].replace('=', '').replace('/', '_')}"
            pred_path = os.path.join(out_dir, f"{'valpred' if a.val_only else 'pred'}_{tag}.csv")
            if os.path.exists(pred_path):
                print(f"[skip] {pred_path} exists")
                continue
            check_split(sp, rec_q)
            print(f"== {a.name} | {a.strategy} | seed {seed} | {sp['name']} "
                  f"({len(sp['train'])}/{len(sp['val'])}/{len(sp['test'])} questions)", flush=True)
            if extra_q:
                sp = {**sp, "train": sorted(sp["train"]) + sorted(extra_q)}
                check_split(sp, rec_q)
            model, amp = train_fold(a, df_idx, tok, rec_q, sp, device, seed * 1000 + fi,
                                    os.path.join(out_dir, f"log_{tag}.json"))
            eval_q = sp["val"] if a.val_only else sp["test"]
            if a.score_supports and not a.target_data:
                ps = predict(model, tok, rec_q, eval_q, df_idx, a.k, device, amp, which="support")
                ps = ps.assign(config=a.name, strategy=a.strategy, seed=seed, draw=a.draw, fold=sp["name"])
                ps.to_csv(pred_path.replace("valpred_", "valsup_").replace("pred_", "sup_"), index=False)
            if a.val_only:   # model selection: validation questions only, test is never scored
                p = predict(model, tok, rec_q, sp["val"], df_idx, a.k, device, amp)
                p = p.assign(config=a.name, strategy=a.strategy, seed=seed, draw=a.draw, fold=sp["name"])
                p.to_csv(pred_path + ".tmp", index=False)
                os.replace(pred_path + ".tmp", pred_path)
                print(f"   VAL QWK (best checkpoint) {M.qwk_normalized(p.y, p.y_hat):.4f}", flush=True)
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                continue
            if a.target_data:
                p = predict(model, ttok, trec, sorted(trec), tdf_idx, a.k, device, amp)
            else:
                p = predict(model, tok, rec_q, sp["test"], df_idx, a.k, device, amp)
            p = p.assign(config=a.name, strategy=a.strategy, seed=seed, draw=a.draw, fold=sp["name"])
            p.to_csv(pred_path + ".tmp", index=False)
            os.replace(pred_path + ".tmp", pred_path)          # atomic: no half-written files
            print(f"   test QWK (this fold) {M.qwk_normalized(p.y, p.y_hat):.4f}", flush=True)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()


def summarize(folder, n_boot=2000):
    rows = []
    for cfg_dir in sorted(glob.glob(os.path.join(folder, "*"))):
        files = glob.glob(os.path.join(cfg_dir, "pred_*.csv"))
        if not files:
            continue
        p = pd.concat([pd.read_csv(f, dtype={"question_id": str, "response_id": str}) for f in files])
        for strat, g in p.groupby("strategy"):
            runs = [M.pooled_and_macro(r) for _, r in g.groupby(["seed", "draw"])]
            pooled = pd.DataFrame([r[0] for r in runs])
            macro = pd.DataFrame([r[1] for r in runs])
            pt, lo, hi = M.bootstrap_ci(g, "QWK", n_boot=n_boot)
            row = {"config": os.path.basename(cfg_dir), "strategy": strat, "n_runs": len(runs),
                   "n_queries_per_run": int(len(g) / len(runs))}
            for m in ["QWK", "QWK_orig", "Pearson", "MAE", "RMSE"]:
                row[f"{m}_mean"] = pooled[m].mean()
                row[f"{m}_std"] = pooled[m].std(ddof=1) if len(runs) > 1 else np.nan
            row.update({"QWK_ci_low": lo, "QWK_ci_high": hi, "QWK_macro_mean": macro["QWK"].mean()})
            rows.append(row)
    s = pd.DataFrame(rows)
    s.to_csv(os.path.join(folder, "summary_model.csv"), index=False)
    return s


def summarize_val(folder):
    """Model selection table: pooled validation QWK over all folds, per config."""
    rows = []
    for cfg_dir in sorted(glob.glob(os.path.join(folder, "*"))):
        files = sorted(glob.glob(os.path.join(cfg_dir, "valpred_*.csv")))
        if not files:
            continue
        p = pd.concat([pd.read_csv(f, dtype={"question_id": str, "response_id": str}) for f in files])
        per_fold = [M.qwk_normalized(g.y, g.y_hat) for _, g in p.groupby(["seed", "fold"])]
        rows.append({"config": os.path.basename(cfg_dir), "n_folds": len(per_fold),
                     "val_QWK_pooled": M.qwk_normalized(p.y, p.y_hat),
                     "val_QWK_mean_fold": float(np.mean(per_fold)), "val_MAE": float(np.mean(np.abs(p.y - p.y_hat)))})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarize")
    ap.add_argument("--summarize-val")
    ap.add_argument("--arch", choices=["bi", "cross"], default="bi")
    ap.add_argument("--aux-vote", type=float, default=0.5, help="cross only: weight of per-pair vote loss")
    ap.add_argument("--val-only", action="store_true", help="model selection: score validation questions only")
    ap.add_argument("--score-supports", action="store_true", help="K=0 only: also score the support answers (for calibration)")
    ap.add_argument("--ref-dropout", type=float, default=0.0, help="prob. of hiding the reference answer in a training batch")
    ap.add_argument("--data")
    ap.add_argument("--results", help="run_experiments output folder (splits + supports)")
    ap.add_argument("--strategy", default="diversity")
    ap.add_argument("--draw", type=int, default=0)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--k", type=int, default=7)
    ap.add_argument("--backbone", default="intfloat/multilingual-e5-large")
    ap.add_argument("--n-trainable", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--no-xattn", action="store_true")
    ap.add_argument("--no-ema", action="store_true")
    ap.add_argument("--grade-stats", action="store_true")
    ap.add_argument("--pairwise", action="store_true")
    ap.add_argument("--lambda-pair", type=float, default=0.15)
    ap.add_argument("--no-fuse-query", action="store_true", help="old Eq. (10): fuse only [c_q; c_s]")
    ap.add_argument("--no-prior", action="store_true", help="no support-grade prior (paper's output layer)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--min-epochs", type=int, default=5, help="no early stop / LR cut before this epoch")
    ap.add_argument("--lr-patience", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=200, help="used only with --warmup-ratio 0")
    ap.add_argument("--warmup-ratio", type=float, default=0.06, help="warm-up = this fraction of all planned updates")
    ap.add_argument("--max-train-per-q", type=int, default=0, help="cap training queries per question per epoch (0 = all)")
    ap.add_argument("--lr-encoder", type=float, default=1e-5)
    ap.add_argument("--lr-decay", type=float, default=0.90)
    ap.add_argument("--lr-head", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--limit-batches", type=int, default=0, help="debug only")
    ap.add_argument("--only-fold", type=int, default=-1, help="run just this fold index (sanity run)")
    ap.add_argument("--extra-train", nargs="*", help="name,csv,results_dir of datasets added to training only")
    ap.add_argument("--target-data")
    ap.add_argument("--target-results")
    ap.add_argument("--name", default="main")
    ap.add_argument("--out", default="model_runs")
    a = ap.parse_args(argv)
    if a.summarize_val:
        with pd.option_context("display.width", 200, "display.precision", 4):
            print(summarize_val(a.summarize_val))
        return
    if a.summarize:
        with pd.option_context("display.width", 220, "display.max_columns", 30, "display.precision", 4):
            print(summarize(a.summarize))
        return
    run(a)


if __name__ == "__main__":
    main()
