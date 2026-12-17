"""CPU tests of model.py / train_model.py with a tiny random XLM-R (no download).

  * frozen layers really get no gradient, the last n layers do;
  * every trainable parameter is in the optimizer with the intended learning rate;
  * attention weights sum to 1 and c_s = alpha @ s;
  * a batch of queries scored together == scored one by one (no cross-query leakage);
  * changing a support GRADE changes the prediction (the model uses the grades);
  * K=0 ignores the supports;
  * end-to-end: training lowers the loss, beats the support mean on synthetic data,
    writes predictions only for test queries, resume skips finished folds.
"""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from model import SharedEncoder, SupportGrader  # noqa: E402

TINY = "/tmp/tiny_xlmr"


def make_tiny():
    if os.path.exists(TINY):
        return
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, XLMRobertaConfig, XLMRobertaModel
    chars = sorted(set("ابتثجحخدذرزسشصضطظعغفقكلمنهويةىءآأإؤئ0123456789 :.,؟?abcdefghijklmnopqrstuvwxyzQRSA"))
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
    for c in chars:
        vocab.setdefault(c, len(vocab))
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    fast = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", unk_token="<unk>",
                                   bos_token="<s>", eos_token="</s>")
    cfg = XLMRobertaConfig(vocab_size=len(vocab) + 2, hidden_size=32, num_hidden_layers=10,
                           num_attention_heads=4, intermediate_size=64, max_position_embeddings=300,
                           pad_token_id=0)
    torch.manual_seed(0)
    XLMRobertaModel(cfg, add_pooling_layer=False).save_pretrained(TINY)
    fast.save_pretrained(TINY)


def tiny_grader(**kw):
    from transformers import AutoModel
    torch.manual_seed(0)
    return SupportGrader(SharedEncoder(AutoModel.from_pretrained(TINY), n_trainable=8), **kw)


def test_freezing_and_optimizer():
    import train_model as T
    m = tiny_grader()
    layers = m.encoder.backbone.encoder.layer
    assert all(not p.requires_grad for l in layers[:2] for p in l.parameters())
    assert all(p.requires_grad for l in layers[2:] for p in l.parameters())
    assert all(not p.requires_grad for p in m.encoder.backbone.embeddings.parameters())
    ids = torch.randint(4, 40, (5, 12))
    mask = torch.ones_like(ids)
    raw = m.encode_raw(ids, mask)
    rep = m.answer_proj(raw)
    y, _ = m.forward_from_reps(rep[2:], rep[:2], torch.tensor([0.2, 0.9]), rq=raw[2:], rs=raw[:2])
    y.sum().backward()
    assert all(p.grad is None for l in layers[:2] for p in l.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in layers[-1].parameters())

    class A:
        lr_encoder, lr_decay, lr_head, weight_decay = 1e-5, 0.9, 2e-4, 0.01
    groups = T.param_groups(m, A)
    top = [g for g in groups if any(p is q for p in g["params"] for q in layers[-1].parameters())]
    bottom = [g for g in groups if any(p is q for p in g["params"] for q in layers[2].parameters())]
    assert np.isclose(top[0]["lr"], 1e-5) and np.isclose(bottom[0]["lr"], 1e-5 * 0.9 ** 7)
    head = [g for g in groups if any(p is q for p in g["params"] for q in m.head.parameters())]
    assert np.isclose(head[0]["lr"], 2e-4)
    assert all(g["weight_decay"] == 0 for g in groups if all(p.ndim == 1 for p in g["params"]))


def test_attention_and_independence():
    m = tiny_grader().eval()
    torch.manual_seed(1)
    hq, hs = torch.randn(6, 32), torch.randn(7, 32)
    rq, rs = torch.randn(6, 32), torch.randn(7, 32)
    ys = torch.rand(7)
    with torch.no_grad():
        y_all, alpha = m.forward_from_reps(hq, hs, ys, rq, rs)
        assert torch.allclose(alpha.sum(-1), torch.ones(6), atol=1e-5)
        y_one = torch.cat([m.forward_from_reps(hq[i:i + 1], hs, ys, rq[i:i + 1], rs)[0] for i in range(6)])
        assert torch.allclose(y_all, y_one, atol=1e-5), "queries in one batch influence each other"
        ys2 = ys.clone()
        ys2[0] = 1 - ys2[0]
        assert not torch.allclose(m.forward_from_reps(hq, hs, ys2, rq, rs)[0], y_all), "support grades ignored"
        # at initialization the prior model equals the similarity-weighted support grade
        y0 = m.prior(rq, rs, ys).clamp(0.02, 0.98)
        assert torch.allclose(y_all, y0, atol=1e-5), "zero-initialized correction is not zero"
        yk0, _ = m.forward_from_reps(hq, None, None)
        assert yk0.shape == (6,)
        m2 = tiny_grader(use_prior=False).eval()
        assert m2.forward_from_reps(hq, hs, ys)[0].shape == (6,)


def test_old_eq10_cannot_fit():
    """Documents why h_q is fused by default: with only [c_q; c_s] the model cannot fit
    even its training data from the tiny encoder; with h_q it can."""
    import torch.nn.functional as F
    torch.manual_seed(0)
    ids = torch.randint(4, 40, (40, 20))
    mask = torch.ones_like(ids)
    y = torch.rand(32)
    res = {}
    for fq in (False, True):
        m = tiny_grader(fuse_query=fq, use_prior=False)
        opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=1e-3)
        for _ in range(300):
            reps = m.encode(ids, mask)
            yh, _ = m.forward_from_reps(reps[8:], reps[:8], torch.rand(8).round())
            loss = F.mse_loss(yh, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        res[fq] = loss.item()
    print("train MSE after 300 steps: old Eq.10 %.4f | with h_q %.4f" % (res[False], res[True]))
    assert res[True] < 0.5 * res[False]


def test_cross_encoder():
    from transformers import AutoModel
    from model import CrossGrader
    torch.manual_seed(0)
    m = CrossGrader(SharedEncoder(AutoModel.from_pretrained(TINY), n_trainable=8)).eval()
    B, K = 3, 4
    ids = torch.randint(4, 40, (B * K, 15))
    mask = torch.ones_like(ids)
    ys = torch.tensor([0.0, 0.5, 0.75, 1.0])
    with torch.no_grad():
        y, votes, pi = m(ids, mask, ys, B)
        assert torch.allclose(y, ys.clamp(0.02, 0.98).mean().expand(B), atol=1e-5), "init is not the support mean"
        y1 = torch.cat([m(ids[i * K:(i + 1) * K], mask[i * K:(i + 1) * K], ys, 1)[0] for i in range(B)])
        assert torch.allclose(y, y1, atol=1e-5), "queries influence each other"
        assert torch.allclose(pi.sum(-1), torch.ones(B))
    m.train()
    y, votes, _ = m(ids, mask, ys, B)
    (y.sum() + votes.sum()).backward()
    assert m.delta[-1].weight.grad.abs().sum() > 0


def test_calibration():
    import calibrate as C
    # model is 0.2 too lenient on every answer of q1: shift calibration must remove it exactly
    sup = pd.DataFrame({"question_id": ["q1"] * 7, "y": np.linspace(0, 0.6, 7)})
    sup["y_hat"] = sup.y + 0.2
    pred = pd.DataFrame({"question_id": ["q1"] * 5, "y": np.linspace(0.1, 0.5, 5)})
    pred["y_hat"] = pred.y + 0.2
    assert np.allclose(C.calibrate(pred, sup, "shift").y_hat, pred.y)
    lin = C.calibrate(pred, sup, "linear")
    assert np.abs(lin.y_hat - pred.y).mean() < np.abs(pred.y_hat - pred.y).mean()
    # identity when the model already agrees with the teacher
    sup2 = sup.assign(y_hat=sup.y)
    assert np.allclose(C.calibrate(pred.assign(y_hat=pred.y), sup2, "shift").y_hat, pred.y)


def test_end_to_end(tmp="/tmp/tm_test"):
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    sys.path.insert(0, HERE)
    from make_synthetic import make
    make(f"{tmp}/syn.csv", n_exams=2, q_per_exam=6)
    py = sys.executable
    subprocess.run([py, "-W", "ignore", f"{ROOT}/run_experiments.py", "--data", f"{tmp}/syn.csv", "--scheme", "kfold",
                    "--n-folds", "3", "--seeds", "0", "--draws", "1", "--strategies", "random", "diversity",
                    "--baselines", "support_mean", "--n-boot", "50", "--out", f"{tmp}/res"],
                   check=True, capture_output=True)
    cmd = [py, "-W", "ignore", f"{ROOT}/train_model.py", "--data", f"{tmp}/syn.csv", "--results", f"{tmp}/res",
           "--strategy", "diversity", "--seeds", "0", "--backbone", TINY, "--epochs", "20", "--warmup-ratio", "0.05",
           "--patience", "20", "--lr-patience", "20", "--accum", "1",
           "--lr-encoder", "1e-3", "--lr-head", "3e-3", "--name", "t", "--out", f"{tmp}/runs"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    print(r.stdout[-1500:])
    splits = json.load(open(f"{tmp}/res/splits_seed0.json"))
    sup = json.load(open(f"{tmp}/res/supports/diversity_k7_seed0_draw0.json"))["questions"]
    preds = pd.concat([pd.read_csv(f"{tmp}/runs/t/pred_diversity_seed0_draw0_fold{i}.csv",
                                   dtype={"question_id": str, "response_id": str}) for i in range(3)])
    test_q = {q for s in splits for q in s["test"]}
    assert set(preds.question_id) == test_q
    all_sup = {r for v in sup.values() for r in v["support"]}
    assert not (set(preds.response_id) & all_sup), "a support response was scored as a query"
    assert preds.response_id.is_unique
    logs = json.load(open(f"{tmp}/runs/t/log_diversity_seed0_draw0_fold0.json"))["epochs"]
    assert logs[-1]["train_loss"] < logs[0]["train_loss"], "training loss did not go down"
    import metrics as M
    base = pd.read_csv(f"{tmp}/res/predictions.csv", dtype={"question_id": str, "response_id": str})
    base = base[(base.baseline == "support_mean") & (base.strategy == "diversity")]
    q_model, q_base = M.qwk_normalized(preds.y, preds.y_hat), M.qwk_normalized(base.y, base.y_hat)
    print(f"model QWK {q_model:.3f} vs support-mean {q_base:.3f}")
    assert q_model > q_base, "model is not better than the support mean on easy synthetic data"
    r2 = subprocess.run(cmd, capture_output=True, text=True)
    assert r2.stdout.count("[skip]") == 3, "resume did not skip finished folds"
    s = subprocess.run([py, "-W", "ignore", f"{ROOT}/train_model.py", "--summarize", f"{tmp}/runs"],
                       capture_output=True, text=True, check=True)
    print(s.stdout)
    # validation-only model selection with the cross-encoder: no test file may be written
    cmd_x = [py, "-W", "ignore", f"{ROOT}/train_model.py", "--data", f"{tmp}/syn.csv", "--results", f"{tmp}/res",
             "--strategy", "diversity", "--seeds", "0", "--backbone", TINY, "--epochs", "3", "--arch", "cross",
             "--batch-size", "4", "--accum", "2", "--val-only", "--name", "x", "--out", f"{tmp}/sel"]
    r = subprocess.run(cmd_x, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    files = os.listdir(f"{tmp}/sel/x")
    assert not any(f.startswith("pred_") for f in files), "val-only run wrote test predictions"
    vp = pd.concat([pd.read_csv(f"{tmp}/sel/x/{f}", dtype={"question_id": str}) for f in files if f.startswith("valpred_")])
    val_q = {q for sp in splits for q in sp["val"]}
    assert set(vp.question_id) <= val_q and not (set(vp.question_id) - val_q)
    # multi-source training: extra dataset joins TRAINING only; outputs only main-dataset questions
    import pandas as _pd
    t_ = _pd.read_csv(f"{tmp}/syn.csv"); t_["response_id"] = "X" + t_.response_id.astype(str); t_.to_csv(f"{tmp}/syn_x.csv", index=False)
    subprocess.run([py, "-W", "ignore", f"{ROOT}/run_experiments.py", "--data", f"{tmp}/syn_x.csv", "--scheme", "kfold",
                    "--n-folds", "3", "--seeds", "0", "--draws", "1", "--strategies", "diversity",
                    "--baselines", "support_mean", "--n-boot", "20", "--out", f"{tmp}/res_x"], check=True, capture_output=True)
    r = subprocess.run([py, "-W", "ignore", f"{ROOT}/train_model.py", "--data", f"{tmp}/syn.csv", "--results", f"{tmp}/res",
                        "--strategy", "diversity", "--seeds", "0", "--backbone", TINY, "--epochs", "1", "--val-only",
                        "--extra-train", f"x,{tmp}/syn_x.csv,{tmp}/res_x", "--name", "ms", "--out", f"{tmp}/sel"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "(" in r.stdout and "/" in r.stdout
    vm = _pd.concat([_pd.read_csv(f"{tmp}/sel/ms/{f}", dtype={"question_id": str}) for f in os.listdir(f"{tmp}/sel/ms") if f.startswith("valpred_")])
    assert not vm.question_id.str.contains("::").any(), "extra-dataset questions leaked into validation"
    # K=0 with support scoring (val-only) and reference dropout run end to end
    r = subprocess.run([py, "-W", "ignore", f"{ROOT}/train_model.py", "--data", f"{tmp}/syn.csv", "--results", f"{tmp}/res",
                        "--strategy", "diversity", "--seeds", "0", "--backbone", TINY, "--epochs", "1", "--val-only",
                        "--k", "0", "--score-supports", "--name", "k0s", "--out", f"{tmp}/sel"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    fs = os.listdir(f"{tmp}/sel/k0s")
    assert sum(f.startswith("valsup_") for f in fs) == 3 and sum(f.startswith("valpred_") for f in fs) == 3
    vs = _pd.concat([_pd.read_csv(f"{tmp}/sel/k0s/{f}", dtype={"response_id": str}) for f in fs if f.startswith("valsup_")])
    all_sup = {r_ for v in sup.values() for r_ in v["support"]}
    assert set(vs.response_id) <= all_sup, "support file contains non-support answers"
    r = subprocess.run([py, "-W", "ignore", f"{ROOT}/train_model.py", "--data", f"{tmp}/syn.csv", "--results", f"{tmp}/res",
                        "--strategy", "diversity", "--seeds", "0", "--backbone", TINY, "--epochs", "1", "--val-only",
                        "--ref-dropout", "0.5", "--name", "rd", "--out", f"{tmp}/sel"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    r = subprocess.run([py, "-W", "ignore", f"{ROOT}/train_model.py", "--data", f"{tmp}/syn.csv", "--results", f"{tmp}/res",
                        "--strategy", "diversity", "--seeds", "0", "--backbone", TINY, "--epochs", "1", "--val-only",
                        "--score-supports", "--name", "bad", "--out", f"{tmp}/sel"], capture_output=True, text=True)
    assert r.returncode != 0 and "K=0" in r.stderr, "scoring supports with K=7 must be refused"
    import shutil as _sh
    _sh.rmtree(f"{tmp}/sel/bad", ignore_errors=True)
    sv = subprocess.run([py, "-W", "ignore", f"{ROOT}/train_model.py", "--summarize-val", f"{tmp}/sel"],
                        capture_output=True, text=True, check=True)
    print(sv.stdout)


if __name__ == "__main__":
    make_tiny()
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name, flush=True)
