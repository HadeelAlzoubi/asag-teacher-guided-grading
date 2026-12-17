"""Answer embeddings used for diversity-based support selection and the kNN baselines.

Only the answer TEXT is embedded; no grade is ever read here, so anything built on
these embeddings is label-blind.

Two embedders:
  * HFEmbedder  - mean-pooled hidden states of a pretrained encoder (default
                  xlm-roberta-large, the paper's backbone, used FROZEN so the selection
                  does not depend on any fine-tuning). Needs torch + transformers.
  * TfidfEmbedder - character n-gram TF-IDF; no GPU, useful for quick checks and as
                  a lexical kNN baseline.
"""
from __future__ import annotations

import os

import numpy as np


def l2norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-12)


class TfidfEmbedder:
    def __init__(self, ngram_range=(2, 5)):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram_range, sublinear_tf=True)
        self.fitted = False

    def fit(self, texts):
        self.vec.fit(list(texts))
        self.fitted = True
        return self

    def encode(self, texts) -> np.ndarray:
        texts = list(texts)
        if not self.fitted:
            self.fit(texts)
        return l2norm(self.vec.transform(texts).toarray().astype(np.float32))


class HFEmbedder:
    def __init__(self, model_name="xlm-roberta-large", max_length=256, batch_size=32, device=None,
                 cache_dir="emb_cache", prefix=None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).eval()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.max_length, self.batch_size = max_length, batch_size
        self.cache_dir = cache_dir
        self.model_name = model_name.replace("/", "_")
        # E5 models expect a "query: " prefix; other encoders get none
        self.prefix = prefix if prefix is not None else ("query: " if "e5" in model_name.lower() else "")

    def encode(self, texts, cache_key: str | None = None) -> np.ndarray:
        if cache_key:
            path = os.path.join(self.cache_dir, f"{self.model_name}_{cache_key}.npy")
            if os.path.exists(path):
                return np.load(path)
        texts, out = [self.prefix + t for t in texts], []
        with self.torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                b = self.tok(texts[i:i + self.batch_size], padding=True, truncation=True,
                             max_length=self.max_length, return_tensors="pt").to(self.device)
                h = self.model(**b).last_hidden_state
                m = b["attention_mask"].unsqueeze(-1).float()
                out.append(((h * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy())
        emb = l2norm(np.concatenate(out).astype(np.float32))
        if cache_key:
            os.makedirs(self.cache_dir, exist_ok=True)
            np.save(path, emb)
        return emb


def make_embedder(spec: str):
    """'tfidf' or 'hf:<model name>'. hf:xlm-roberta-large is the paper's backbone (frozen);
    hf:intfloat/multilingual-e5-large is a sentence-embedding model trained for similarity,
    usually much better for kNN and clustering."""
    if spec == "tfidf":
        return TfidfEmbedder()
    if spec.startswith("hf:"):
        return HFEmbedder(spec[3:])
    raise ValueError(spec)
