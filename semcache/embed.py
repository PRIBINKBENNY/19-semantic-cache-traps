"""Embedding back-ends: two real sentence-embedding models plus a TF-IDF baseline."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

MODELS = {
    "MiniLM-L6": "sentence-transformers/all-MiniLM-L6-v2",
    "bge-small": "BAAI/bge-small-en-v1.5",
}


@lru_cache(maxsize=4)
def _load(name: str):
    from transformers import AutoModel, AutoTokenizer

    return AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).eval()


@torch.inference_mode()
def embed(texts: list[str], model: str = "MiniLM-L6") -> np.ndarray:
    if model == "tfidf":
        raise ValueError("use TfidfEmbedder for the TF-IDF baseline")
    tok, m = _load(MODELS[model])
    out = []
    for i in range(0, len(texts), 64):
        batch = tok(texts[i:i + 64], padding=True, truncation=True, return_tensors="pt")
        h = m(**batch).last_hidden_state
        if model.startswith("bge"):
            v = h[:, 0]  # CLS pooling, as the model card recommends
        else:
            mask = batch["attention_mask"].unsqueeze(-1).float()
            v = (h * mask).sum(1) / mask.sum(1)  # mean pooling
        out.append(torch.nn.functional.normalize(v, dim=-1).numpy())
    return np.vstack(out)


class TfidfEmbedder:
    def __init__(self, corpus: list[str]):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit(corpus)

    def __call__(self, texts: list[str]) -> np.ndarray:
        X = self.vec.transform(texts).toarray()
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
