"""Duplicate-question judge: a cross-encoder trained on Quora question pairs reads both questions together
and returns P(same question). Much slower than a dot product, so it only runs on cache candidates."""
from __future__ import annotations

from functools import lru_cache

import torch

MODEL = "cross-encoder/quora-distilroberta-base"


@lru_cache(maxsize=1)
def _load():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL), AutoModelForSequenceClassification.from_pretrained(MODEL).eval()


@torch.inference_mode()
def same_question(pairs: list[tuple[str, str]]) -> list[float]:
    tok, m = _load()
    out = []
    for i in range(0, len(pairs), 32):
        a, b = zip(*pairs[i:i + 32])
        x = tok(list(a), list(b), padding=True, truncation=True, return_tensors="pt")
        out += torch.sigmoid(m(**x).logits[:, 0]).tolist()
    return out
