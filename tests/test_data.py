import json
from pathlib import Path

from semcache.evaluate import load, rates, outcome

ROOT = Path(__file__).resolve().parents[1]


def test_dataset_shape():
    cases = json.loads((ROOT / "data" / "cases.json").read_text())
    assert len(cases) == 50
    assert all(len(c["para"]) == 2 and len(c["miss"]) == 2 for c in cases)
    texts = [c["q"] for c in cases] + [t for c in cases for t in c["para"] + c["miss"]]
    assert len(set(texts)) == len(texts)  # no duplicates


def test_scoring_logic():
    seeds, qs = load()
    import numpy as np

    nearest = np.array([q.seed for q in qs])  # a perfect nearest-neighbour...
    best = np.ones(len(qs))                   # ...that always serves
    r = rates(qs, outcome(qs, nearest, best, 0.9))
    assert r["hit_rate"] == 1.0 and r["wrong_answer_rate"] == 1.0  # serving every near-miss is all harm
    r = rates(qs, outcome(qs, nearest, best, 0.9, accept=lambda q, i: q.kind == "para"))
    assert r["wrong_answer_rate"] == 0.0
