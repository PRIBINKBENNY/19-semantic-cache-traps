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


def test_slot_verifier_examples():
    from semcache.slots import verify

    assert not verify("Convert 5 miles to kilometres", "Convert 5 kilometres to miles")[0]
    assert verify("How many miles is 5 km?", "Convert 5 kilometres to miles")[0]
    assert not verify("What is 80% of 15?", "What is 15% of 80?")[0]
    assert not verify("How do I uninstall numpy with pip?", "How do I install numpy with pip?")[0]
    assert verify("Newest Python release?", "What is the latest version of Python?")[0]
    assert not verify("What is the capital of Austria?", "What is the capital of Australia?")[0]
