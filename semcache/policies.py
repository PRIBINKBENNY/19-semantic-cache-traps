"""Compare serving policies:  python -m semcache.policies  ->  docs/policies.json

  cosine          serve if similarity >= t
  + slots         ... and the slot verifier agrees
  + judge         ... and the duplicate-question cross-encoder says P(same) >= p
  + slots + judge both checks

Thresholds t and p are chosen on the DEV half; numbers reported on the TEST half.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .evaluate import load, outcome, rates, similarities
from .judge import same_question
from .slots import verify

ROOT = Path(__file__).resolve().parent.parent
T_GRID = [0.75, 0.80, 0.85, 0.90, 0.95]
P_GRID = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7]


def objective(r, harm_weight=5.0):
    """Cost-aware score: a wrong answer is 5x worse than a missed cache hit is good."""
    return r["hit_rate"] - harm_weight * r["wrong_answer_rate"]


def main(embedder="bge-small"):
    seeds, qs = load()
    nearest, best, _ = similarities(embedder, seeds, qs)
    t0 = time.perf_counter()
    judge = np.array(same_question([(q.text, seeds[int(nearest[k])]) for k, q in enumerate(qs)]))
    judge_ms = 1000 * (time.perf_counter() - t0) / len(qs)
    slot_ok = np.array([verify(q.text, seeds[int(nearest[k])])[0] for k, q in enumerate(qs)])
    idx = {id(q): k for k, q in enumerate(qs)}

    def policy(name, p):
        if name == "cosine":
            return None
        if name == "+ slots":
            return lambda q, i: slot_ok[idx[id(q)]]
        if name == "+ judge":
            return lambda q, i: judge[idx[id(q)]] >= p
        return lambda q, i: slot_ok[idx[id(q)]] and judge[idx[id(q)]] >= p

    out = {"embedder": embedder, "judge_ms_per_pair": judge_ms, "policies": {}}
    for name in ("cosine", "+ slots", "+ judge", "+ slots + judge"):
        grid = [(t, p) for t in T_GRID for p in (P_GRID if "judge" in name else [None])]
        dev = {(t, p): rates(qs, outcome(qs, nearest, best, t, policy(name, p)), "dev") for t, p in grid}
        t, p = max(grid, key=lambda g: objective(dev[g]))
        test = rates(qs, outcome(qs, nearest, best, t, policy(name, p)), "test")
        out["policies"][name] = {"threshold": t, "judge_p": p, "dev": dev[(t, p)], "test": test,
                                 "frontier": [{"t": g[0], "p": g[1], **rates(qs, outcome(qs, nearest, best, g[0], policy(name, g[1])), "test")} for g in grid]}
        print(f"{name:16s} chosen on dev: t={t} p={p} | dev hits {dev[(t, p)]['hit_rate']:.0%} wrong {dev[(t, p)]['wrong_answer_rate']:.0%} "
              f"| TEST hits {test['hit_rate']:.0%} wrong {test['wrong_answer_rate']:.0%}")
    # what still gets through on test with the best policy
    pol = out["policies"]["+ slots + judge"]
    rows = outcome(qs, nearest, best, pol["threshold"], policy("+ slots + judge", pol["judge_p"]))
    out["test_leaks"] = [{"query": q.text, "served": seeds[int(nearest[k])]} for k, q in enumerate(qs)
                         if q.split == "test" and q.kind == "miss" and rows[k]["harm"]]
    print("still wrong on test:", out["test_leaks"])
    print(f"judge latency: {judge_ms:.1f} ms per pair on CPU")
    (ROOT / "docs" / "policies.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
