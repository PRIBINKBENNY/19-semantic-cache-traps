"""How safe is a semantic cache?  python -m semcache.evaluate  ->  docs/results.json

The cache holds 50 questions with answers. Each test query is either a paraphrase (serving the cached
answer is right) or a near-miss (one changed detail: number, direction, entity, negation... serving the
cached answer is WRONG). A cache serves the nearest entry when similarity >= threshold.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .embed import TfidfEmbedder, embed

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Query:
    text: str
    seed: int
    kind: str  # "para" | "miss"
    split: str  # "dev" | "test"


def load():
    cases = json.loads((ROOT / "data" / "cases.json").read_text())
    seeds = [c["q"] for c in cases]
    qs = []
    for i, c in enumerate(cases):
        split = "dev" if i < len(cases) // 2 else "test"
        qs += [Query(t, i, "para", split) for t in c["para"]] + [Query(t, i, "miss", split) for t in c["miss"]]
    return seeds, qs


def similarities(model: str, seeds: list[str], qs: list[Query]):
    if model == "tfidf":
        e = TfidfEmbedder(seeds + [q.text for q in qs])
        S, Q = e(seeds), e([q.text for q in qs])
    else:
        S, Q = embed(seeds, model), embed([q.text for q in qs], model)
    sims = Q @ S.T
    return sims.argmax(1), sims.max(1), sims


def outcome(qs, nearest, best, thr, accept=None):
    """Per query: served (bool) and whether serving/not serving was correct."""
    rows = []
    for k, q in enumerate(qs):
        served = best[k] >= thr and (accept is None or accept(q, int(nearest[k])))
        right_entry = int(nearest[k]) == q.seed
        if q.kind == "para":
            rows.append({"served": served, "good_hit": served and right_entry, "harm": served and not right_entry})
        else:
            rows.append({"served": served, "good_hit": False, "harm": served})
    return rows


def rates(qs, rows, split=None):
    idx = [k for k, q in enumerate(qs) if split is None or q.split == split]
    para = [k for k in idx if qs[k].kind == "para"]
    miss = [k for k in idx if qs[k].kind == "miss"]
    return {"hit_rate": float(np.mean([rows[k]["good_hit"] for k in para])),
            "wrong_answer_rate": float(np.mean([rows[k]["harm"] for k in miss])),
            "wrong_served_share": float(sum(rows[k]["harm"] for k in idx) / max(1, sum(rows[k]["served"] for k in idx)))}


def sweep(qs, nearest, best, accept=None, split=None):
    out = []
    for thr in np.round(np.arange(0.50, 1.0001, 0.01), 2):
        out.append({"threshold": float(thr), **rates(qs, outcome(qs, nearest, best, thr, accept), split)})
    return out


def best_operating_point(curve, max_wrong=0.01):
    ok = [c for c in curve if c["wrong_answer_rate"] <= max_wrong]
    return max(ok, key=lambda c: c["hit_rate"]) if ok else None


def main():
    seeds, qs = load()
    res = {}
    for model in ("tfidf", "MiniLM-L6", "bge-small"):
        nearest, best, sims = similarities(model, seeds, qs)
        curve = sweep(qs, nearest, best)
        miss_sims = [float(best[k]) for k, q in enumerate(qs) if q.kind == "miss"]
        para_sims = [float(best[k]) for k, q in enumerate(qs) if q.kind == "para"]
        res[model] = {"curve": curve, "miss_sims": miss_sims, "para_sims": para_sims,
                      "nearest_is_own_seed": float(np.mean([int(nearest[k]) == q.seed for k, q in enumerate(qs)]))}
        op = best_operating_point(curve)
        print(f"{model:10s} median sim  paraphrase {np.median(para_sims):.3f}  near-miss {np.median(miss_sims):.3f}  | "
              f"best threshold with <=1% wrong answers: " + (f"{op['threshold']:.2f} -> hit rate {op['hit_rate']:.0%}" if op else "none"))
        for thr in (0.80, 0.85, 0.90, 0.95):
            c = next(x for x in curve if abs(x["threshold"] - thr) < 1e-9)
            print(f"    threshold {thr:.2f}: hit rate {c['hit_rate']:.0%}, near-misses answered wrongly {c['wrong_answer_rate']:.0%}")
    (ROOT / "docs" / "results.json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
