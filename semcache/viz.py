"""Figures:  python -m semcache.viz  (after evaluate + policies)"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GOOD, BAD, INK = "#2a9d8f", "#e63946", "#1d3557"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})


def overlap():
    res = json.loads((ROOT / "docs" / "results.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, (name, label) in zip(axes, [("tfidf", "TF-IDF char n-grams"), ("MiniLM-L6", "all-MiniLM-L6-v2"),
                                        ("bge-small", "bge-small-en-v1.5")]):
        bins = np.linspace(0.2, 1.0, 33)
        ax.hist(res[name]["para_sims"], bins, alpha=0.75, color=GOOD, label="paraphrase (should hit)")
        ax.hist(res[name]["miss_sims"], bins, alpha=0.75, color=BAD, label="near-miss (must not hit)")
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("cosine similarity to the cached question")
    axes[0].set_ylabel("queries")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("Near-misses are as similar as paraphrases: no threshold separates them", weight="bold", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "overlap.png", dpi=110, facecolor="white")
    plt.close(fig)


def frontier():
    pol = json.loads((ROOT / "docs" / "policies.json").read_text())["policies"]
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    styles = {"cosine": ("#adb5bd", "o"), "+ slots": ("#f4a261", "s"), "+ judge": ("#8ecae6", "D"), "+ slots + judge": (INK, "*")}
    for name, d in pol.items():
        col, mk = styles[name]
        pts = sorted({(f["wrong_answer_rate"], f["hit_rate"]) for f in d["frontier"]})
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], color=col, marker=mk, s=40 if mk != "*" else 120, alpha=0.6, label=name)
        ch = d["test"]
        ax.scatter([ch["wrong_answer_rate"]], [ch["hit_rate"]], color=col, marker=mk, s=220 if mk == "*" else 110,
                   edgecolor="black", linewidth=1.4, zorder=5)
    ax.axvspan(0, 0.07, color=GOOD, alpha=0.07)
    ax.text(0.005, 0.02, "acceptable harm", color=GOOD, fontsize=9)
    ax.set(xlabel="near-misses answered with the WRONG cached answer (test half)", ylabel="paraphrases answered from cache",
           xlim=(-0.02, 1.0), ylim=(0, 1.02))
    ax.set_title("Every threshold setting on held-out questions (outlined = chosen on dev)", loc="left", fontsize=11, weight="bold")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "frontier.png", dpi=110, facecolor="white")
    plt.close(fig)


def traps():
    from .evaluate import embed

    pairs = [("Convert 100 USD to EUR", "Convert 100 EUR to USD"), ("What is 15% of 80?", "What is 80% of 15?"),
             ("Max daily paracetamol dose for adults", "Max daily ibuprofen dose for adults"),
             ("How do I install numpy with pip?", "How do I uninstall numpy with pip?"),
             ("Is my flight BA142 delayed?", "Is my flight BA142 cancelled?")]
    a = embed([p[0] for p in pairs], "bge-small")
    b = embed([p[1] for p in pairs], "bge-small")
    sims = (a * b).sum(1)
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.axis("off")
    ax.text(0, 1.0, "bge-small similarity of questions that need DIFFERENT answers", weight="bold", fontsize=11.5, va="top")
    for i, ((x, y), s) in enumerate(zip(pairs, sims)):
        yy = 0.8 - i * 0.17
        ax.text(0.0, yy, x, fontsize=10, va="center", family="DejaVu Sans Mono")
        ax.text(0.43, yy, "vs", fontsize=9, va="center", color="#777")
        ax.text(0.47, yy, y, fontsize=10, va="center", family="DejaVu Sans Mono")
        ax.text(0.97, yy, f"{s:.2f}", fontsize=12, va="center", ha="right", weight="bold", color=BAD)
    fig.savefig(ROOT / "docs" / "traps.png", dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    overlap()
    frontier()
    traps()
