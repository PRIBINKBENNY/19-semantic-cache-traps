# 19 · semantic-cache-traps

**Semantic caches make LLM apps cheaper by reusing answers to "similar" questions. This repo measures how often they serve the
wrong answer, and how to stop it.**

"Convert 5 km to miles" and "Convert 5 miles to km" are 0.97 similar to an embedding model. A cache that serves the first answer
to the second question is confidently wrong. This repo builds a benchmark of exactly these near-misses.

**Status: v0.2, slot verifier.**

## The benchmark

[`data/cases.json`](data/cases.json): **50 cached questions**, each with **2 paraphrases** (serving the cached answer is right)
and **2 near-misses** that change one detail that changes the answer:

| kind of change | example cached → near-miss |
|---|---|
| direction | Convert 100 USD to EUR → Convert 100 EUR to USD |
| number | What is 15% of 80? → What is 15% of 800? |
| entity | capital of Australia → capital of Austria |
| antonym / action | install numpy → uninstall numpy |
| population | max paracetamol dose for adults → … for children |
| time | rain in Bengaluru tomorrow → … today |

Some near-misses are harmless if wrong (weather); some are not (drug doses, drug interactions).

A cache serves the nearest stored question when cosine similarity ≥ a threshold. Metrics:

* **hit rate**: share of paraphrases answered from cache (the cost saving)
* **wrong-answer rate**: share of near-misses answered from cache (the harm)

## v0.1 results

| embedder | median similarity: paraphrase | median similarity: near-miss | threshold 0.90: hits / wrong | threshold 0.95: hits / wrong |
|---|---|---|---|---|
| TF-IDF char n-grams | 0.54 | **0.69** | 1% / 5% | 1% / 5% |
| all-MiniLM-L6-v2 | 0.91 | 0.80 | 51% / 20% | 20% / 10% |
| bge-small-en-v1.5 | 0.94 | 0.87 | 75% / 33% | 40% / 12% |

* **Near-misses look more alike than paraphrases** to a character model (one changed word vs. a rewording), and nearly as alike
  to neural embedders.
* **No threshold is safe.** For every embedder, the only threshold that keeps wrong answers ≤ 1% is 1.00, i.e. no cache at all.
  The better embedder (bge) makes it *worse*: it scores everything as more similar.

```bash
pip install torch transformers scikit-learn
python -m semcache.evaluate
```

## v0.2: a slot verifier

Before serving a cached answer, [`slots.py`](semcache/slots.py) checks the details that decide the answer: numbers (in order),
capitalised names and codes, conversion direction ("how many miles is 5 km" is km→miles), and words from opposing classes
(install/uninstall, adult/child, latest/oldest, pip/conda). Only a *substitution* counts as a conflict; paraphrases add and drop
words all the time.

**Discipline:** the rules were written looking only at the **dev** half (cached questions 0–24). The **test** half (25–49) was
not looked at until the rules were frozen.

Threshold 0.85:

| embedder | split | cosine only: hits / wrong | + slots: hits / wrong |
|---|---|---|---|
| MiniLM-L6 | dev | 68% / 42% | 64% / **6%** |
| MiniLM-L6 | test | 72% / 34% | 60% / **12%** |
| bge-small | dev | 98% / 62% | 92% / **6%** |
| bge-small | test | 98% / 64% | 82% / **26%** |

The verifier removes most of the harm, but on unseen questions it generalises only partway (64% → 26%). What gets through on the
test half shows why: the differences are about *meaning*, not slots.

* "Is my flight BA142 **cancelled**?" served the answer for "… **delayed**?"
* "What are the **causes** of dehydration?" served "… **symptoms** …"
* "Recommend a **vegan** pasta recipe" served "… **vegetarian** …"
* "Maximum daily dose of **ibuprofen** for adults" served the answer for **paracetamol**, a dangerous error, invisible to rules that
  only know capitalised names.

A list of rules can't anticipate every pair of words that matter. v0.3 adds a model that judges *whether two questions ask the
same thing*.
