# 19 · semantic-cache-traps

**Semantic caches make LLM apps cheaper by reusing answers to "similar" questions. This repo measures how often they serve the
wrong answer, and how to stop it.**

![Similar questions, different answers](docs/traps.png)

"Convert 5 km to miles" and "Convert 5 miles to km" are 0.97 similar to an embedding model. A cache that serves the first answer
to the second question is confidently wrong. This repo builds a benchmark of exactly these near-misses.

## Iterations

| version | what changed | headline result (bge-small) |
|---|---|---|
| [v0.1](../../tree/v0.1) | near-miss benchmark: 50 cached questions, 100 paraphrases, 100 near-misses; threshold sweep, 3 embedders | **no threshold is safe**: at 0.85, 98% hits but 62% of near-misses get a wrong answer |
| [v0.2](../../tree/v0.2) | slot verifier (numbers, entities, direction, contrast classes), designed on dev, tested on held-out half | wrong answers 64% → 26% on unseen questions |
| [v0.3](../../tree/v0.3) | duplicate-question cross-encoder as a judge; four policies with thresholds chosen on dev | slots + judge: **56% hits, 6% wrong** on unseen questions, dangerous swaps caught |

**Status: v0.3.**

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

## v0.3: a judge that reads both questions

![Similarity overlap](docs/overlap.png)

[`judge.py`](semcache/judge.py) uses `cross-encoder/quora-distilroberta-base`, a model trained on Quora's duplicate-question pairs.
It reads the new question and the cached one *together* and returns P(same question). It's slower than a dot product
(11 ms per pair on CPU), so it only runs on the single nearest candidate.

The judge and the rules fail in **opposite** places:

| pair | slots | judge |
|---|---|---|
| 5 miles → km vs 5 km → miles | ✅ catches the direction | ❌ 0.98 "same" |
| ibuprofen vs paracetamol max dose | ❌ lowercase drug names aren't entities | ✅ 0.000 |
| "How many miles is 5 km?" vs "Convert 5 km to miles" | ✅ same | ❌ 0.001, a lost hit |

So the best policy uses both. Thresholds chosen on the **dev** half with a cost-aware objective (one wrong answer is as bad as
five missed hits), then scored on the **test** half:

| policy | chosen on dev | test: hits | test: wrong answers |
|---|---|---|---|
| cosine | t=0.95 | 40% | 4% |
| + slots | t=0.85 | 82% | 26% |
| + judge | t=0.8, p=0.3 | 58% | 6% |
| + slots + judge | t=0.75, p=0.1 | 56% | 6% |

![Frontier](docs/frontier.png)

**Reading this honestly:**

* With **slots + judge**, 3 of 50 unseen near-misses still get a cached answer: *causes* vs *symptoms* of dehydration, *vegan* vs
  *vegetarian* pasta, *how long* vs *how much* shipping. None is a safety issue; the ibuprofen/paracetamol swap and every
  direction/number trap are caught.
* **Cosine alone at 0.95** looks fine on test (4% wrong) but had **20%** wrong on dev. With 50 near-misses per half, one
  question moves the rate by 2 points, so single-threshold results are noisy and the dev/test gap is the real warning.
* **The price is hits**: a safe cache answers about half of the genuine repeats instead of nearly all of them. For FAQ traffic
  that's still a big saving; for anything medical or financial it's the only acceptable trade.

**Practical recipe:** embed → nearest neighbour → slot check → duplicate judge → serve. Never serve on similarity alone.

## Reproduce

```bash
python -m semcache.evaluate   # v0.1 threshold sweep
python -m semcache.policies   # v0.3 policies, dev-chosen thresholds, test results
python -m semcache.viz        # figures
pytest -q
```
