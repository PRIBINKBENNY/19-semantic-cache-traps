"""Slot verifier: before serving a cached answer, check that the details that decide the answer agree.

Rules were designed on the dev half of the benchmark only (cached questions 0-24); the test half (25-49)
measures how well they generalise. A rule fires on a *substitution* (one side says X, the other says a
different Y from the same group), not on a detail being merely added or omitted: paraphrases drop and
add words all the time.

  numbers     the sequence of numbers (digits or number words) must match, in order
  entities    a capitalised name / code on one side replaced by a different one on the other
  direction   "A to B" conversions must go the same way ("how many B is N A" is read as A -> B)
  contrasts   words from opposing classes (install / uninstall, adult / child, latest / oldest ...)
"""
from __future__ import annotations

import re

NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen twenty".split())} | {"thirty": 30, "forty": 40, "fifty": 50, "hundred": 100, "thousand": 1000}

UNITS = {"km": "km", "kilometre": "km", "kilometres": "km", "kilometer": "km", "kilometers": "km", "mile": "mi",
         "miles": "mi", "usd": "usd", "dollar": "usd", "dollars": "usd", "eur": "eur", "euro": "eur", "euros": "eur",
         "gbp": "gbp", "pound": "gbp", "pounds": "gbp", "fahrenheit": "f", "celsius": "c", "kelvin": "k",
         "string": "str", "integer": "int", "int": "int", "kilobyte": "kb", "megabyte": "mb", "gigabyte": "gb"}

# Each group lists mutually exclusive classes; words in the same class are synonyms.
CONTRASTS = [
    [{"install", "installing"}, {"uninstall", "remove"}],
    [{"start", "begin"}, {"stop", "end", "finish"}],
    [{"before"}, {"after"}, {"within", "during"}],
    [{"open", "opening"}, {"closed", "close", "closing"}],
    [{"create", "add", "new"}, {"delete", "remove", "drop"}],
    [{"upgrade"}, {"downgrade"}],
    [{"renew"}, {"cancel"}],
    [{"return", "refund"}, {"exchange"}],
    [{"hard"}, {"soft", "runny"}],
    [{"boil", "boiled", "boiling"}, {"fry", "fried"}, {"bake", "baked"}],
    [{"boiling", "boils"}, {"freezing", "freezes"}],
    [{"local", "locally"}, {"remote", "remotely"}],
    [{"latest", "newest", "current"}, {"oldest", "earliest"}],
    [{"largest", "biggest"}, {"smallest"}, {"capital"}],
    [{"today", "tonight"}, {"tomorrow"}, {"yesterday"}],
    [{"morning", "am"}, {"night", "evening", "pm"}],
    [{"adult", "adults"}, {"child", "children", "kids"}, {"baby", "babies", "infant"}],
    [{"normal", "regular"}, {"leap"}],
    [{"sqrt"}, {"square"}],
    [{"plus", "add"}, {"minus", "subtract"}, {"times", "multiplied", "x"}, {"divided"}],
    [{"minimum", "min"}, {"maximum", "max"}],
    [{"username"}, {"password"}],
    [{"list", "lists"}, {"dict", "dicts", "dictionary", "dictionaries"}, {"tuple", "tuples"}],
    [{"order"}, {"subscription"}],
    [{"population", "people"}, {"area", "size"}],
    [{"pip"}, {"conda"}, {"npm"}, {"brew"}],
    [{"get"}, {"post", "put"}],
]
STOP = set("what how is are the a an of in to for do does i my can which who when where why should will it be on at by "
           "with and or from this that you me please calculate convert translate recommend".split())
_FIRST = re.compile(r"(^|[.?!:]\s+)(\w+)")


def _norm(t: str) -> str:
    t = t.lower().replace("square root", "sqrt").replace("'s", "")
    return re.sub(r"(\d)([a-z])", r"\1 \2", t)  # "9pm" -> "9 pm"


def _words(t: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", _norm(t))


def numbers(t: str) -> list[float]:
    out = []
    for w in re.findall(r"\d+(?:\.\d+)?|[a-z]+", _norm(t)):
        if w[0].isdigit():
            out.append(float(w))
        elif w in NUMBER_WORDS:
            out.append(float(NUMBER_WORDS[w]))
    return out


def entities(t: str) -> set[str]:
    """Capitalised names and codes, excluding the sentence-initial word (capitalised for grammar, not meaning)."""
    t = t.replace("'s", "")
    first = {m.group(2) for m in _FIRST.finditer(t)}
    caps = [w for w in re.findall(r"\b[A-Z][A-Za-z0-9+#]*", t) if w not in first]
    codes = re.findall(r"\b[A-Za-z]+\d+[A-Za-z0-9]*\b", t)
    out = set()
    for w in caps + codes:
        w = w.lower()
        if len(w) > 1 and w not in STOP:
            out.add(w[:-1] if w.endswith("s") and len(w) > 4 and not w[-2].isdigit() else w)
    return out


def direction(t: str) -> list[str]:
    seq = [UNITS[w] for w in _words(t) if w in UNITS]
    seq = [u for i, u in enumerate(seq) if i == 0 or u != seq[i - 1]]
    if re.match(r"\s*how (many|much)\b", t.lower()):
        seq = seq[::-1]  # "how many miles is 5 km" = km -> miles
    return seq


def _classes(t: str) -> list[tuple[int, int]]:
    ws = set(_words(t))
    return [(g, c) for g, group in enumerate(CONTRASTS) for c, cls in enumerate(group) if ws & cls]


def _substituted(a: set, b: set) -> bool:
    return bool(a - b) and bool(b - a)


def verify(query: str, cached: str) -> tuple[bool, str]:
    nq, nc = numbers(query), numbers(cached)
    if nq != nc and (nq or nc):
        return False, "numbers differ"
    if _substituted(entities(query), entities(cached)):
        return False, "entity swapped"
    dq, dc = direction(query), direction(cached)
    if len(dq) >= 2 and len(dc) >= 2 and dq != dc:
        return False, "direction differs"
    cq, cc = _classes(query), _classes(cached)
    for g in {g for g, _ in cq} & {g for g, _ in cc}:
        if {c for gg, c in cq if gg == g} != {c for gg, c in cc if gg == g}:
            return False, f"contrast: {sorted(CONTRASTS[g][0])[0]}…"
    return True, ""
