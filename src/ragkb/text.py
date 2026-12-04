"""Lexical analysis for BM25: tokenisation and stemming.

Implemented in-repo rather than pulled from NLTK so the lexical side of the
system is fully inspectable and has no heavyweight dependency. Whether stemming
helps on this corpus is an empirical question answered in RETRIEVAL_BASELINE.md,
not an assumption baked into the code.
"""
from __future__ import annotations

import re
from functools import lru_cache

# Keep intra-token punctuation that carries meaning in protocol text:
# "http/1.1", "rfc9110", "content-type", "x-forwarded-for", "utf-8".
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[./_-][a-z0-9]+)*")

# A deliberately small stop list. Aggressive stop-wording is harmful here
# because RFC requirement language ("must", "should", "may", "not") is exactly
# what users search for.
STOPWORDS = frozenset("""
a an the of to in for on at by is are was were be been being
this that these those it its as and or if then than with from
""".split())

_VOWELS = frozenset("aeiou")


def _is_consonant(w: str, i: int) -> bool:
    c = w[i]
    if c in _VOWELS:
        return False
    if c == "y":
        return i == 0 or not _is_consonant(w, i - 1)
    return True


def _measure(stem: str) -> int:
    """Porter's m: the number of vowel-consonant sequences in the stem."""
    n, i, prev_c = 0, 0, None
    while i < len(stem):
        c = _is_consonant(stem, i)
        if prev_c is False and c is True:
            n += 1
        prev_c = c
        i += 1
    return n


def _has_vowel(stem: str) -> bool:
    return any(not _is_consonant(stem, i) for i in range(len(stem)))


def _double_consonant_end(w: str) -> bool:
    return len(w) >= 2 and w[-1] == w[-2] and _is_consonant(w, len(w) - 1)


def _cvc(w: str) -> bool:
    if len(w) < 3:
        return False
    if not (_is_consonant(w, len(w) - 3) and not _is_consonant(w, len(w) - 2)
            and _is_consonant(w, len(w) - 1)):
        return False
    return w[-1] not in "wxy"


_STEP2 = [("ational", "ate"), ("tional", "tion"), ("enci", "ence"), ("anci", "ance"),
          ("izer", "ize"), ("abli", "able"), ("alli", "al"), ("entli", "ent"),
          ("eli", "e"), ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"),
          ("ator", "ate"), ("alism", "al"), ("iveness", "ive"), ("fulness", "ful"),
          ("ousness", "ous"), ("aliti", "al"), ("iviti", "ive"), ("biliti", "ble")]
_STEP3 = [("icate", "ic"), ("ative", ""), ("alize", "al"), ("iciti", "ic"),
          ("ical", "ic"), ("ful", ""), ("ness", "")]
_STEP4 = ["al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement",
          "ment", "ent", "ou", "ism", "ate", "iti", "ous", "ive", "ize"]


@lru_cache(maxsize=200_000)
def porter_stem(word: str) -> str:
    """Porter (1980) stemmer. Short tokens and non-alphabetic tokens pass through."""
    w = word
    if len(w) <= 2 or not w.isalpha():
        return w

    # Step 1a
    if w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("ies"):
        w = w[:-2]
    elif w.endswith("ss"):
        pass
    elif w.endswith("s"):
        w = w[:-1]

    # Step 1b
    if w.endswith("eed"):
        if _measure(w[:-3]) > 0:
            w = w[:-1]
    else:
        second = False
        if w.endswith("ed") and _has_vowel(w[:-2]):
            w, second = w[:-2], True
        elif w.endswith("ing") and _has_vowel(w[:-3]):
            w, second = w[:-3], True
        if second:
            if w.endswith(("at", "bl", "iz")):
                w += "e"
            elif _double_consonant_end(w) and not w.endswith(("l", "s", "z")):
                w = w[:-1]
            elif _measure(w) == 1 and _cvc(w):
                w += "e"

    # Step 1c
    if w.endswith("y") and _has_vowel(w[:-1]):
        w = w[:-1] + "i"

    for suf, rep in _STEP2:                       # Step 2
        if w.endswith(suf):
            if _measure(w[: -len(suf)]) > 0:
                w = w[: -len(suf)] + rep
            break
    for suf, rep in _STEP3:                       # Step 3
        if w.endswith(suf):
            if _measure(w[: -len(suf)]) > 0:
                w = w[: -len(suf)] + rep
            break
    for suf in _STEP4:                            # Step 4
        if w.endswith(suf):
            stem = w[: -len(suf)]
            if _measure(stem) > 1 and not (suf in ("ion",) and not stem.endswith(("s", "t"))):
                w = stem
            break
    if w.endswith("ion") and _measure(w[:-3]) > 1 and w[:-3].endswith(("s", "t")):
        w = w[:-3]

    # Step 5
    if w.endswith("e"):
        m = _measure(w[:-1])
        if m > 1 or (m == 1 and not _cvc(w[:-1])):
            w = w[:-1]
    if _measure(w) > 1 and _double_consonant_end(w) and w.endswith("l"):
        w = w[:-1]
    return w


_SPLIT_COMPOUND_RE = re.compile(r"[./_-]")


def tokenize(text: str, stem: bool = True, drop_stopwords: bool = True,
             min_length: int = 1, expand_compounds: bool = True) -> list[str]:
    """Tokenise for lexical retrieval.

    ``expand_compounds`` emits both the whole compound and its parts, so
    "content-type" is reachable from the query "content type" while an exact
    "content-type" query still gets the undiluted compound match. Whether this
    helps is measured, not assumed -- see RETRIEVAL_BASELINE.md.
    """
    toks = _TOKEN_RE.findall(text.lower())
    out: list[str] = []
    for t in toks:
        pieces = [t]
        if expand_compounds and _SPLIT_COMPOUND_RE.search(t):
            pieces.extend(p for p in _SPLIT_COMPOUND_RE.split(t) if p)
        for piece in pieces:
            if len(piece) < min_length:
                continue
            if drop_stopwords and piece in STOPWORDS:
                continue
            out.append(porter_stem(piece) if stem else piece)
    return out
