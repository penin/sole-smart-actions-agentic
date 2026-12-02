"""Transparent fuzzy / phonetic matching of contact names (typed or speech-transcribed), iTaukei-aware.

Problem: speech recognisers (and hurried typing) turn iTaukei names into English look-alikes: "Jone" -> "Johnny",
"Mere" -> "Mary", "Waqa" -> "Wanga", "Litia" -> "Lithia". Exact search then finds nothing.

Approach (no model, no training): spell each name as an approximate SOUND key, using iTaukei orthography for the
saved contact names and English spelling conventions for the query, then compare keys.

iTaukei letters with non-English sound values (standard iTaukei orthography; to be confirmed by a fluent speaker):
    c = "th" as in "that"      ->  T          q = "ngg" as in "finger"  ->  N
    g = "ng" as in "singer"    ->  N          b = "mb" (prenasalised)   ->  b
    d = "nd" (prenasalised)    ->  d          j = "ch" / "j"            ->  J
    dr = prenasalised trill    ->  dr         vowels a e i o u: pure vowels
English spellings in a query mapped to the same symbols: th -> T, ng -> N, ch/tch/j/dg(e) -> J, mb -> b, nd -> d,
ph -> f, c before e/i/y -> s, other c/ck -> k, qu -> kw, x -> ks, wh -> w, doubled letters collapsed, h inside a name dropped,
final y / ey / ie / ee -> i, oo -> u, final silent e dropped only for English (never for iTaukei names, where final
vowels are pronounced: "Jone" = "cho-ne").

Comparison: the consonant skeleton (v and w treated alike: iTaukei v is a soft bilabial sound often heard as either)
and the whole sound key (edit distance). Every suggestion carries the rule that produced it.

Safety: this only SUGGESTS. Exact matches keep the existing behaviour; suggestions are never auto-selected (even a
single one): the customer must pick one or reject them all. Only the signed-in customer's contacts are searched.
"""

from __future__ import annotations

import re
import unicodedata

VOWELS = set("aeiou")
SUGGEST_MIN_SIMILARITY = 0.74


def _plain(text: str) -> str:
    t = unicodedata.normalize("NFKD", str(text).lower())
    return re.sub(r"[^a-z]", "", "".join(ch for ch in t if not unicodedata.combining(ch)))


def fijian_key(name: str) -> str:
    """Sound key of an iTaukei (saved contact) spelling."""
    s = _plain(name)
    s = s.replace("dr", "R")                     # keep the prenasalised trill distinct from d
    out = []
    for ch in s:
        out.append({"c": "T", "q": "N", "g": "N", "j": "J", "v": "V", "w": "V"}.get(ch, ch))
    return _collapse("".join(out).replace("R", "dr"))


def english_key(word: str) -> str:
    """Sound key of a spelling produced by English conventions (ASR output, anglicised typing)."""
    s = _plain(word)
    for a, b in [("tch", "J"), ("dge", "J"), ("dg", "J"), ("ch", "J"), ("th", "T"), ("ng", "N"), ("ph", "f"),
                 ("wh", "w"), ("qu", "kw"), ("ck", "k"), ("mb", "b"), ("nd", "d"), ("x", "ks"), ("oo", "u"),
                 ("ee", "i"), ("ea", "i")]:
        s = s.replace(a, b)
    s = re.sub(r"c(?=[eiy])", "s", s).replace("c", "k").replace("j", "J")
    s = s[:1] + s[1:].replace("h", "")                             # silent h inside a name ("John", "Sarah")
    s = re.sub(r"(ey|ie|y)$", "i", s)
    s = re.sub(r"(?<=[^aeiou][aeiou][^aeiou])e$", "", s) if len(s) > 3 else s     # English silent final e
    s = s.replace("y", "i").replace("v", "V").replace("w", "V")
    return _collapse(s)


def _collapse(s: str) -> str:
    return re.sub(r"(.)\1+", r"\1", s)


def skeleton(key: str) -> str:
    return "".join(ch for ch in key if ch not in VOWELS)


def _distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return 1.0 - _distance(a, b) / max(len(a), len(b))


def _best(query_word: str, name_word: str) -> tuple[float, str]:
    """Best evidence that one query word refers to one name word: (score, rule)."""
    q_plain, n_plain = _plain(query_word), _plain(name_word)
    if not q_plain or not n_plain:
        return 0.0, ""
    if q_plain == n_plain:
        return 1.0, "exact"
    spelled = similarity(q_plain, n_plain)
    qk_en, qk_fj, nk = english_key(q_plain), fijian_key(q_plain), fijian_key(n_plain)
    sound = max(similarity(qk_en, nk), similarity(qk_fj, nk))
    same_skeleton = len(skeleton(nk)) >= 2 and skeleton(nk) in (skeleton(qk_en), skeleton(qk_fj))
    if same_skeleton and _plain(query_word)[0] in (n_plain[0], {"j": "c", "c": "j"}.get(n_plain[0], "")) or \
            (same_skeleton and qk_en[:1] == nk[:1]):
        return round(0.6 + 0.4 * sound, 3), "same consonant sounds (iTaukei spelling rules)"
    if sound >= spelled and sound >= SUGGEST_MIN_SIMILARITY:
        return sound, "similar sound (iTaukei spelling rules)"
    if spelled >= SUGGEST_MIN_SIMILARITY:
        return spelled, "similar spelling (edit distance)"
    return max(sound, spelled), ""


def suggest(term: str, contacts: list[dict], *, limit: int = 4) -> list[dict]:
    """Ranked suggestions for a term that matched no contact exactly. Each: contact, score, rule, matched words."""
    words = [w for w in re.split(r"[\s,]+", str(term)) if _plain(w)]
    if not words:
        return []
    ranked = []
    for c in contacts:
        parts = c["name"].split()
        total, rules, matched = 0.0, [], []
        for w in words:
            score, rule, part = max(((*_best(w, p), p) for p in parts), key=lambda x: x[0])
            if score < SUGGEST_MIN_SIMILARITY:
                break                                   # every word typed/heard must match some part of the name
            total += score
            rules.append(rule)
            matched.append(f"{w}→{part}")
        else:
            ranked.append({"contact": c, "score": round(total / len(words), 3), "rule": "; ".join(dict.fromkeys(rules)),
                           "matched": matched})
    ranked.sort(key=lambda r: (-r["score"], r["contact"]["name"]))
    return ranked[:limit]
