"""Rule-based language detection for model routing and the response language (no trained model, no probability).

Languages (``language``):

* ``fj``      iTaukei evidence and no English evidence
* ``mixed``   iTaukei evidence and English evidence (code-switching, e.g. "Au via check taka na noqu balance")
* ``en``      English evidence and no iTaukei evidence
* ``uncertain`` neither: names, numbers, amounts, brands or a lone shared banking noun ("Jone Ratu", "50", "EFL",
  "Balance"). The caller decides (conversation language, manual selection or asking); this module never guesses.

Routes for the classifier (unchanged from v1): ``english`` (en), ``fijian_present`` (fj or mixed), ``uncertain``.

Evidence, strongest first:

1. hand-curated marker lists in ``config/multilingual.yaml`` (iTaukei grammar words; English grammar words and verbs)
2. word lists extracted from the TRAIN split (``config/language_lexicon.json``; see scripts/build_language_lexicon.py)
3. two weak English banking nouns together ("Wallet balance")
4. spelling rules for unknown words: iTaukei words are open syllables (vowel-final, no consonant clusters except
   "dr", no h/x/z); an unknown word breaking them is weak English evidence, two unknown words following them are weak
   iTaukei evidence

Never evidence: personal names (configured list, the customer's contact names, capitalised words inside a sentence),
brands and loanwords used unchanged in iTaukei (EFL, Sole, PIN, app), and words shared by both languages (i, me, a,
via). So "Send $50 to Jone Ratu" is English and "Pay Mere Tawake" is not Fijian.

``certainty`` (high / medium / low) is the amount of evidence, not a calibrated probability.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

ENGLISH, FIJIAN_PRESENT, UNCERTAIN = "english", "fijian_present", "uncertain"
ROUTES = (ENGLISH, FIJIAN_PRESENT, UNCERTAIN)
LANGUAGES = ("en", "fj", "mixed", "uncertain")
# Letters (including macron vowels sometimes written in iTaukei), keeping hyphenated and apostrophe words whole,
# so "e-wallet" is one token rather than the Fijian particle "e" plus "wallet".
_TOKEN = re.compile(r"[a-zāēīōū]+(?:[-'’][a-zāēīōū]+)*")
_TOKEN_CASED = re.compile(r"[A-Za-zĀ-ūāēīōū]+(?:[-'’][A-Za-zĀ-ūāēīōū]+)*")
_FIJIAN_SHAPE = re.compile(r"^(?:(?:dr|[bcdfgjklmnpqrstvwy])?[aeiouāēīōū])+$")


def tokenize(text: str) -> list[str]:
    return [t.replace("’", "'") for t in _TOKEN.findall(str(text).lower())]


@dataclass
class LanguageDetection:
    route: str                       # english | fijian_present | uncertain   (classifier route)
    input_language: str              # en | fj | mixed | undetermined
    method: str
    confidence: float | None         # rule-based: no calibrated probability (always None)
    certainty: str = "low"           # high | medium | low: amount of evidence, not a probability
    fijian_markers_found: list[str] = field(default_factory=list)
    english_markers_found: list[str] = field(default_factory=list)
    weak_fijian: list[str] = field(default_factory=list)
    weak_english: list[str] = field(default_factory=list)
    neutral: list[str] = field(default_factory=list)       # names, brands, shared words (ignored)
    evidence_count: int = 0
    reason: str = ""
    latency_ms: float = 0.0

    @property
    def language(self) -> str:
        return {"en": "en", "fj": "fj", "mixed": "mixed"}.get(self.input_language, "uncertain")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["language"] = self.language
        return d


class RuleBasedLanguageDetector:
    method = "rule_based_lexicon"

    def __init__(self, fijian_markers, english_markers, english_domain_words=(), english_domain_min_count: int = 2,
                 version: int | str = 2, *, lexicon: dict | None = None, neutral=(), shared=(),
                 min_shape_length: int = 4):
        bad = [w for w in [*fijian_markers, *english_markers, *english_domain_words, *neutral, *shared]
               if not isinstance(w, str)]
        if bad:  # e.g. unquoted YAML no/yes/on become booleans
            raise ValueError(f"marker words must be strings (quote them in YAML): {bad}")
        self.fijian = frozenset(w.lower() for w in fijian_markers)
        self.english = frozenset(w.lower() for w in english_markers)
        self.english_domain = frozenset(w.lower() for w in english_domain_words)
        overlap = self.fijian & (self.english | self.english_domain)
        if overlap:
            raise ValueError(f"words listed as both Fijian and English markers: {sorted(overlap)}")
        self.shared = frozenset(w.lower() for w in shared)
        self.neutral = frozenset(w.lower() for w in neutral)
        lex = lexicon or {}
        # Curated markers win over the extracted lists if a word appears in both.
        self.fijian_lex = frozenset(lex.get("fijian_words", ())) - self.english - self.english_domain - self.neutral
        # English number words ("five") are English evidence; weak banking nouns stay weak even if extracted.
        from .numbers import EN_SCALES, EN_WORDS
        self.english_lex = ((frozenset(lex.get("english_words", ())) | frozenset(EN_WORDS) | frozenset(EN_SCALES))
                            - self.fijian - self.neutral - self.shared - self.english_domain)
        self.english_domain_min_count = int(english_domain_min_count)
        self.min_shape_length = int(min_shape_length)
        self.version = version

    @classmethod
    def from_config(cls, cfg: dict) -> "RuleBasedLanguageDetector":
        ld = cfg["language_detection"]
        lexicon = None
        if ld.get("lexicon"):
            from ..config import resolve
            path = resolve(ld["lexicon"])
            lexicon = json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else None
        return cls(ld["fijian_markers"], ld["english_markers"], ld.get("english_domain_words", ()),
                   ld.get("english_domain_min_count", 2), ld.get("version", 2), lexicon=lexicon,
                   neutral=[*ld.get("neutral_names", ()), *ld.get("neutral_terms", ())],
                   shared=ld.get("shared_words", ()),
                   min_shape_length=(ld.get("orthography") or {}).get("min_length", 4))

    # ------------------------------------------------------------------ helpers
    def _possible_names(self, text: str, names) -> set[str]:
        """Capitalised words inside a sentence (not the first word) that are not known words of either language."""
        out = {w.lower() for n in names or () for w in tokenize(n)}
        for sentence in re.split(r"[.!?\n]+", str(text)):
            words = _TOKEN_CASED.findall(sentence)
            for k, w in enumerate(words):
                lw = w.lower()
                if k > 0 and w[:1].isupper() and lw not in self.fijian and lw not in self.english \
                        and lw not in self.english_domain and lw not in self.english_lex:
                    out.add(lw)
        return out

    def _shape(self, tok: str) -> str | None:
        if len(tok) < self.min_shape_length or "-" in tok or "'" in tok:
            return None
        return "fj" if _FIJIAN_SHAPE.match(tok) else "en"

    # ------------------------------------------------------------------ detection
    def detect(self, text: str, names=()) -> LanguageDetection:
        start = time.perf_counter()
        tokens = tokenize(text)
        names_here = self._possible_names(text, names)
        fj, en, domain, weak_fj, weak_en, neutral = [], [], [], [], [], []
        for t in tokens:
            if t in self.fijian:                        # curated iTaukei grammar word (even if capitalised)
                fj.append(t)
            elif t in self.neutral or t in names_here or t in self.shared:
                neutral.append(t)
            elif t in self.english:
                en.append(t)
            elif t in self.fijian_lex:
                fj.append(t)
            elif t in self.english_lex:
                en.append(t)
            elif t in self.english_domain:
                domain.append(t)
            else:
                shape = self._shape(t)
                (weak_fj if shape == "fj" else weak_en if shape == "en" else neutral).append(t)
        english_evidence = en + domain + weak_en
        fijian_present = bool(fj) or (len(weak_fj) >= 2 and not en)
        if fijian_present and english_evidence:
            lang, route = "mixed", FIJIAN_PRESENT
        elif fijian_present:
            lang, route = "fj", FIJIAN_PRESENT
        elif en or len(domain) + len(weak_en) >= self.english_domain_min_count:
            lang, route = "en", ENGLISH
        else:
            lang, route = "undetermined", UNCERTAIN
        if route == ENGLISH:
            count = len(en) + len(domain) + len(weak_en)
        elif route == FIJIAN_PRESENT:
            count = len(fj) + len(weak_fj) // 2 + len(english_evidence)
        else:
            count = 0
        certainty = "high" if count >= 3 else "medium" if count == 2 else "low"
        u = lambda xs: ", ".join(dict.fromkeys(xs))  # noqa: E731
        if lang == "mixed":
            reason = f"iTaukei: {u(fj + weak_fj)}; English: {u(english_evidence)}"
        elif lang == "fj":
            reason = f"iTaukei: {u(fj + weak_fj)}; no English words"
        elif lang == "en":
            reason = f"English: {u(english_evidence)}; no iTaukei words"
        else:
            reason = ("no language evidence: only names, numbers, amounts, brands or shared terms"
                      if tokens or re.search(r"\d", str(text)) else "no words found")
        if neutral and lang != "undetermined":
            reason += f" (ignored: {u(neutral)})"
        return LanguageDetection(route=route, input_language=lang, method=f"{self.method}_v{self.version}",
                                 confidence=None, certainty=certainty if route != UNCERTAIN else "low",
                                 fijian_markers_found=fj, english_markers_found=en + domain, weak_fijian=weak_fj,
                                 weak_english=weak_en, neutral=neutral, evidence_count=count, reason=reason,
                                 latency_ms=(time.perf_counter() - start) * 1000)
