"""Context-aware query resolution for support questions.

Every support question gets a FRESH retrieval. The previous support topic is used only when the new question needs it:

    independent   the question names its own topic ("How do I add funds to my account?" after a GroupWealth answer):
                  searched exactly as asked; the previous FAQ, category and topic are not used.
    follow_up     the question refers back ("Can I delete it later?", "And from locked buckets?") or has no topic of its
                  own ("What documents do I need?"): rewritten into a standalone query with the previous topic's label
                  only ("What documents do I need for GroupWealth?"), never the previous FAQ's full wording.
                  An implicit follow-up (no reference word) is only kept if the record it finds shares a content word
                  with the customer's own question, so "What is the weather today?" is not turned into a GroupWealth
                  question just because GroupWealth was discussed before.
    ambiguous     no topic, no usable context and nothing to search ("How do I set it up?" as a first message):
                  the customer is asked which feature they mean (no retrieval, no LLM call).
    action        an action request after a support answer ("Send $50 to Jone"): decided by the support gate before
                  this module runs; recorded as ``action_transition`` and the support topic is cleared.

The topic lexicon lives in ``config/support_synonyms.yaml`` (staff can extend it).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from .lexicon import REFERENCE_WORDS, get_lexicon

CONTINUATION = re.compile(r"^\s*(and|also|plus|what about|how about|same for|then)\b[\s,]*", re.I)
REFERENCE = re.compile(r"\b(it|its|that|this|these|those|them|they|there|one|same)\b", re.I)
# "is that possible" / "is it possible" inside a question that names its own topic is not a reference back
SELF_CONTAINED_REFERENCE = re.compile(r"\b(is (it|that|this) (possible|allowed|safe|free)|is there (a|any))\b", re.I)
_STEM = re.compile(r"(ings?|ed|es|s|e)$")


def stem(word: str) -> str:
    return _STEM.sub("", word) if len(word) > 4 else word


@dataclass
class Resolution:
    kind: str                         # independent | follow_up | follow_up_candidate | ambiguous | action_transition
    question: str
    resolved_query: str
    previous_topic: str | None = None
    previous_faq_ids: list = field(default_factory=list)
    question_topics: list = field(default_factory=list)
    content_words: list = field(default_factory=list)
    reason: str = ""
    explicit_reference: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def _rewrite(question: str, label: str) -> str:
    q = CONTINUATION.sub("", question.strip()).strip()
    q = q[:1].upper() + q[1:] if q else q
    core = q.rstrip(" ?.!")
    # replace the first reference word with the topic ("How much does it cost?" -> "How much does GroupWealth cost?")
    m = REFERENCE.search(core)
    if m and m.group(1).lower() in ("it", "one", "that", "this", "them", "they", "those", "these"):
        return f"{core[:m.start()]}{label}{core[m.end():]}?"
    return f"{core} for {label}?"


def resolve_question(question: str, support_context: dict | None) -> Resolution:
    lex = get_lexicon()
    topics = lex.topics_in(question)
    content = lex.content_words(question)
    ctx = support_context or {}
    prev_label = ctx.get("topic_label")
    prev_topics = ctx.get("topics") or ([prev_label] if prev_label else [])
    continuation = bool(CONTINUATION.match(question))
    reference = bool(REFERENCE.search(question)) and not SELF_CONTAINED_REFERENCE.search(question)
    base = dict(question=question, previous_topic=prev_label, previous_faq_ids=list(ctx.get("faq_ids") or []),
                question_topics=topics, content_words=content, explicit_reference=continuation or reference)
    if not prev_label:
        if not topics and (not content or (reference and len(content) <= 2)):
            return Resolution("ambiguous", resolved_query=question,
                              reason="no topic in the question and no earlier support topic to read it with", **base)
        return Resolution("independent", resolved_query=question, reason="no earlier support topic", **base)
    if continuation:
        return Resolution("follow_up", resolved_query=_rewrite(question, prev_label),
                          reason="continues the previous topic ('and ...', 'what about ...')", **base)
    if topics:
        same = set(topics) & set(prev_topics)
        why = ("names the same topic itself" if same and set(topics) <= set(prev_topics)
               else f"names its own topic ({', '.join(topics)})")
        return Resolution("independent", resolved_query=question, reason=f"{why}: searched as asked", **base)
    if reference:
        return Resolution("follow_up", resolved_query=_rewrite(question, prev_label),
                          reason="refers back to the previous topic ('it', 'that', 'one', ...)", **base)
    if not content:
        return Resolution("follow_up", resolved_query=_rewrite(question, prev_label),
                          reason="no topic of its own: read with the previous topic", **base)
    return Resolution("follow_up_candidate", resolved_query=_rewrite(question, prev_label),
                      reason="no topic of its own: read with the previous topic if the record also matches the "
                             "customer's own words", **base)


def shares_content(question_words: list[str], record_text: str) -> bool:
    """Does the record share at least one content word (stemmed) with the customer's own question?"""
    from .retriever import normalize_text
    rec = {stem(w) for w in normalize_text(record_text).split()}
    lex = get_lexicon()
    expanded, _ = lex.expand(" ".join(question_words))
    words = {stem(w) for w in normalize_text(expanded).split() if w not in REFERENCE_WORDS}
    return bool(words & rec)


def context_from_answer(question: str, resolution: Resolution | None, top_question: str, top_category: str) -> dict:
    """Topic fields kept in the conversation's support context after an answer."""
    lex = get_lexicon()
    q = resolution.resolved_query if resolution else question
    topics = list(dict.fromkeys(lex.topics_in(q) + lex.topics_in(top_question)))
    label = topics[0] if topics else (resolution.previous_topic if resolution and resolution.kind == "follow_up"
                                      else None) or top_category.replace("_", " ")
    return {"topic_label": label, "topics": topics or [label], "resolved_query": q}


def context_from_question(question: str, resolution: Resolution | None) -> dict | None:
    """After an escalation: keep the NEW question's topic (so a follow-up refers to it), never the older one."""
    lex = get_lexicon()
    q = resolution.resolved_query if resolution else question
    topics = lex.topics_in(q)
    if not topics:
        if resolution and resolution.kind == "follow_up" and resolution.previous_topic:
            topics = [resolution.previous_topic]
        else:
            return None
    return {"topic": q, "topic_label": topics[0], "topics": topics, "resolved_query": q, "faq_ids": [],
            "category": None, "offer": None, "entities": None, "terms": ""}
