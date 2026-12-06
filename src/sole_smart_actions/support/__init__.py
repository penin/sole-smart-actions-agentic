"""Customer support with Retrieval-Augmented Generation (RAG) over the Sole FAQ knowledge base.

Independent of the intent classifiers: the knowledge base can grow and change without retraining anything.

    schema          FAQ record schema (extends the supplied sole_faq.json) and validation
    storage         atomic JSON writes, lock files, append-only logs
    retriever       TF-IDF (word + character) cosine retrieval behind a replaceable interface
    knowledge_base  loading, hot reload, versioned edits, approval workflow, duplicates and conflicts
    gate            instruction vs action vs account-specific (code, not prompt)
    normalize       iTaukei glossary expansion and optional LLM query translation
    service         lookup -> answer / escalate decision, direct-answer check, cache, counters
    gaps            sanitised knowledge-gap log with grouping
    escalation      safe escalation messages (no invented tickets)
    website         monitoring of sole-fintech.com for new or changed support content (review queue)
"""

from .gate import GateResult, classify
from .knowledge_base import KnowledgeBaseError, KnowledgeBaseService
from .service import LookupResult, SupportHit, SupportService
from .settings import SupportSettings

__all__ = ["GateResult", "classify", "KnowledgeBaseError", "KnowledgeBaseService", "LookupResult", "SupportHit",
           "SupportService", "SupportSettings"]
