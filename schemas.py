from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class LawArticle:
    source_file: str
    law_name: str
    chapter: str
    article: str
    text: str


@dataclass
class SimpleDocument:
    page_content: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalCandidate:
    document: Any
    source_id: str
    recall_methods: set[str] = field(default_factory=set)
    vector_score: float | None = None
    keyword_score: float = 0.0
    reranker_score: float | None = None
    combined_score: float = 0.0

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(getattr(self.document, "metadata", {}) or {})

    @property
    def page_content(self) -> str:
        return str(getattr(self.document, "page_content", ""))


@dataclass
class RetrievalResult:
    query: str
    rewritten_query: str
    candidates: list[RetrievalCandidate]
    retrieval_mode: str = "hybrid"
    score_threshold: float | None = None
    threshold_enabled: bool = True
    reranker_enabled: bool = False
    reranker_error: str | None = None


@dataclass
class AnswerResult:
    question: str
    answer: str
    retrieval: RetrievalResult
    citations: list[RetrievalCandidate] = field(default_factory=list)
