from __future__ import annotations

import math
import os
import re
from typing import Any, Iterable

from config import (
    DEFAULT_CANDIDATE_K,
    RuntimeConfig,
    build_embeddings,
    chroma_collection_name,
    vector_store_path,
)
from schemas import RetrievalCandidate, RetrievalResult, SimpleDocument


LEGAL_KEYWORDS = {
    "安全生产",
    "生产安全事故",
    "事故",
    "报告",
    "上报",
    "时限",
    "单位负责人",
    "主要负责人",
    "处罚",
    "罚款",
    "责任",
    "调查",
    "处理",
    "迟报",
    "漏报",
    "谎报",
    "瞒报",
    "整改",
}

ARTICLE_QUERY_RE = re.compile(r"第[一二三四五六七八九十百零〇\d]+条")


def candidate_source_id(document: Any) -> str:
    metadata = getattr(document, "metadata", {}) or {}
    return f"{metadata.get('source_file', '')}:{metadata.get('article', '')}"


def load_vector_store():
    try:
        from langchain_chroma import Chroma
    except ImportError as exc:
        raise RuntimeError("缺少依赖 langchain-chroma 和 chromadb，请先安装 requirements.txt 中的 Python 库。") from exc

    path = vector_store_path()
    if not path.exists():
        raise RuntimeError(f"未找到向量库：{path}。请先运行 python legal_agent.py build-index")

    return Chroma(
        collection_name=chroma_collection_name(),
        embedding_function=build_embeddings(),
        persist_directory=str(path),
    )


def chinese_ngrams(text: str, min_n: int = 2, max_n: int = 3) -> list[str]:
    compact = re.sub(r"\s+", "", text)
    grams: list[str] = []
    for n in range(min_n, max_n + 1):
        grams.extend(compact[index : index + n] for index in range(0, max(0, len(compact) - n + 1)))
    return grams


def query_terms(query: str) -> set[str]:
    terms = set(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]+", query))
    terms.update(keyword for keyword in LEGAL_KEYWORDS if keyword in query)
    terms.update(ARTICLE_QUERY_RE.findall(query))
    terms.update(chinese_ngrams(query))
    return {term for term in terms if term}


def keyword_score(query: str, document: Any) -> float:
    metadata = getattr(document, "metadata", {}) or {}
    content = str(getattr(document, "page_content", ""))
    haystack = " ".join(
        [
            content,
            str(metadata.get("law_name", "")),
            str(metadata.get("chapter", "")),
            str(metadata.get("article", "")),
            str(metadata.get("source_file", "")),
        ]
    )

    score = 0.0
    if query and query in haystack:
        score += 6.0

    for article in ARTICLE_QUERY_RE.findall(query):
        if article == metadata.get("article") or article in haystack:
            score += 5.0

    for keyword in LEGAL_KEYWORDS:
        if keyword in query and keyword in haystack:
            score += 2.0

    terms = query_terms(query)
    if terms:
        matches = sum(1 for term in terms if term in haystack)
        score += matches / math.sqrt(len(terms))

    return round(score, 4)


def vector_retrieve(query: str, k: int) -> list[RetrievalCandidate]:
    store = load_vector_store()
    scored_documents = store.similarity_search_with_score(query, k=k)
    candidates: list[RetrievalCandidate] = []
    for document, score in scored_documents:
        candidates.append(
            RetrievalCandidate(
                document=document,
                source_id=candidate_source_id(document),
                recall_methods={"vector"},
                vector_score=float(score),
            )
        )
    return candidates


def _documents_from_store(store: Any) -> list[SimpleDocument]:
    raw = store.get(include=["documents", "metadatas"])
    documents = raw.get("documents") or []
    metadatas = raw.get("metadatas") or []
    return [
        SimpleDocument(page_content=str(page_content), metadata=dict(metadata or {}))
        for page_content, metadata in zip(documents, metadatas)
    ]


def load_keyword_documents() -> list[SimpleDocument]:
    try:
        import chromadb
    except ImportError as exc:
        raise RuntimeError("缺少依赖 chromadb，请先安装 requirements.txt 中的 Python 库。") from exc

    path = vector_store_path()
    if not path.exists():
        raise RuntimeError(f"未找到向量库：{path}。请先运行 python legal_agent.py build-index")

    client = chromadb.PersistentClient(path=str(path))
    collection = client.get_collection(chroma_collection_name())
    raw = collection.get(include=["documents", "metadatas"])
    documents = raw.get("documents") or []
    metadatas = raw.get("metadatas") or []
    return [
        SimpleDocument(page_content=str(page_content), metadata=dict(metadata or {}))
        for page_content, metadata in zip(documents, metadatas)
    ]


def keyword_retrieve(query: str, k: int, documents: Iterable[Any] | None = None) -> list[RetrievalCandidate]:
    if documents is None:
        documents = load_keyword_documents()

    candidates: list[RetrievalCandidate] = []
    for document in documents:
        score = keyword_score(query, document)
        if score <= 0:
            continue
        candidates.append(
            RetrievalCandidate(
                document=document,
                source_id=candidate_source_id(document),
                recall_methods={"keyword"},
                keyword_score=score,
            )
        )
    return sorted(candidates, key=lambda candidate: candidate.keyword_score, reverse=True)[:k]


def merge_candidates(
    vector_candidates: Iterable[RetrievalCandidate],
    keyword_candidates: Iterable[RetrievalCandidate],
) -> list[RetrievalCandidate]:
    merged: dict[str, RetrievalCandidate] = {}
    for candidate in list(vector_candidates) + list(keyword_candidates):
        existing = merged.get(candidate.source_id)
        if existing is None:
            merged[candidate.source_id] = candidate
            continue
        existing.recall_methods.update(candidate.recall_methods)
        if candidate.vector_score is not None:
            existing.vector_score = candidate.vector_score
        existing.keyword_score = max(existing.keyword_score, candidate.keyword_score)
    return list(merged.values())


def apply_threshold(
    candidates: list[RetrievalCandidate],
    *,
    score_threshold: float | None,
    keyword_threshold: float,
) -> list[RetrievalCandidate]:
    if score_threshold is None:
        return candidates

    filtered: list[RetrievalCandidate] = []
    for candidate in candidates:
        vector_ok = candidate.vector_score is not None and candidate.vector_score <= score_threshold
        keyword_ok = candidate.keyword_score >= keyword_threshold
        if vector_ok or keyword_ok:
            filtered.append(candidate)
    return filtered


def _vector_quality(candidate: RetrievalCandidate) -> float:
    if candidate.vector_score is None:
        return -1.0
    return 1.0 / (1.0 + max(candidate.vector_score, 0.0))


def sort_candidates(candidates: list[RetrievalCandidate]) -> list[RetrievalCandidate]:
    for candidate in candidates:
        rerank = candidate.reranker_score if candidate.reranker_score is not None else -1.0
        vector = _vector_quality(candidate)
        keyword = candidate.keyword_score / 20.0
        candidate.combined_score = round(max(rerank, 0.0) * 2.0 + vector + keyword, 6)

    return sorted(
        candidates,
        key=lambda candidate: (
            candidate.reranker_score is not None,
            candidate.reranker_score if candidate.reranker_score is not None else -1.0,
            _vector_quality(candidate),
            candidate.keyword_score,
        ),
        reverse=True,
    )


def load_reranker(model_path: str | None = None):
    resolved_model_path = (model_path or os.getenv("RERANKER_MODEL_PATH", "")).strip()
    if not resolved_model_path:
        raise RuntimeError("RERANKER_MODEL_PATH is not configured. Set it in .env or the Web UI before enabling reranker.")
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise RuntimeError("缺少依赖 sentence-transformers，无法加载 reranker。") from exc
    return CrossEncoder(resolved_model_path)


def rerank_candidates(
    query: str,
    candidates: list[RetrievalCandidate],
    reranker: Any,
) -> tuple[list[RetrievalCandidate], str | None]:
    if reranker is None or not candidates:
        return candidates, None
    try:
        pairs = [(query, candidate.page_content) for candidate in candidates]
        scores = reranker.predict(pairs)
        for candidate, score in zip(candidates, scores):
            candidate.reranker_score = float(score)
        return sort_candidates(candidates), None
    except Exception as exc:  # Reranker is optional; retrieval must keep working.
        return sort_candidates(candidates), str(exc)


def retrieve(
    question: str,
    *,
    config: RuntimeConfig,
    rewritten_query: str | None = None,
) -> RetrievalResult:
    query = rewritten_query or question
    mode = config.retrieval_mode
    pool_k = max(config.k * 4, DEFAULT_CANDIDATE_K)
    vector_candidates: list[RetrievalCandidate] = []
    keyword_candidates: list[RetrievalCandidate] = []

    if mode in {"vector", "hybrid"}:
        vector_candidates = vector_retrieve(query, pool_k)
    if mode in {"keyword", "hybrid"}:
        keyword_candidates = keyword_retrieve(query, pool_k)
    if mode not in {"vector", "keyword", "hybrid"}:
        raise RuntimeError(f"不支持的检索模式：{mode}")

    candidates = merge_candidates(vector_candidates, keyword_candidates)
    candidates = apply_threshold(
        candidates,
        score_threshold=config.score_threshold,
        keyword_threshold=config.keyword_threshold,
    )

    reranker_error = None
    if config.enable_reranker and candidates:
        try:
            reranker = load_reranker(config.reranker_model_path)
            candidates, reranker_error = rerank_candidates(query, candidates, reranker)
        except Exception as exc:
            reranker_error = str(exc)
            candidates = sort_candidates(candidates)
    else:
        candidates = sort_candidates(candidates)

    return RetrievalResult(
        query=question,
        rewritten_query=query,
        candidates=candidates[: config.k],
        retrieval_mode=mode,
        score_threshold=config.score_threshold,
        threshold_enabled=config.score_threshold is not None,
        reranker_enabled=config.enable_reranker,
        reranker_error=reranker_error,
    )



