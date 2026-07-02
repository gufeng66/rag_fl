from schemas import RetrievalCandidate, SimpleDocument
from retriever import (
    apply_threshold,
    keyword_score,
    merge_candidates,
    rerank_candidates,
    sort_candidates,
)


def make_candidate(article: str, *, vector_score=None, keyword=0.0, methods=None):
    return RetrievalCandidate(
        document=SimpleDocument(
            page_content=f"[Safety Law {article}] production safety accident report penalty",
            metadata={
                "source_file": "law.docx",
                "law_name": "Safety Law",
                "chapter": "Chapter 1",
                "article": article,
            },
        ),
        source_id=f"law.docx:{article}",
        recall_methods=set(methods or []),
        vector_score=vector_score,
        keyword_score=keyword,
    )


def test_keyword_score_rewards_exact_legal_terms_and_article_number():
    document = SimpleDocument(
        page_content="[Accident Regulation Article1] production safety accident report time limit.",
        metadata={
            "law_name": "Accident Regulation",
            "chapter": "Chapter 1",
            "article": "Article1",
            "source_file": "regulation.docx",
        },
    )

    score = keyword_score("production safety accident report time limit", document)

    assert score >= 6.0


def test_merge_candidates_deduplicates_and_preserves_recall_methods_and_scores():
    vector = make_candidate("Article1", vector_score=0.25, methods={"vector"})
    keyword = make_candidate("Article1", keyword=8.0, methods={"keyword"})

    merged = merge_candidates([vector], [keyword])

    assert len(merged) == 1
    assert merged[0].recall_methods == {"vector", "keyword"}
    assert merged[0].vector_score == 0.25
    assert merged[0].keyword_score == 8.0


def test_apply_threshold_filters_weak_vector_candidates_by_default():
    strong = make_candidate("Article1", vector_score=0.2, methods={"vector"})
    weak = make_candidate("Article2", vector_score=1.5, methods={"vector"})

    filtered = apply_threshold([strong, weak], score_threshold=0.75, keyword_threshold=3.0)

    assert [candidate.source_id for candidate in filtered] == ["law.docx:Article1"]


def test_apply_threshold_can_be_disabled():
    weak = make_candidate("Article2", vector_score=1.5, methods={"vector"})

    filtered = apply_threshold([weak], score_threshold=None, keyword_threshold=3.0)

    assert filtered == [weak]


def test_sort_candidates_prefers_reranker_then_vector_then_keyword():
    a = make_candidate("Article1", vector_score=0.7, keyword=9.0)
    b = make_candidate("Article2", vector_score=0.2, keyword=2.0)
    c = make_candidate("Article3", vector_score=0.9, keyword=1.0)
    c.reranker_score = 0.99

    ordered = sort_candidates([a, b, c])

    assert [candidate.source_id for candidate in ordered] == [
        "law.docx:Article3",
        "law.docx:Article2",
        "law.docx:Article1",
    ]


def test_rerank_candidates_falls_back_when_model_fails():
    class BrokenReranker:
        def predict(self, pairs):
            raise RuntimeError("model unavailable")

    candidate = make_candidate("Article1", vector_score=0.2)

    reranked, error = rerank_candidates("accident report", [candidate], BrokenReranker())

    assert reranked == [candidate]
    assert "model unavailable" in error


def test_retrieve_falls_back_when_reranker_loading_fails(monkeypatch):
    from config import RuntimeConfig
    from retriever import retrieve

    candidate = make_candidate("Article1", vector_score=0.2, methods={"vector"})
    monkeypatch.setattr("retriever.vector_retrieve", lambda query, k: [candidate])
    monkeypatch.setattr("retriever.keyword_retrieve", lambda query, k: [])
    monkeypatch.setattr("retriever.load_reranker", lambda model_path=None: (_ for _ in ()).throw(ValueError("bad path")))

    result = retrieve(
        "accident report",
        config=RuntimeConfig(k=1, retrieval_mode="vector", score_threshold=None, enable_reranker=True),
    )

    assert result.candidates == [candidate]
    assert "bad path" in result.reranker_error


def test_retrieve_reports_error_when_reranker_enabled_without_model_path(monkeypatch):
    from config import RuntimeConfig
    from retriever import retrieve

    candidate = make_candidate("Article1", vector_score=0.2, methods={"vector"})
    monkeypatch.delenv("RERANKER_MODEL_PATH", raising=False)
    monkeypatch.setattr("retriever.vector_retrieve", lambda query, k: [candidate])
    monkeypatch.setattr("retriever.keyword_retrieve", lambda query, k: [])

    result = retrieve(
        "accident report",
        config=RuntimeConfig(k=1, retrieval_mode="vector", score_threshold=None, enable_reranker=True),
    )

    assert result.candidates == [candidate]
    assert result.candidates[0].reranker_score is None
    assert "RERANKER_MODEL_PATH" in result.reranker_error


def test_retrieve_uses_configured_reranker_model_path(monkeypatch):
    from config import RuntimeConfig
    from retriever import retrieve

    class FakeReranker:
        def predict(self, pairs):
            return [0.88 for _ in pairs]

    loaded = {}
    candidate = make_candidate("Article1", vector_score=0.2, methods={"vector"})
    monkeypatch.setattr("retriever.vector_retrieve", lambda query, k: [candidate])
    monkeypatch.setattr("retriever.keyword_retrieve", lambda query, k: [])

    def fake_load_reranker(model_path=None):
        loaded["model_path"] = model_path
        return FakeReranker()

    monkeypatch.setattr("retriever.load_reranker", fake_load_reranker)

    config = RuntimeConfig(
        k=1,
        retrieval_mode="vector",
        score_threshold=None,
        enable_reranker=True,
        reranker_model_path="local-reranker",
    )
    result = retrieve("accident report", config=config)

    assert loaded["model_path"] == "local-reranker"
    assert result.reranker_error is None
    assert result.candidates[0].reranker_score == 0.88
