from llm import DEFAULT_NO_BASIS_ANSWER, build_answer_result, rewrite_query
from schemas import RetrievalResult


def test_rewrite_query_expands_accident_reporting_question():
    rewritten = rewrite_query("出事故多久上报")

    assert "生产安全事故" in rewritten
    assert "报告" in rewritten
    assert "时限" in rewritten
    assert "单位负责人" in rewritten


def test_rewrite_query_returns_original_when_no_rule_matches():
    assert rewrite_query("安全生产法第二条是什么") == "安全生产法第二条是什么"


def test_build_answer_result_refuses_when_retrieval_has_no_candidates():
    result = build_answer_result("随便问", RetrievalResult(query="随便问", rewritten_query="随便问", candidates=[]))

    assert result.answer == DEFAULT_NO_BASIS_ANSWER
    assert result.citations == []
