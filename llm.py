from __future__ import annotations

from pathlib import Path

from config import DEFAULT_PROMPT_PATH, RuntimeConfig, get_env
from ingest import format_context
from retriever import retrieve
from schemas import AnswerResult, RetrievalResult


DEFAULT_NO_BASIS_ANSWER = """## 【法条依据】

未找到对应法律依据。

## 【合规解读】

当前知识库中未检索到能够支持该问题的法律条文，不能作出法律结论。"""


REWRITE_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("事故", "多久"), "生产安全事故 报告 时限 单位负责人"),
    (("事故", "上报"), "生产安全事故 报告 时限 单位负责人"),
    (("事故", "报告"), "生产安全事故 报告 时限 单位负责人"),
    (("迟报",), "生产安全事故 迟报 漏报 谎报 瞒报 处罚 责任"),
    (("瞒报",), "生产安全事故 迟报 漏报 谎报 瞒报 处罚 责任"),
    (("罚",), "安全生产 处罚 罚款 法律责任"),
)


def load_prompt_template(prompt_path: Path = DEFAULT_PROMPT_PATH) -> str:
    if not prompt_path.exists():
        raise RuntimeError(f"未找到提示词文件：{prompt_path}")
    return prompt_path.read_text(encoding="utf-8")


def rewrite_query(question: str) -> str:
    stripped = question.strip()
    for needles, rewrite in REWRITE_RULES:
        if all(needle in stripped for needle in needles):
            return rewrite
    return stripped


def build_llm():
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise RuntimeError("缺少依赖 langchain-openai，请先安装 requirements.txt 中的 Python 库。") from exc

    return ChatOpenAI(
        api_key=get_env("DEEPSEEK_API_KEY", required=True),
        base_url=get_env("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        model=get_env("DEEPSEEK_MODEL", "deepseek-v4-pro"),
        temperature=0,
    )


def build_answer_result(
    question: str,
    retrieval: RetrievalResult,
    *,
    prompt_path: Path = DEFAULT_PROMPT_PATH,
) -> AnswerResult:
    if not retrieval.candidates:
        return AnswerResult(
            question=question,
            answer=DEFAULT_NO_BASIS_ANSWER,
            retrieval=retrieval,
            citations=[],
        )

    documents = [candidate.document for candidate in retrieval.candidates]
    context = format_context(documents)
    prompt = load_prompt_template(prompt_path).replace("{question}", question).replace("{context}", context)
    response = build_llm().invoke(prompt)
    return AnswerResult(
        question=question,
        answer=str(response.content).strip(),
        retrieval=retrieval,
        citations=retrieval.candidates,
    )


def ask_question_result(question: str, *, config: RuntimeConfig) -> AnswerResult:
    rewritten_query = rewrite_query(question) if config.enable_query_rewrite else question
    retrieval = retrieve(question, config=config, rewritten_query=rewritten_query)
    return build_answer_result(question, retrieval)


def ask_question(
    question: str,
    *,
    config: RuntimeConfig,
) -> str:
    return ask_question_result(question, config=config).answer
