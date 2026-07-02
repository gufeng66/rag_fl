from __future__ import annotations

from cli import main, parse_args, run_chat
from config import load_env_file
from ingest import (
    article_to_document,
    build_index,
    format_context,
    format_source,
    normalize_text,
    parse_law_docx,
    read_docx_paragraphs,
)
from llm import DEFAULT_NO_BASIS_ANSWER, ask_question as _ask_question
from retriever import retrieve
from schemas import LawArticle


def ask_question(
    question: str,
    *,
    k: int = 5,
    score_threshold: float | None = None,
    show_context: bool = False,
) -> str:
    from config import default_runtime_config

    config = default_runtime_config(
        k=k,
        score_threshold=score_threshold,
        no_score_threshold=score_threshold is None,
        show_context=show_context,
    )
    return _ask_question(question, config=config)


__all__ = [
    "DEFAULT_NO_BASIS_ANSWER",
    "LawArticle",
    "article_to_document",
    "ask_question",
    "build_index",
    "format_context",
    "format_source",
    "load_env_file",
    "main",
    "normalize_text",
    "parse_args",
    "parse_law_docx",
    "read_docx_paragraphs",
    "retrieve",
    "run_chat",
]


if __name__ == "__main__":
    raise SystemExit(main())
