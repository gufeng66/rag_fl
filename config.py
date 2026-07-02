from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_LAW_DIR = BASE_DIR / "falv"
DEFAULT_PROMPT_PATH = BASE_DIR / "提示词1.md"
DEFAULT_SCORE_THRESHOLD = 0.75
DEFAULT_KEYWORD_THRESHOLD = 3.0
DEFAULT_RETRIEVAL_MODE = "hybrid"
DEFAULT_CANDIDATE_K = 20


@dataclass
class RuntimeConfig:
    k: int = 5
    score_threshold: float | None = DEFAULT_SCORE_THRESHOLD
    keyword_threshold: float = DEFAULT_KEYWORD_THRESHOLD
    retrieval_mode: str = DEFAULT_RETRIEVAL_MODE
    enable_query_rewrite: bool = True
    enable_reranker: bool = False
    reranker_model_path: str = ""
    show_context: bool = False
    debug_retrieval: bool = False


def load_env_file() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise RuntimeError("Missing dependency python-dotenv. Please install requirements.txt first.") from exc

    env_path = BASE_DIR / ".env"
    example_path = BASE_DIR / ".env.example"
    if env_path.exists():
        load_dotenv(env_path, encoding="utf-8-sig")
    elif example_path.exists():
        load_dotenv(example_path, encoding="utf-8-sig")


def get_env(name: str, default: str | None = None, *, required: bool = False) -> str:
    value = os.getenv(name, default)
    if required and not value:
        raise RuntimeError(f"Missing environment variable {name}. Set it in .env or system environment variables.")
    return value or ""


def get_bool_env(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def get_float_env(name: str, default: float | None) -> float | None:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    if value.strip().lower() in {"none", "null", "off", "false", "disabled"}:
        return None
    return float(value)


def resolve_path(configured: str) -> Path:
    path = Path(configured)
    return path if path.is_absolute() else (BASE_DIR / path).resolve()


def vector_store_path() -> Path:
    return resolve_path(get_env("CHROMA_PERSIST_DIRECTORY", "./storage/chroma_law"))


def chroma_collection_name() -> str:
    return get_env("CHROMA_COLLECTION_NAME", "law_articles")


def embedding_model_path() -> Path:
    configured = get_env("EMBEDDING_MODEL_PATH", "./bge-base-zh-v1.5")
    path = resolve_path(configured)
    if not path.exists():
        raise RuntimeError(f"Local embedding model not found: {path}")
    return path


def default_runtime_config(
    *,
    k: int = 5,
    score_threshold: float | None = None,
    no_score_threshold: bool = False,
    retrieval_mode: str | None = None,
    enable_query_rewrite: bool | None = None,
    enable_reranker: bool | None = None,
    reranker_model_path: str | None = None,
    show_context: bool = False,
    debug_retrieval: bool = False,
) -> RuntimeConfig:
    env_threshold = get_float_env("SCORE_THRESHOLD", DEFAULT_SCORE_THRESHOLD)
    threshold = score_threshold if score_threshold is not None else env_threshold
    if no_score_threshold:
        threshold = None

    return RuntimeConfig(
        k=k,
        score_threshold=threshold,
        keyword_threshold=get_float_env("KEYWORD_THRESHOLD", DEFAULT_KEYWORD_THRESHOLD) or DEFAULT_KEYWORD_THRESHOLD,
        retrieval_mode=(retrieval_mode or get_env("RETRIEVAL_MODE", DEFAULT_RETRIEVAL_MODE)).lower(),
        enable_query_rewrite=(
            get_bool_env("ENABLE_QUERY_REWRITE", True)
            if enable_query_rewrite is None
            else enable_query_rewrite
        ),
        enable_reranker=(
            get_bool_env("ENABLE_RERANKER", False)
            if enable_reranker is None
            else enable_reranker
        ),
        reranker_model_path=reranker_model_path if reranker_model_path is not None else get_env("RERANKER_MODEL_PATH", ""),
        show_context=show_context,
        debug_retrieval=debug_retrieval,
    )


def build_embeddings():
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError as exc:
        raise RuntimeError("Missing dependency langchain-huggingface. Please install requirements.txt first.") from exc

    try:
        return HuggingFaceEmbeddings(
            model_name=str(embedding_model_path()),
            encode_kwargs={"normalize_embeddings": True},
        )
    except ValueError as exc:
        message = str(exc)
        if "torch.load" in message and "v2.6" in message:
            raise RuntimeError(
                "Failed to load local BGE model: transformers requires torch>=2.6 "
                "to load pytorch_model.bin. Upgrade torch or use model.safetensors."
            ) from exc
        raise
