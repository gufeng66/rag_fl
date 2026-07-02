# Legal RAG Upgrade Design

## Goal

Upgrade the local legal RAG assistant without breaking the existing CLI commands:

- `python legal_agent.py build-index`
- `python legal_agent.py ask "问题"`
- `python legal_agent.py chat`

The upgraded system must improve retrieval quality and answer safety, expose retrieval evidence, and add a simple local Web UI.

## Current State

The project currently keeps configuration, document parsing, indexing, retrieval, LLM calls, and CLI handling in `legal_agent.py`. It uses local `.docx` legal documents, BGE Chinese embeddings, Chroma, DeepSeek-compatible ChatOpenAI, and a command-line interface.

The project directory is not a git repository, so design and implementation artifacts will be written to disk but not committed.

## Architecture

The code will be split into focused top-level modules:

- `config.py`: environment loading, paths, default retrieval settings, model settings.
- `schemas.py`: shared dataclasses for law articles, retrieval candidates, retrieval results, and answer results.
- `ingest.py`: `.docx` reading, legal article parsing, LangChain document creation, Chroma index building.
- `retriever.py`: vector retrieval, keyword retrieval, hybrid merging, threshold filtering, optional reranking.
- `llm.py`: prompt loading, query rewriting, LLM construction, answer generation.
- `cli.py`: argument parsing and `build-index`, `ask`, `chat`, `web` commands.
- `web_ui.py`: Streamlit app for local demo and debugging.
- `legal_agent.py`: compatibility entrypoint and lightweight re-exports.

This keeps dependencies one-way: CLI and Web UI call public orchestration functions; LLM calls retriever; retriever calls config and ingest helpers; ingest calls config and schemas.

## Hybrid Retrieval

Vector retrieval remains backed by Chroma. Keyword retrieval reads all Chroma documents from the same collection and computes a deterministic Chinese-friendly score using:

- exact query substring matches,
- law name, chapter, and article metadata matches,
- article-number matches,
- legal domain keyword matches,
- Chinese character n-gram overlap.

Hybrid retrieval supports `vector`, `keyword`, and `hybrid` modes. Results are merged by stable source ID (`source_file:article`), deduplicated, and annotated with recall methods, vector distance, keyword score, combined score, and metadata.

## Reranker

Reranking is optional and disabled by default. When `ENABLE_RERANKER=true` and `RERANKER_MODEL_PATH` is set, `sentence_transformers.CrossEncoder` is loaded and used to score `(question, document_text)` pairs. If loading or prediction fails, the system records the error and falls back to hybrid ordering.

## Threshold Strategy

The default legal-safety behavior enables a threshold. `SCORE_THRESHOLD` defaults to `0.75` for vector distance, where lower is better. Users can override with `--score-threshold` or disable with `--no-score-threshold`. Keyword-only candidates are still allowed when their keyword score is strong enough; weak candidates are filtered before the LLM sees them.

If no reliable candidates remain, the system returns the fixed no-basis answer.

## Query Rewrite

Query rewrite is a retrieval-only step. A deterministic rule-based rewrite expands common safety-production legal questions with search keywords. Optional LLM rewrite can be added later, but the first implementation keeps the feature reliable and offline-friendly. Rewrite failures return the original query.

Debug mode shows the original question, rewritten query, retrieval mode, threshold status, and candidate scores.

## Web UI

Streamlit is used because it is already installed in the current environment and is the lowest-cost local demo path. The UI provides:

- question input,
- answer display,
- retrieval configuration controls,
- cited article table,
- scores and recall methods,
- expandable raw context per result.

The Web UI is additive and does not replace CLI usage.

## Compatibility

`legal_agent.py` remains executable. Existing command names and defaults are preserved as much as possible, except that score threshold is now safely enabled by default. Existing import-style usage is supported through re-exported functions.

## Testing

Tests cover parsing, query rewrite, keyword scoring, hybrid merging, threshold filtering, reranker fallback, and CLI argument compatibility. Heavy dependencies such as Chroma, embeddings, and DeepSeek calls are isolated behind functions and not required for unit tests.
