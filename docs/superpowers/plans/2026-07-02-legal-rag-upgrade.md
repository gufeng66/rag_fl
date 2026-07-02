# Legal RAG Upgrade Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement hybrid retrieval, optional reranking, safe default thresholds, query rewrite, module split, README, and Streamlit UI while preserving existing CLI commands.

**Architecture:** Split the single-file script into focused modules with dataclass-based contracts. Keep runtime behavior conservative: retrieval evidence must exist before the LLM is called, and all advanced features must have fallback paths.

**Tech Stack:** Python, LangChain, Chroma, sentence-transformers, Streamlit, pytest.

---

### Task 1: Add Tests For Core Contracts

**Files:**
- Create: `tests/test_ingest.py`
- Create: `tests/test_retriever.py`
- Create: `tests/test_llm.py`
- Create: `tests/test_cli.py`

- [ ] Write tests for parsing Chinese law paragraphs into law articles.
- [ ] Write tests for deterministic query rewrite.
- [ ] Write tests for keyword scoring and article-number matching.
- [ ] Write tests for hybrid candidate merging and recall-method preservation.
- [ ] Write tests for default threshold filtering and manual threshold disabling.
- [ ] Write tests for reranker failure fallback.
- [ ] Write tests that CLI still accepts `build-index`, `ask`, and `chat`.

### Task 2: Split Runtime Modules

**Files:**
- Create: `config.py`
- Create: `schemas.py`
- Create: `ingest.py`
- Create: `retriever.py`
- Create: `llm.py`
- Create: `cli.py`
- Modify: `legal_agent.py`

- [ ] Move environment loading and default settings to `config.py`.
- [ ] Move shared dataclasses to `schemas.py`.
- [ ] Move document parsing and index building to `ingest.py`.
- [ ] Move retrieval and ranking logic to `retriever.py`.
- [ ] Move prompt, rewrite, LLM, and answer orchestration to `llm.py`.
- [ ] Move argument parsing and command dispatch to `cli.py`.
- [ ] Keep `legal_agent.py` as executable compatibility entrypoint.

### Task 3: Implement Hybrid Retrieval And Reranker Fallback

**Files:**
- Modify: `retriever.py`
- Modify: `schemas.py`

- [ ] Add vector, keyword, and hybrid retrieval modes.
- [ ] Deduplicate candidates by stable source ID.
- [ ] Preserve metadata, recall methods, vector distance, keyword score, reranker score, and combined score.
- [ ] Add optional CrossEncoder reranker loading.
- [ ] Fall back to hybrid ordering when reranker is disabled or unavailable.

### Task 4: Implement Safety Threshold And Query Rewrite

**Files:**
- Modify: `config.py`
- Modify: `retriever.py`
- Modify: `llm.py`
- Modify: `cli.py`

- [ ] Default `SCORE_THRESHOLD` to `0.75`.
- [ ] Add `--score-threshold` and `--no-score-threshold`.
- [ ] Return the no-basis answer when no reliable retrieval evidence remains.
- [ ] Add rule-based legal query rewrite and debug output.
- [ ] Ensure rewritten query is used only for retrieval, never as answer authority.

### Task 5: Add README And Streamlit UI

**Files:**
- Create: `README.md`
- Create: `web_ui.py`
- Modify: `requirements.txt`
- Modify: `cli.py`

- [ ] Document setup, `.env`, local model path, index build, ask, chat, context debug, hybrid retrieval, reranker, thresholds, query rewrite, Web UI, common errors, and legal disclaimer.
- [ ] Add Streamlit UI controls and answer display.
- [ ] Add retrieval table and expandable raw contexts.
- [ ] Add `web` CLI command that launches or instructs how to launch Streamlit.

### Task 6: Verify

**Files:**
- All changed files.

- [ ] Run `python -m pytest -q`.
- [ ] Run `python legal_agent.py --help`.
- [ ] Run `python legal_agent.py ask --help`.
- [ ] Run a retrieval-only smoke test that avoids external LLM calls.
- [ ] Audit all objective requirements against current files and command output.
