from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

from config import DEFAULT_LAW_DIR, build_embeddings, chroma_collection_name, vector_store_path
from schemas import LawArticle


ARTICLE_RE = re.compile(r"^第[一二三四五六七八九十百零〇]+条(?:\s|　|$)")
CHAPTER_RE = re.compile(r"^第[一二三四五六七八九十百零〇]+章(?:\s|　|$)")
SECTION_RE = re.compile(r"^第[一二三四五六七八九十百零〇]+节(?:\s|　|$)")
CHAPTER_NUMBER_RE = re.compile(r"^(第[一二三四五六七八九十百零〇]+章)")


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\u3000", " ")).strip()


def read_docx_paragraphs(path: Path) -> list[str]:
    try:
        from docx import Document as DocxDocument
    except ImportError as exc:
        raise RuntimeError("缺少依赖 python-docx，请先安装 requirements.txt 中的 Python 库。") from exc

    document = DocxDocument(str(path))
    return [normalized for paragraph in document.paragraphs if (normalized := normalize_text(paragraph.text))]


def parse_law_paragraphs(paragraphs: list[str], *, source_file: str) -> list[LawArticle]:
    if not paragraphs:
        return []

    law_name = paragraphs[0]
    current_chapter = ""
    current_article = ""
    current_parts: list[str] = []
    articles: list[LawArticle] = []

    def flush_current() -> None:
        nonlocal current_article, current_parts
        if not current_article or not current_parts:
            return
        articles.append(
            LawArticle(
                source_file=source_file,
                law_name=law_name,
                chapter=current_chapter,
                article=current_article,
                text="\n".join(current_parts).strip(),
            )
        )
        current_article = ""
        current_parts = []

    for raw_text in paragraphs[1:]:
        text = raw_text.strip()
        if not text or text in {"目 录", "目录"}:
            continue

        if CHAPTER_RE.match(text):
            flush_current()
            current_chapter = text
            continue

        if SECTION_RE.match(text):
            flush_current()
            continue

        if ARTICLE_RE.match(text):
            flush_current()
            current_article = text.split(" ", 1)[0]
            current_parts = [text]
            continue

        if current_article:
            current_parts.append(text)

    flush_current()
    return articles


def parse_law_docx(path: Path) -> list[LawArticle]:
    return parse_law_paragraphs(read_docx_paragraphs(path), source_file=path.name)


def format_source(law_name: str, chapter: str, article: str) -> str:
    if chapter:
        chapter_number = CHAPTER_NUMBER_RE.match(chapter)
        chapter_label = chapter_number.group(1) if chapter_number else chapter
        return f"【《{law_name}》{chapter_label} {article}】"
    return f"【《{law_name}》{article}】"


def article_to_document(article: LawArticle):
    try:
        from langchain_core.documents import Document
    except ImportError as exc:
        raise RuntimeError("缺少依赖 langchain，请先安装 requirements.txt 中的 Python 库。") from exc

    source = format_source(article.law_name, article.chapter, article.article)
    return Document(
        page_content=f"{source}\n{article.text}",
        metadata={
            "source_file": article.source_file,
            "law_name": article.law_name,
            "chapter": article.chapter,
            "article": article.article,
        },
    )


def format_context(documents: Iterable) -> str:
    chunks: list[str] = []
    for document in documents:
        metadata = getattr(document, "metadata", {}) or {}
        source = format_source(
            metadata.get("law_name", ""),
            metadata.get("chapter", ""),
            metadata.get("article", ""),
        )
        text = str(getattr(document, "page_content", "")).strip()
        chunks.append(text if text.startswith(source) else f"{source}\n{text}")
    return "\n\n---\n\n".join(chunks).strip()


def build_index(law_dir: Path = DEFAULT_LAW_DIR) -> None:
    try:
        import chromadb
        from langchain_chroma import Chroma
    except ImportError as exc:
        raise RuntimeError("缺少依赖 langchain-chroma 和 chromadb，请先安装 requirements.txt 中的 Python 库。") from exc

    docx_files = sorted(law_dir.glob("*.docx"))
    if not docx_files:
        raise RuntimeError(f"未在 {law_dir} 找到 .docx 法规文件。")

    articles: list[LawArticle] = []
    for docx_file in docx_files:
        parsed = parse_law_docx(docx_file)
        print(f"解析 {docx_file.name}: {len(parsed)} 条")
        articles.extend(parsed)

    if not articles:
        raise RuntimeError("未解析到任何法条，未创建向量库。")

    documents = [article_to_document(article) for article in articles]
    output_path = vector_store_path()
    output_path.mkdir(parents=True, exist_ok=True)

    collection_name = chroma_collection_name()
    client = chromadb.PersistentClient(path=str(output_path))
    collection_names = {getattr(collection, "name", collection) for collection in client.list_collections()}
    if collection_name in collection_names:
        client.delete_collection(collection_name)

    store = Chroma(
        client=client,
        collection_name=collection_name,
        embedding_function=build_embeddings(),
    )
    ids = [f"{document.metadata['source_file']}:{document.metadata['article']}" for document in documents]
    store.add_documents(documents=documents, ids=ids)

    print(f"已写入 Chroma 向量库：{output_path}")
    print(f"集合名称：{collection_name}")
    print(f"共入库法条：{len(documents)}")
