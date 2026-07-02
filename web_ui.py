from __future__ import annotations

import streamlit as st

from config import default_runtime_config, get_env, load_env_file
from ingest import format_context
from llm import ask_question_result


def candidate_rows(result):
    rows = []
    for index, candidate in enumerate(result.retrieval.candidates, start=1):
        metadata = candidate.metadata
        rows.append(
            {
                "序号": index,
                "来源文件": metadata.get("source_file", ""),
                "法规名称": metadata.get("law_name", ""),
                "章节": metadata.get("chapter", ""),
                "条号": metadata.get("article", ""),
                "召回方式": ", ".join(sorted(candidate.recall_methods)),
                "向量分数": candidate.vector_score,
                "关键词分数": candidate.keyword_score,
                "reranker 分数": candidate.reranker_score,
                "综合分数": candidate.combined_score,
            }
        )
    return rows


def main() -> None:
    st.set_page_config(page_title="法律 RAG 调试台", layout="wide")
    load_env_file()

    st.title("法律 RAG 调试台")

    with st.sidebar:
        st.subheader("检索配置")
        k = st.number_input("Top K", min_value=1, max_value=20, value=5, step=1)
        retrieval_mode = st.selectbox("检索模式", ["hybrid", "vector", "keyword"], index=0)
        threshold_enabled = st.toggle("启用阈值", value=True)
        threshold = st.number_input("向量距离阈值", min_value=0.0, max_value=2.0, value=0.75, step=0.05)
        keyword_threshold = st.number_input("关键词阈值", min_value=0.0, max_value=20.0, value=3.0, step=0.5)
        enable_query_rewrite = st.toggle("启用查询改写", value=True)
        enable_reranker = st.toggle("启用 reranker", value=False)
        reranker_model_path = st.text_input("reranker 模型路径", value=get_env("RERANKER_MODEL_PATH", ""), disabled=not enable_reranker, help="本地 CrossEncoder 模型目录或 HuggingFace 模型名")

    question = st.text_area("问题", value="出事故多久上报", height=110)
    submitted = st.button("提问", type="primary")

    if not submitted:
        return
    if not question.strip():
        st.warning("请输入问题。")
        return

    config = default_runtime_config(
        k=int(k),
        score_threshold=float(threshold),
        no_score_threshold=not threshold_enabled,
        retrieval_mode=retrieval_mode,
        enable_query_rewrite=enable_query_rewrite,
        enable_reranker=enable_reranker,
        reranker_model_path=reranker_model_path.strip(),
        debug_retrieval=True,
    )
    config.keyword_threshold = float(keyword_threshold)

    try:
        result = ask_question_result(question.strip(), config=config)
    except RuntimeError as exc:
        st.error(str(exc))
        return

    st.subheader("模型回答")
    st.markdown(result.answer)

    retrieval = result.retrieval
    if retrieval.reranker_error:
        st.warning(f"reranker 未执行：{retrieval.reranker_error}")

    st.subheader("检索状态")
    st.write(
        {
            "原始问题": retrieval.query,
            "检索查询": retrieval.rewritten_query,
            "检索模式": retrieval.retrieval_mode,
            "阈值": retrieval.score_threshold if retrieval.threshold_enabled else "关闭",
            "reranker": "启用" if retrieval.reranker_enabled else "关闭",
            "reranker 回退原因": retrieval.reranker_error or "",
        }
    )

    st.subheader("引用法条")
    rows = candidate_rows(result)
    if rows:
        st.dataframe(rows, use_container_width=True, hide_index=True)
    else:
        st.info("未找到可用法律依据。")

    st.subheader("原始检索上下文")
    for index, candidate in enumerate(retrieval.candidates, start=1):
        metadata = candidate.metadata
        label = f"{index}. {metadata.get('law_name', '')} {metadata.get('article', '')}"
        with st.expander(label):
            st.text(candidate.page_content)

    if retrieval.candidates:
        with st.expander("发送给模型的完整上下文"):
            st.text(format_context(candidate.document for candidate in retrieval.candidates))


if __name__ == "__main__":
    main()


