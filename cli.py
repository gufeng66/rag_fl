from __future__ import annotations

import argparse
import subprocess
import sys

from config import default_runtime_config, load_env_file
from ingest import build_index, format_context
from llm import ask_question_result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DeepSeek 版命令行法律 RAG 助手")
    parser.add_argument("--k", type=int, default=5, help="最终返回给模型的法条数量，默认 5")
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=None,
        help="Chroma 距离阈值；分数越小越相似，默认读取 SCORE_THRESHOLD 或使用 0.75",
    )
    parser.add_argument("--no-score-threshold", action="store_true", help="关闭检索阈值，恢复旧版宽松行为")
    parser.add_argument(
        "--retrieval-mode",
        choices=["vector", "keyword", "hybrid"],
        default=None,
        help="检索模式：vector、keyword 或 hybrid，默认 hybrid",
    )
    parser.add_argument("--no-query-rewrite", action="store_true", help="关闭查询改写")
    parser.add_argument("--enable-reranker", action="store_true", help="启用 reranker；不可用时自动回退")
    parser.add_argument("--reranker-model-path", default=None, help="reranker 模型路径；也可通过 RERANKER_MODEL_PATH 配置")
    parser.add_argument("--show-context", action="store_true", help="输出发送给模型的检索上下文")
    parser.add_argument("--debug-retrieval", action="store_true", help="输出查询改写、召回方式和分数")

    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("build-index", help="解析 falv/*.docx 并创建本地 Chroma 向量库")

    ask_parser = subparsers.add_parser("ask", help="提出一个法律问题")
    ask_parser.add_argument("question", help="用户问题")

    subparsers.add_parser("chat", help="进入交互式问答循环")
    subparsers.add_parser("web", help="启动 Streamlit Web UI")

    args_list = argv if argv is not None else sys.argv[1:]
    if not args_list:
        args_list = ["chat"]
    return parser.parse_args(args_list)


def build_config(args: argparse.Namespace):
    return default_runtime_config(
        k=args.k,
        score_threshold=args.score_threshold,
        no_score_threshold=args.no_score_threshold,
        retrieval_mode=args.retrieval_mode,
        enable_query_rewrite=False if args.no_query_rewrite else None,
        enable_reranker=True if args.enable_reranker else None,
        reranker_model_path=args.reranker_model_path,
        show_context=args.show_context,
        debug_retrieval=args.debug_retrieval,
    )


def print_retrieval_debug(result) -> None:
    retrieval = result.retrieval
    print("## 检索调试\n")
    print(f"- 原始问题：{retrieval.query}")
    print(f"- 检索查询：{retrieval.rewritten_query}")
    print(f"- 检索模式：{retrieval.retrieval_mode}")
    print(f"- 阈值：{retrieval.score_threshold if retrieval.threshold_enabled else '关闭'}")
    print(f"- reranker：{'启用' if retrieval.reranker_enabled else '关闭'}")
    if retrieval.reranker_error:
        print(f"- reranker 回退原因：{retrieval.reranker_error}")
    for index, candidate in enumerate(retrieval.candidates, start=1):
        metadata = candidate.metadata
        print(
            f"{index}. {metadata.get('law_name', '')} {metadata.get('chapter', '')} "
            f"{metadata.get('article', '')} | methods={','.join(sorted(candidate.recall_methods))} "
            f"| vector={candidate.vector_score} | keyword={candidate.keyword_score} "
            f"| reranker={candidate.reranker_score} | combined={candidate.combined_score}"
        )
    print()


def run_ask(question: str, args: argparse.Namespace) -> None:
    result = ask_question_result(question, config=build_config(args))
    if args.debug_retrieval:
        print_retrieval_debug(result)
    if args.show_context and result.retrieval.candidates:
        print("## 检索上下文\n")
        print(format_context(candidate.document for candidate in result.retrieval.candidates))
        print("\n## 模型回答\n")
    print(result.answer)


def run_chat(args: argparse.Namespace) -> None:
    print("进入法律问答模式。输入 exit / quit / 退出 结束。")
    while True:
        try:
            question = input("\n问题> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return

        if question.lower() in {"exit", "quit"} or question == "退出":
            return
        if not question:
            continue

        try:
            run_ask(question, args)
        except RuntimeError as exc:
            print(f"错误：{exc}", file=sys.stderr)


def run_web() -> None:
    command = [sys.executable, "-m", "streamlit", "run", "web_ui.py", "--server.headless", "true", "--browser.gatherUsageStats", "false"]
    print("启动 Web UI: http://localhost:8501")
    subprocess.run(command, check=False)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        load_env_file()
        if args.command == "build-index":
            build_index()
        elif args.command == "ask":
            run_ask(args.question, args)
        elif args.command == "chat":
            run_chat(args)
        elif args.command == "web":
            run_web()
    except RuntimeError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    return 0




