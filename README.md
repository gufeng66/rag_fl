# 法律 RAG 问答系统

本项目是一个面向安全生产法律法规的本地 RAG 问答系统。它可以解析本地 `.docx` 法规文档，使用 BGE 中文向量模型生成文本向量，并通过 Chroma 向量库完成持久化存储与检索；在问答阶段，系统会结合检索到的法规条文，通过 DeepSeek 兼容接口生成带依据的回答。

知识库内容由 `falv/` 目录中的法规文件决定。当前示例包含《中华人民共和国安全生产法》和《生产安全事故报告和调查处理条例》。

## 主要功能

- 解析本地 `.docx` 法规文件，并按法条切分入库。
- 使用 BGE 中文向量模型生成法规文本嵌入。
- 使用 Chroma 在本地持久化保存向量库。
- 支持向量检索、关键词检索和混合检索。
- 保留召回来源、召回方式、向量分数、关键词分数和 reranker 分数。
- 支持可选 CrossEncoder reranker 二次排序；模型不可用时自动回退。
- 默认启用检索阈值，避免弱相关结果直接进入问答上下文。
- 支持查询改写，将口语化问题扩展为更适合法律检索的关键词。
- 提供命令行入口，可构建索引、单次提问、交互式问答和启动 Web UI。
- 提供 Streamlit Web UI，便于查看回答、引用法条、召回分数和原始上下文。

## 项目结构

```text
.
├── legal_agent.py              # 兼容入口
├── cli.py                      # 命令行参数和子命令
├── config.py                   # 环境变量、路径和默认配置
├── ingest.py                   # 文档读取、法条解析、索引构建
├── retriever.py                # 向量检索、关键词检索、混合召回、阈值和 reranker
├── llm.py                      # 提示词、查询改写和模型调用
├── schemas.py                  # 公共数据结构
├── web_ui.py                   # Streamlit Web UI
├── falv/                       # 法律法规 docx 文件目录
├── storage/chroma_law/         # Chroma 向量库目录
├── bge-base-zh-v1.5/           # 本地 BGE 中文向量模型
├── tests/                      # pytest 测试
└── 提示词1.md                  # 回答提示词模板
```

## 环境要求

建议使用 Python 3.12。

安装依赖：

```bash
pip install -r requirements.txt
```

如果本地 BGE 模型目录中只有 `pytorch_model.bin`，请确保 `torch>=2.6`。较新的 `transformers` 版本可能会拒绝加载旧版本 PyTorch 权重文件。

## 配置 `.env`

在项目根目录创建 `.env` 文件，并按需填写以下配置：

```env
DEEPSEEK_API_KEY=你的 API Key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-v4-pro

EMBEDDING_MODEL_PATH=./bge-base-zh-v1.5
CHROMA_PERSIST_DIRECTORY=./storage/chroma_law
CHROMA_COLLECTION_NAME=law_articles

RETRIEVAL_MODE=hybrid
SCORE_THRESHOLD=0.75
KEYWORD_THRESHOLD=3.0
ENABLE_QUERY_REWRITE=true
ENABLE_RERANKER=false
RERANKER_MODEL_PATH=
```

其中，`EMBEDDING_MODEL_PATH` 必须指向本地可加载的 BGE 中文向量模型目录。

## 构建索引

将法规 `.docx` 文件放入 `falv/` 目录，然后运行：

```bash
python legal_agent.py build-index
```

该命令会解析法规条文，并写入本地 Chroma 向量库。

## 单次提问

```bash
python legal_agent.py ask "出事故多久上报"
```

如果需要查看检索上下文和调试信息，可以使用：

```bash
python legal_agent.py --show-context --debug-retrieval ask "出事故多久上报"
```

## 交互式问答

```bash
python legal_agent.py chat
```

在交互模式中输入 `exit`、`quit` 或 `退出` 可以结束会话。

## 查看检索上下文

使用 `--show-context` 可以查看最终发送给模型的上下文；使用 `--debug-retrieval` 可以查看查询改写、召回方式、向量分数、关键词分数、reranker 分数和综合分数。

```bash
python legal_agent.py --show-context --debug-retrieval ask "迟报事故有什么处罚"
```

## 检索模式

系统支持三种检索模式：

```bash
python legal_agent.py --retrieval-mode hybrid ask "事故报告时限"
python legal_agent.py --retrieval-mode vector ask "事故报告时限"
python legal_agent.py --retrieval-mode keyword ask "事故报告时限"
```

`hybrid` 表示同时执行向量检索和关键词检索，并在去重后合并候选结果。

## 阈值配置

系统默认启用检索阈值，`SCORE_THRESHOLD` 默认值为 `0.75`。Chroma 的距离分数越小，表示文本越相似。

设置阈值：

```bash
python legal_agent.py --score-threshold 0.7 ask "事故报告时限"
```

关闭阈值，恢复更宽松的召回行为：

```bash
python legal_agent.py --no-score-threshold ask "事故报告时限"
```

如果最终没有可靠候选结果，系统会返回“未找到对应法律依据”。

## 查询改写

查询改写默认开启。例如，“出事故多久上报”会被扩展为“生产安全事故 报告 时限 单位负责人”。改写结果只用于检索，不会作为最终回答依据。

关闭查询改写：

```bash
python legal_agent.py --no-query-rewrite ask "出事故多久上报"
```

## reranker 配置

启用 reranker：

```bash
python legal_agent.py --enable-reranker --reranker-model-path "你的reranker模型路径" ask "事故报告时限"
```

也可以在 `.env` 中配置 `ENABLE_RERANKER=true` 和 `RERANKER_MODEL_PATH`。如果 reranker 模型不可用，系统会自动回退到混合召回排序，并在 `--debug-retrieval` 输出中显示回退原因。

## Web UI

启动本地调试界面：

```bash
python legal_agent.py web
```

也可以直接运行 Streamlit：

```bash
streamlit run web_ui.py --server.headless true --browser.gatherUsageStats false
```

Web UI 支持输入问题、展示模型回答、展示引用法条、查看来源文件、法规名称、章节、条号、召回方式和分数，并可以展开查看原始检索上下文。

## 常见问题

- `未找到向量库`：请先运行 `python legal_agent.py build-index`。
- `未找到本地向量模型`：请检查 `EMBEDDING_MODEL_PATH` 是否指向真实存在的模型目录。
- `缺少环境变量 DEEPSEEK_API_KEY`：请在 `.env` 中配置 API Key。
- `torch>=2.6` 相关错误：请升级 torch，或使用 safetensors 格式的模型权重。
- reranker 加载失败：请确认 `ENABLE_RERANKER=true` 且 `RERANKER_MODEL_PATH` 有效；即使加载失败，问答流程仍会自动回退。
- 提示词乱码：请确认 `提示词1.md` 使用 UTF-8 编码保存。

## 注意事项

本项目只会基于已经入库的本地法规文本进行回答。由于知识库范围有限，当系统检索不到可靠法律依据时，会拒绝回答或提示未找到对应依据。

本系统仅用于法规检索和问答辅助，不能替代正式法律意见、律师意见或监管部门解释。
