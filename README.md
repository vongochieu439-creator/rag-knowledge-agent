# RAG Knowledge Base Agent

一个适合学习和面试讲解的 RAG 知识库问答项目，覆盖文档加载、文本分块、向量化、Chroma 检索、LLM 生成和 Web UI 上传问答。

## Features

- 支持 TXT、Markdown、PDF、网页 URL 导入
- 手写递归字符分块器，便于理解 LangChain `RecursiveCharacterTextSplitter` 的核心思路
- 默认使用本地 `hashing` embedding，不依赖外部 embedding API
- 可切换 OpenAI-compatible embeddings 或本地 sentence-transformers
- Chroma 本地持久化向量库
- CLI 和 Web UI 两种使用方式
- 单元测试覆盖加载器、分块器和本地 embedding

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

默认 `EMBEDDING_TYPE=hashing`，导入和检索不需要联网。聊天生成需要在 `.env` 中配置 `OPENAI_API_KEY`、`OPENAI_BASE_URL` 和 `MODEL_NAME`。

## CLI Usage

```powershell
python main.py --ingest data\documents
python main.py --ingest-url https://example.com
python main.py --search "Python 有哪些特点？"
python main.py --stats
python main.py --clear
python main.py
```

## Web UI

```powershell
python main.py --web
```

然后打开：

```text
http://127.0.0.1:7861
```

Web UI 支持上传文档、导入 URL、查看知识库统计、清空知识库和聊天问答。

## Embedding Options

`.env` 中的 `EMBEDDING_TYPE` 支持：

- `hashing`: 默认，本地离线、固定维度、无需训练，适合演示和测试
- `openai`: 调用 OpenAI-compatible embeddings API
- `local`: 使用 sentence-transformers，本地语义向量，首次运行可能下载模型

如果你的 API 服务商不支持 `/embeddings`，请保持 `EMBEDDING_TYPE=hashing` 或使用 `local`。

## Tests

```powershell
python -m pytest -v
```

## Project Structure

```text
rag-agent/
├── main.py
├── web_app.py
├── src/
│   ├── agent.py
│   ├── chunker.py
│   ├── embeddings.py
│   ├── loaders.py
│   └── vectorstore.py
├── web/
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── tests/
└── data/
```

## Security Notes

- 不要提交 `.env`
- 不要提交 `data/chroma_db/`
- 如果 API key 曾经暴露在聊天记录或仓库里，请在服务商后台立即轮换
