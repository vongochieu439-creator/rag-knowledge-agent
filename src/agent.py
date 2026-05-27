"""RAG Agent - 整合文档加载、分块、Embedding、向量检索和 LLM 生成"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from openai import OpenAI
from dotenv import load_dotenv

from .loaders import load_file, load_url, load_directory, Document
from .chunker import chunk_documents
from .embeddings import create_embedding_model
from .vectorstore import VectorStore

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=True)

# System Prompt
SYSTEM_PROMPT = """你是一个知识库问答助手。你的任务是根据提供的参考资料回答用户问题。

规则：
1. 只根据参考资料中的内容回答，不要编造信息
2. 如果参考资料中没有相关内容，明确告知用户"知识库中未找到相关信息"
3. 回答要准确、简洁、有条理
4. 在回答末尾标注信息来源（文件名/URL）
5. 如果多条参考资料内容有冲突，指出差异"""

# 用于构建上下文的 Prompt 模板
CONTEXT_TEMPLATE = """参考资料：
{context}

用户问题：{question}

请根据参考资料回答上述问题。"""

MAX_TOOL_ROUNDS = 5


@dataclass
class Message:
    role: str
    content: str


class RAGAgent:
    """RAG 知识库问答 Agent"""

    def __init__(
        self,
        api_key: str = None,
        base_url: str = None,
        model: str = None,
    ):
        self._api_key = api_key or os.getenv("OPENAI_API_KEY")
        self._base_url = base_url or os.getenv("OPENAI_BASE_URL")
        self._llm: Optional[OpenAI] = None
        self.model = model or os.getenv("MODEL_NAME", "mimo-v2.5-pro")
        self.embedding = create_embedding_model()
        self.vectorstore = VectorStore()

        # 对话历史（简单列表，不用复杂 Memory）
        self.history: list[Message] = []

    @property
    def llm(self) -> OpenAI:
        """Lazy-load the chat client so ingest/search can run without an API key."""
        if self._llm is None:
            if not self._api_key:
                raise ValueError("未配置 OPENAI_API_KEY，无法调用聊天模型。")
            self._llm = OpenAI(api_key=self._api_key, base_url=self._base_url)
        return self._llm

    def ingest(self, path: str) -> str:
        """
        导入文档到知识库。

        Args:
            path: 文件路径或目录路径

        Returns:
            导入结果摘要
        """
        if os.path.isdir(path):
            documents = load_directory(path)
        else:
            documents = load_file(path)

        if not documents:
            return "未找到可加载的文档内容。"

        # 分块
        chunks = chunk_documents(documents)
        if not chunks:
            return "文档分块后无有效内容。"

        # 生成 embedding
        texts = [c.content for c in chunks]
        embeddings = self.embedding.embed_texts(texts)

        # 存入向量库
        self.vectorstore.add_documents(chunks, embeddings)

        return (
            f"导入完成：\n"
            f"  - 源文档: {len(documents)} 个\n"
            f"  - 分块数: {len(chunks)} 个\n"
            f"  - 来源: {documents[0].metadata.get('source', '未知')}"
        )

    def ingest_url(self, url: str) -> str:
        """导入网页到知识库"""
        documents = load_url(url)
        if not documents:
            return "网页内容为空。"

        chunks = chunk_documents(documents)
        if not chunks:
            return "网页内容分块后无有效内容。"

        texts = [c.content for c in chunks]
        embeddings = self.embedding.embed_texts(texts)
        self.vectorstore.add_documents(chunks, embeddings)

        return (
            f"网页导入完成：\n"
            f"  - URL: {url}\n"
            f"  - 分块数: {len(chunks)} 个"
        )

    def search_only(self, query: str, top_k: int = 5) -> list[dict]:
        """
        仅检索，不生成回答（调试用）。

        Returns:
            检索结果列表，包含 content、metadata、score
        """
        query_vec = self.embedding.embed_query(query)
        results = self.vectorstore.search(query_vec, top_k=top_k)
        return [
            {
                "content": r.content[:200] + "..." if len(r.content) > 200 else r.content,
                "metadata": r.metadata,
                "score": round(r.score, 4),
            }
            for r in results
        ]

    def chat(self, user_input: str, top_k: int = 5) -> str:
        """
        RAG 问答：检索相关文档 -> 构建上下文 -> LLM 生成回答。

        Args:
            user_input: 用户问题
            top_k: 检索的文档数量

        Returns:
            LLM 生成的回答
        """
        # 1. 检索相关文档
        query_vec = self.embedding.embed_query(user_input)
        results = self.vectorstore.search(query_vec, top_k=top_k)

        # 2. 构建上下文
        if results:
            context_parts = []
            for i, r in enumerate(results, 1):
                source = r.metadata.get("source", "未知")
                page = r.metadata.get("page", "")
                page_info = f" (第{page}页)" if page else ""
                context_parts.append(
                    f"[参考{i}] 来源: {source}{page_info}\n{r.content}"
                )
            context = "\n\n".join(context_parts)
            prompt = CONTEXT_TEMPLATE.format(context=context, question=user_input)
        else:
            # 没有检索到文档，直接用 LLM 回答
            prompt = user_input

        # 3. 调用 LLM
        self.history.append(Message(role="user", content=user_input))

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        # 加入历史对话
        for msg in self.history[-10:]:  # 最近 5 轮
            messages.append({"role": msg.role, "content": msg.content})
        # 替换最后一条 user message 为带上下文的版本
        messages[-1] = {"role": "user", "content": prompt}

        response = self.llm.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.3,  # RAG 场景用低温度，更忠实于检索内容
        )
        answer = response.choices[0].message.content

        self.history.append(Message(role="assistant", content=answer))
        return answer

    def reset(self):
        """清空对话历史"""
        self.history.clear()

    def get_stats(self) -> dict:
        """获取知识库统计信息"""
        return self.vectorstore.get_stats()
