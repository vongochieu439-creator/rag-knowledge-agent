"""向量数据库封装 - Chroma 本地持久化"""

import os
from dataclasses import dataclass
import chromadb
from .loaders import Document


@dataclass
class SearchResult:
    """检索结果"""
    content: str
    metadata: dict
    score: float  # 距离值（越小越相似，Chroma 默认用 L2 距离）


class VectorStore:
    """Chroma 向量数据库封装"""

    def __init__(self, persist_dir: str = None, collection_name: str = None):
        self.persist_dir = persist_dir or os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "data", "chroma_db"
        )
        default_collection = self._default_collection_name()
        collection_name = collection_name or os.getenv("CHROMA_COLLECTION", default_collection)
        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},  # 使用余弦相似度
        )

    def _default_collection_name(self) -> str:
        emb_type = os.getenv("EMBEDDING_TYPE", "hashing").strip().lower()
        if emb_type in {"hashing", "tfidf"}:
            dim = os.getenv("HASHING_EMBEDDING_DIM", "512")
            return f"rag_knowledge_hashing_{dim}"
        if emb_type == "openai":
            model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
            safe_model = "".join(ch if ch.isalnum() else "_" for ch in model).strip("_")
            return f"rag_knowledge_{safe_model}"
        return f"rag_knowledge_{emb_type}"

    def add_documents(
        self,
        documents: list[Document],
        embeddings: list[list[float]],
        ids: list[str] = None,
    ):
        """
        将文档及其 embedding 存入向量数据库。

        Args:
            documents: 文档列表
            embeddings: 对应的 embedding 向量列表
            ids: 可选的文档 ID 列表，不传则自动生成
        """
        if not documents:
            return

        if ids is None:
            import hashlib
            ids = []
            for i, doc in enumerate(documents):
                # 用内容 hash + index 生成稳定 ID
                content_hash = hashlib.md5(doc.content.encode()).hexdigest()[:12]
                source = doc.metadata.get("source", "unknown")
                source_id = hashlib.md5(source.encode()).hexdigest()[:8]
                ids.append(f"{source_id}_{doc.metadata.get('chunk_index', i)}_{content_hash}")

        # Chroma 需要将 metadata 中的值转为 str/int/float/bool
        metadatas = []
        for doc in documents:
            meta = {}
            for k, v in doc.metadata.items():
                if isinstance(v, (str, int, float, bool)):
                    meta[k] = v
                else:
                    meta[k] = str(v)
            metadatas.append(meta)

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=[doc.content for doc in documents],
            metadatas=metadatas,
        )

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[SearchResult]:
        """
        相似度检索。

        Args:
            query_embedding: 查询的 embedding 向量
            top_k: 返回最相似的 K 条结果

        Returns:
            SearchResult 列表，按相似度排序
        """
        if self.collection.count() == 0:
            return []

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        search_results = []
        for i in range(len(results["ids"][0])):
            search_results.append(SearchResult(
                content=results["documents"][0][i],
                metadata=results["metadatas"][0][i],
                score=results["distances"][0][i],
            ))

        return search_results

    def delete_collection(self):
        """清空整个集合"""
        self.client.delete_collection(self.collection.name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection.name,
            metadata={"hnsw:space": "cosine"},
        )

    def get_stats(self) -> dict:
        """返回向量库统计信息"""
        return {
            "total_chunks": self.collection.count(),
            "persist_dir": self.persist_dir,
            "collection_name": self.collection.name,
        }
