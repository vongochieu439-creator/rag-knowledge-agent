"""RAG Agent 测试"""

import os
import tempfile
import pytest

# 设置测试用的环境变量（避免调用真实 API）
os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("OPENAI_BASE_URL", "https://api.openai.com/v1")
os.environ.setdefault("MODEL_NAME", "gpt-4o-mini")
os.environ.setdefault("EMBEDDING_MODEL", "text-embedding-3-small")
os.environ.setdefault("EMBEDDING_TYPE", "hashing")

from src.loaders import Document, load_txt, load_markdown
from src.chunker import chunk_documents


# ============================================================
# 文档加载器测试
# ============================================================

class TestLoaders:
    def test_load_txt(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("Hello World\n这是测试内容", encoding="utf-8")
        docs = load_txt(str(f))
        assert len(docs) == 1
        assert "Hello World" in docs[0].content
        assert docs[0].metadata["type"] == "txt"

    def test_load_markdown(self, tmp_path):
        f = tmp_path / "test.md"
        f.write_text("# 标题\n\n段落内容", encoding="utf-8")
        docs = load_markdown(str(f))
        assert len(docs) == 1
        assert "# 标题" in docs[0].content
        assert docs[0].metadata["type"] == "markdown"

    def test_load_txt_empty(self, tmp_path):
        f = tmp_path / "empty.txt"
        f.write_text("", encoding="utf-8")
        docs = load_txt(str(f))
        assert len(docs) == 1
        assert docs[0].content == ""


# ============================================================
# 文档分块器测试
# ============================================================

class TestChunker:
    def test_short_text_no_split(self):
        docs = [Document(content="短文本", metadata={"source": "test.txt"})]
        chunks = chunk_documents(docs, chunk_size=100)
        assert len(chunks) == 1
        assert chunks[0].content == "短文本"
        assert chunks[0].metadata["chunk_index"] == 0

    def test_long_text_split(self):
        text = "。".join([f"这是第{i}句话" for i in range(20)])
        docs = [Document(content=text, metadata={"source": "test.txt"})]
        chunks = chunk_documents(docs, chunk_size=50)
        assert len(chunks) > 1
        # 每个 chunk 都应该有 chunk_index
        for i, chunk in enumerate(chunks):
            assert chunk.metadata["chunk_index"] == i

    def test_metadata_preserved(self):
        docs = [Document(content="测试内容", metadata={"source": "a.pdf", "page": 3})]
        chunks = chunk_documents(docs, chunk_size=100)
        assert chunks[0].metadata["source"] == "a.pdf"
        assert chunks[0].metadata["page"] == 3

    def test_empty_docs(self):
        chunks = chunk_documents([], chunk_size=100)
        assert len(chunks) == 0

    def test_multiple_documents(self):
        docs = [
            Document(content="文档一的内容", metadata={"source": "a.txt"}),
            Document(content="文档二的内容", metadata={"source": "b.txt"}),
        ]
        chunks = chunk_documents(docs, chunk_size=100)
        assert len(chunks) == 2
        assert chunks[0].metadata["source"] == "a.txt"
        assert chunks[1].metadata["source"] == "b.txt"

    def test_separators_priority(self):
        # 应该优先用 \n\n 分割
        text = "段落一的内容更长一些\n\n段落二的内容也更长一些\n\n段落三的内容同样更长"
        docs = [Document(content=text, metadata={})]
        chunks = chunk_documents(docs, chunk_size=15)
        # 每个段落应该成为独立的 chunk
        assert len(chunks) >= 3


# ============================================================
# Document 数据结构测试
# ============================================================

class TestDocument:
    def test_default_metadata(self):
        doc = Document(content="hello")
        assert doc.metadata == {}

    def test_custom_metadata(self):
        doc = Document(content="hello", metadata={"source": "test"})
        assert doc.metadata["source"] == "test"


# ============================================================
# Embedding 测试
# ============================================================

class TestEmbeddingModel:
    def test_hashing_embedding_fixed_dimension(self):
        from src.embeddings import HashingEmbedding

        model = HashingEmbedding(dim=32)
        result = model.embed_texts(["hello", "world"])
        assert len(result) == 2
        assert len(result[0]) == 32
        assert len(result[1]) == 32

    def test_hashing_embedding_deterministic(self):
        from src.embeddings import HashingEmbedding

        model = HashingEmbedding(dim=32)
        assert model.embed_query("test query") == model.embed_query("test query")

    def test_create_embedding_model_default(self):
        from src.embeddings import HashingEmbedding, create_embedding_model

        model = create_embedding_model()
        assert isinstance(model, HashingEmbedding)


@pytest.mark.skip(reason="需要真实 API Key + Chroma")
class TestVectorStore:
    def test_add_and_search(self):
        from src.vectorstore import VectorStore
        import hashlib

        # 使用临时目录
        vs = VectorStore(collection_name="test_collection")
        docs = [Document(content="hello world", metadata={"source": "test.txt"})]
        embeddings = [[0.1] * 1536]
        vs.add_documents(docs, embeddings)

        results = vs.search([0.1] * 1536, top_k=1)
        assert len(results) >= 1

        vs.delete_collection()
