"""Embedding providers for the RAG demo.

The default provider is a local hashing vectorizer. It is intentionally simple,
offline, fixed-dimension, and stateless, which makes it reliable for learning,
tests, and demos even when the configured API provider has no embeddings route.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections import Counter
from typing import Optional, Protocol


class EmbeddingProvider(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, query: str) -> list[float]:
        ...


class OpenAIEmbedding:
    """OpenAI-compatible Embedding API."""

    def __init__(self, api_key: Optional[str], base_url: Optional[str], model: str, batch_size: int = 100):
        if not api_key:
            raise ValueError("EMBEDDING_TYPE=openai 时必须配置 OPENAI_API_KEY")
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.batch_size = batch_size

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            response = self.client.embeddings.create(model=self.model, input=batch)
            sorted_data = sorted(response.data, key=lambda item: item.index)
            all_embeddings.extend([item.embedding for item in sorted_data])
        return all_embeddings

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]


class LocalEmbedding:
    """Local sentence-transformers embedding model."""

    def __init__(self, model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        embeddings = self.model.encode(texts, show_progress_bar=False)
        return [embedding.tolist() for embedding in embeddings]

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]


class HashingEmbedding:
    """Small offline embedding based on feature hashing.

    This is not as semantically strong as a real embedding model, but it is
    deterministic, requires no fitting step, and always returns the same
    dimension. Those properties are important for persisted Chroma collections.
    """

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]", text.lower())

    def _hash_index(self, token: str) -> int:
        digest = hashlib.md5(token.encode("utf-8")).hexdigest()
        return int(digest, 16) % self.dim

    def _text_to_vector(self, text: str) -> list[float]:
        counts = Counter(self._tokenize(text))
        vec = [0.0] * self.dim

        for token, count in counts.items():
            idx = self._hash_index(token)
            vec[idx] += 1.0 + math.log(count)

        norm = math.sqrt(sum(value * value for value in vec))
        if norm:
            vec = [value / norm for value in vec]
        return vec

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._text_to_vector(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._text_to_vector(query)


# Backwards-compatible alias for tests or older imports.
TFIDFEmbedding = HashingEmbedding


def create_embedding_model() -> EmbeddingProvider:
    """Create an embedding provider from environment variables.

    EMBEDDING_TYPE choices:
    - hashing: local, offline default
    - tfidf: alias of hashing, kept for compatibility with the first draft
    - openai: OpenAI-compatible embeddings API
    - local: sentence-transformers model
    """
    emb_type = os.getenv("EMBEDDING_TYPE", "hashing").strip().lower()

    if emb_type == "openai":
        return OpenAIEmbedding(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL"),
            model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
        )
    if emb_type == "local":
        return LocalEmbedding(
            model_name=os.getenv("LOCAL_EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
        )
    if emb_type in {"hashing", "tfidf"}:
        return HashingEmbedding(dim=int(os.getenv("HASHING_EMBEDDING_DIM", "512")))

    raise ValueError(f"不支持的 EMBEDDING_TYPE: {emb_type}")
