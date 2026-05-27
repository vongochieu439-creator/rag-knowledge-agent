"""文档分块器 - 手写递归字符分割（参考 LangChain RecursiveCharacterTextSplitter 思路）"""

from .loaders import Document


# 默认分隔符优先级：段落 -> 换行 -> 句子 -> 单词 -> 字符
DEFAULT_SEPARATORS = ["\n\n", "\n", "。", "！", "？", ". ", " ", ""]


def _split_text(text: str, separators: list[str], chunk_size: int) -> list[str]:
    """用分隔符递归分割文本"""
    final_chunks = []

    # 选择合适的分隔符
    separator = separators[-1]  # 默认用最后一个（空字符串，即逐字符）
    for sep in separators:
        if sep == "":
            separator = sep
            break
        if sep in text:
            separator = sep
            break

    # 按分隔符切分
    if separator == "":
        splits = list(text)  # 逐字符
    else:
        splits = text.split(separator)

    # 合并小块
    current_chunk = []
    current_length = 0

    for piece in splits:
        piece_len = len(piece)

        # 如果单个 piece 就超过 chunk_size，递归处理
        if piece_len > chunk_size:
            if current_chunk:
                merged = separator.join(current_chunk)
                if merged.strip():
                    final_chunks.append(merged)
                current_chunk = []
                current_length = 0
            # 用更小的分隔符继续切
            sub_separators = separators[separators.index(separator) + 1:]
            if sub_separators:
                sub_chunks = _split_text(piece, sub_separators, chunk_size)
                final_chunks.extend(sub_chunks)
            else:
                final_chunks.append(piece)
            continue

        # 尝试加入当前块
        if current_length + piece_len + (len(separator) if current_chunk else 0) > chunk_size:
            if current_chunk:
                merged = separator.join(current_chunk)
                if merged.strip():
                    final_chunks.append(merged)
                # 保留 overlap：从末尾开始保留
                overlap_chunks = []
                overlap_len = 0
                for prev_piece in reversed(current_chunk):
                    if overlap_len + len(prev_piece) > chunk_size * 0.2:  # ~20% overlap
                        break
                    overlap_chunks.insert(0, prev_piece)
                    overlap_len += len(prev_piece) + len(separator)
                current_chunk = overlap_chunks
                current_length = overlap_len
        current_chunk.append(piece)
        current_length += piece_len + (len(separator) if len(current_chunk) > 1 else 0)

    # 最后一块
    if current_chunk:
        merged = separator.join(current_chunk)
        if merged.strip():
            final_chunks.append(merged)

    return final_chunks


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    separators: list[str] = None,
) -> list[Document]:
    """
    将文档列表分块。

    Args:
        documents: 原始文档列表
        chunk_size: 每块最大字符数
        chunk_overlap: 重叠字符数（通过分块时保留尾部实现近似重叠）
        separators: 分隔符优先级列表

    Returns:
        分块后的 Document 列表，metadata 中包含 chunk_index
    """
    if separators is None:
        separators = DEFAULT_SEPARATORS

    all_chunks = []
    for doc in documents:
        if not doc.content.strip():
            continue

        text_chunks = _split_text(doc.content, separators, chunk_size)

        for i, chunk_text in enumerate(text_chunks):
            # 继承原始 metadata，添加 chunk 信息
            meta = {**doc.metadata, "chunk_index": i, "total_chunks": len(text_chunks)}
            all_chunks.append(Document(content=chunk_text, metadata=meta))

    return all_chunks
