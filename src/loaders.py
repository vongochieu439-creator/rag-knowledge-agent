"""文档加载器 - 支持 TXT / PDF / Markdown / URL 四种格式"""

from dataclasses import dataclass, field
from pathlib import Path
import os
import warnings


@dataclass
class Document:
    """统一的文档数据结构"""
    content: str
    metadata: dict = field(default_factory=dict)


def load_txt(file_path: str) -> list[Document]:
    """加载纯文本文件"""
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()
    return [Document(
        content=content,
        metadata={"source": file_path, "type": "txt"}
    )]


def load_markdown(file_path: str) -> list[Document]:
    """加载 Markdown 文件"""
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()
    return [Document(
        content=content,
        metadata={"source": file_path, "type": "markdown"}
    )]


def load_pdf(file_path: str) -> list[Document]:
    """加载 PDF 文件，按页返回"""
    from PyPDF2 import PdfReader

    reader = PdfReader(file_path)
    documents = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and text.strip():
            documents.append(Document(
                content=text.strip(),
                metadata={"source": file_path, "type": "pdf", "page": i + 1}
            ))
    return documents


def load_url(url: str) -> list[Document]:
    """加载网页内容"""
    import requests
    from bs4 import BeautifulSoup

    resp = requests.get(url, timeout=30, headers={
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    })
    resp.raise_for_status()
    resp.encoding = resp.apparent_encoding

    soup = BeautifulSoup(resp.text, "html.parser")

    # 移除 script 和 style 标签
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    # 提取正文
    text = soup.get_text(separator="\n", strip=True)
    # 去除多余空行
    lines = [line for line in text.splitlines() if line.strip()]
    content = "\n".join(lines)

    return [Document(
        content=content,
        metadata={"source": url, "type": "url", "title": soup.title.string if soup.title else ""}
    )]


# 格式 -> 加载函数的映射
_LOADER_MAP = {
    ".txt": load_txt,
    ".md": load_markdown,
    ".markdown": load_markdown,
    ".pdf": load_pdf,
}


def load_file(file_path: str) -> list[Document]:
    """根据文件扩展名自动选择加载器"""
    ext = Path(file_path).suffix.lower()
    loader = _LOADER_MAP.get(ext)
    if not loader:
        raise ValueError(f"不支持的文件格式: {ext}，支持: {', '.join(_LOADER_MAP.keys())}")
    return loader(file_path)


def load_directory(dir_path: str) -> list[Document]:
    """递归加载目录下所有支持的文件"""
    documents = []
    for root, _, files in os.walk(dir_path):
        for fname in files:
            ext = Path(fname).suffix.lower()
            if ext in _LOADER_MAP:
                fpath = os.path.join(root, fname)
                try:
                    docs = load_file(fpath)
                    documents.extend(docs)
                except Exception as e:
                    warnings.warn(f"加载失败 {fpath}: {e}", RuntimeWarning)
    return documents
