"""RAG 知识库问答 Agent - Web 服务"""

import json
import os
import tempfile
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse
from dotenv import load_dotenv

from src.agent import RAGAgent

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=True)

# 全局 Agent 实例
agent: RAGAgent = None


class RAGWebHandler(BaseHTTPRequestHandler):
    """HTTP 请求处理器"""

    def do_GET(self):
        try:
            self._do_GET()
        except Exception as e:
            self._json_response({"error": f"服务器错误: {e}"}, 500)

    def _do_GET(self):
        parsed = urlparse(self.path)

        if parsed.path == "/" or parsed.path == "/index.html":
            self._serve_file("web/index.html", "text/html")
        elif parsed.path == "/styles.css":
            self._serve_file("web/styles.css", "text/css")
        elif parsed.path == "/app.js":
            self._serve_file("web/app.js", "application/javascript")
        elif parsed.path == "/api/stats":
            self._json_response(agent.get_stats())
        else:
            self._json_response({"error": "Not Found"}, 404)

    def do_POST(self):
        try:
            self._do_POST()
        except Exception as e:
            self._json_response({"error": f"服务器错误: {e}"}, 500)

    def _do_POST(self):
        parsed = urlparse(self.path)

        if parsed.path == "/api/chat":
            self._handle_chat()
        elif parsed.path == "/api/ingest":
            self._handle_ingest()
        elif parsed.path == "/api/ingest-url":
            self._handle_ingest_url()
        elif parsed.path == "/api/search":
            self._handle_search()
        elif parsed.path == "/api/reset":
            agent.reset()
            self._json_response({"status": "ok", "message": "对话历史已清空"})
        elif parsed.path == "/api/clear":
            agent.vectorstore.delete_collection()
            self._json_response({"status": "ok", "message": "知识库已清空"})
        else:
            self._json_response({"error": "Not Found"}, 404)

    def _handle_chat(self):
        body = self._read_body()
        query = body.get("query", "").strip()
        if not query:
            self._json_response({"error": "query 不能为空"}, 400)
            return
        answer = agent.chat(query, top_k=body.get("top_k", 5))
        self._json_response({"answer": answer})

    def _handle_ingest(self):
        """处理文件上传导入"""
        content_type = self.headers.get("Content-Type", "")

        if "multipart/form-data" in content_type:
            # 解析 multipart 表单
            boundary = content_type.split("boundary=")[1].encode()
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)
            files = self._parse_multipart(body, boundary)

            if not files:
                self._json_response({"error": "未上传文件"}, 400)
                return

            results = []
            for filename, file_data in files:
                # 保存到临时文件
                ext = os.path.splitext(filename)[1].lower()
                if ext not in (".txt", ".md", ".markdown", ".pdf"):
                    results.append(f"跳过不支持的文件: {filename}")
                    continue

                with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                    tmp.write(file_data)
                    tmp_path = tmp.name

                try:
                    result = agent.ingest(tmp_path)
                    results.append(f"[{filename}] {result}")
                except Exception as e:
                    results.append(f"[{filename}] 导入失败: {e}")
                finally:
                    os.unlink(tmp_path)

            self._json_response({"status": "ok", "results": results})
        else:
            self._json_response({"error": "请使用 multipart/form-data 上传文件"}, 400)

    def _handle_ingest_url(self):
        body = self._read_body()
        url = body.get("url", "").strip()
        if not url:
            self._json_response({"error": "url 不能为空"}, 400)
            return
        try:
            result = agent.ingest_url(url)
            self._json_response({"status": "ok", "result": result})
        except Exception as e:
            self._json_response({"error": str(e)}, 500)

    def _handle_search(self):
        body = self._read_body()
        query = body.get("query", "").strip()
        if not query:
            self._json_response({"error": "query 不能为空"}, 400)
            return
        results = agent.search_only(query, top_k=body.get("top_k", 5))
        self._json_response({"results": results})

    def _parse_multipart(self, body: bytes, boundary: bytes) -> list[tuple[str, bytes]]:
        """简单的 multipart 解析"""
        files = []
        parts = body.split(b"--" + boundary)
        for part in parts:
            if b"Content-Disposition" not in part:
                continue
            header_end = part.find(b"\r\n\r\n")
            if header_end == -1:
                continue
            header = part[:header_end].decode("utf-8", errors="replace")
            file_data = part[header_end + 4:]
            # 去掉末尾的 \r\n
            if file_data.endswith(b"\r\n"):
                file_data = file_data[:-2]

            if 'name="file"' in header:
                # 提取文件名
                fname_start = header.find('filename="')
                if fname_start != -1:
                    fname_start += len('filename="')
                    fname_end = header.find('"', fname_start)
                    filename = header[fname_start:fname_end]
                    files.append((filename, file_data))
        return files

    def _read_body(self) -> dict:
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length)
        return json.loads(body)

    def _json_response(self, data: dict, status: int = 200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))

    def _serve_file(self, path: str, content_type: str):
        file_path = os.path.join(os.path.dirname(__file__), path)
        if not os.path.exists(file_path):
            self.send_error(404)
            return
        with open(file_path, "rb") as f:
            content = f.read()
        self.send_response(200)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, format, *args):
        # 简化日志
        pass


def start_web_server(rag_agent: RAGAgent, host: str = "127.0.0.1", port: int = 7861):
    """启动 Web 服务"""
    global agent
    agent = rag_agent

    try:
        server = HTTPServer((host, port), RAGWebHandler)
    except OSError as e:
        raise RuntimeError(f"无法启动 Web 服务，端口 {port} 可能已被占用: {e}") from e

    print(f"RAG Agent Web UI 已启动: http://{host}:{port}")
    print(f"知识库统计: {agent.get_stats()}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止。")
        server.server_close()


if __name__ == "__main__":
    rag_agent = RAGAgent()
    start_web_server(rag_agent)
