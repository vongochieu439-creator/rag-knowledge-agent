"""RAG 知识库问答 Agent - CLI 入口"""

import sys
import argparse
from pathlib import Path
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=True)

console = Console()


def cmd_ingest(agent, path: str):
    """导入文档"""
    console.print(f"[bold blue]正在导入文档: {path}[/]")
    result = agent.ingest(path)
    console.print(Panel(result, title="导入结果", border_style="green"))


def cmd_ingest_url(agent, url: str):
    """导入网页"""
    console.print(f"[bold blue]正在导入网页: {url}[/]")
    result = agent.ingest_url(url)
    console.print(Panel(result, title="导入结果", border_style="green"))


def cmd_search(agent, query: str, top_k: int = 5):
    """仅检索"""
    console.print(f"[bold blue]检索: {query}[/]")
    results = agent.search_only(query, top_k=top_k)
    if not results:
        console.print("[yellow]知识库为空或未找到相关内容。[/]")
        return
    table = Table(title="检索结果")
    table.add_column("#", style="dim", width=3)
    table.add_column("分数", style="cyan", width=8)
    table.add_column("来源", style="green", width=30)
    table.add_column("内容预览", style="white")
    for i, r in enumerate(results, 1):
        table.add_row(
            str(i),
            str(r["score"]),
            str(r["metadata"].get("source", "未知")),
            r["content"],
        )
    console.print(table)


def cmd_stats(agent):
    """查看统计"""
    stats = agent.get_stats()
    table = Table(title="知识库统计")
    table.add_column("项目", style="cyan")
    table.add_column("值", style="green")
    for k, v in stats.items():
        table.add_row(k, str(v))
    console.print(table)


def cmd_clear(agent):
    """清空知识库"""
    agent.vectorstore.delete_collection()
    console.print("[green]知识库已清空。[/]")


def cmd_chat(agent):
    """交互式问答"""
    console.print(Panel(
        "[bold]RAG 知识库问答 Agent[/]\n"
        "输入问题进行检索问答，输入 [cyan]/reset[/] 清空历史，[cyan]/quit[/] 退出。",
        border_style="blue",
    ))

    stats = agent.get_stats()
    if stats["total_chunks"] == 0:
        console.print("[yellow]提示: 知识库为空，请先导入文档: python main.py --ingest <路径>[/]")

    while True:
        try:
            user_input = console.input("\n[bold green]你: [/]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n再见！")
            break

        if not user_input:
            continue
        if user_input == "/quit":
            console.print("再见！")
            break
        if user_input == "/reset":
            agent.reset()
            console.print("[yellow]对话历史已清空。[/]")
            continue

        console.print("[dim]正在检索并生成回答...[/]")
        answer = agent.chat(user_input)
        console.print(Panel(Markdown(answer), title="回答", border_style="blue"))


def main():
    parser = argparse.ArgumentParser(description="RAG 知识库问答 Agent")
    parser.add_argument("--ingest", metavar="PATH", help="导入文档（文件或目录路径）")
    parser.add_argument("--ingest-url", metavar="URL", help="导入网页")
    parser.add_argument("--search", metavar="QUERY", help="仅检索（不生成回答）")
    parser.add_argument("--stats", action="store_true", help="查看知识库统计")
    parser.add_argument("--clear", action="store_true", help="清空知识库")
    parser.add_argument("--web", action="store_true", help="启动 Web UI")
    parser.add_argument("--top-k", type=int, default=5, help="检索返回的文档数量（默认 5）")
    args = parser.parse_args()

    # 延迟导入，避免不必要时也加载所有模块
    from src.agent import RAGAgent
    agent = RAGAgent()

    if args.web:
        from web_app import start_web_server
        start_web_server(agent)
        return

    if args.ingest:
        cmd_ingest(agent, args.ingest)
        return

    if args.ingest_url:
        cmd_ingest_url(agent, args.ingest_url)
        return

    if args.search:
        cmd_search(agent, args.search, args.top_k)
        return

    if args.stats:
        cmd_stats(agent)
        return

    if args.clear:
        cmd_clear(agent)
        return

    # 默认：交互式问答
    cmd_chat(agent)


if __name__ == "__main__":
    main()
