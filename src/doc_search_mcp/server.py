"""MCP server exposing a folder of documents to Claude (or any MCP client).

Run:  DOCS_DIR=./my-docs doc-search-mcp
"""

from __future__ import annotations

import os
import sys

from mcp.server.mcpserver import MCPServer

from .index import DocumentIndex

INSTRUCTIONS = (
    "Search the user's internal documents. Always call search_docs before answering a "
    "question about them, cite every claim with the returned citation (file#Lstart-Lend), "
    "and use read_document to read more context around a hit. If nothing relevant is "
    "found, say so instead of guessing."
)


def build_server(docs_dir: str) -> MCPServer:
    index = DocumentIndex(docs_dir)
    server = MCPServer("doc-search", instructions=INSTRUCTIONS)

    @server.tool(description="Full-text search (BM25) over the documents. Returns passages with citations.")
    def search_docs(query: str, k: int = 5) -> list[dict]:
        k = min(max(k, 1), 20)
        return [
            {
                "citation": h.citation,
                "source": h.source,
                "heading": h.heading,
                "lines": [h.start_line, h.end_line],
                "score": h.score,
                "text": h.text,
            }
            for h in index.search(query, k)
        ]

    @server.tool(description="Read a document, or a line range of it, with line numbers.")
    def read_document(source: str, start_line: int = 1, end_line: int | None = None) -> str:
        return index.read(source, start_line, end_line)

    @server.tool(description="List indexed documents with their section headings.")
    def list_documents() -> list[dict]:
        return index.documents()

    return server


def main() -> None:
    docs_dir = os.environ.get("DOCS_DIR") or (sys.argv[1] if len(sys.argv) > 1 else ".")
    build_server(docs_dir).run("stdio")


if __name__ == "__main__":
    main()
