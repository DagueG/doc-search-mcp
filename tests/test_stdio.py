"""Integration test: start the real server process and talk to it over stdio, like Claude does."""

import os
import shutil
import sys
from pathlib import Path

import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

CORPUS = Path(__file__).resolve().parents[1] / "eval" / "corpus"


async def test_real_client_over_stdio():
    command = shutil.which("doc-search-mcp")
    args = [] if command else ["-m", "doc_search_mcp.server"]
    params = StdioServerParameters(
        command=command or sys.executable, args=args, env={**os.environ, "DOCS_DIR": str(CORPUS)}
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = {t.name for t in (await session.list_tools()).tools}
            assert "search_docs" in tools
            result = await session.call_tool("search_docs", {"query": "perte ordinateur portable", "k": 1})
            assert "securite-informatique.md" in result.content[0].text
