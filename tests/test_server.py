"""End-to-end checks through the MCP tool layer, as a client would call it."""

import json
from pathlib import Path

from doc_search_mcp.server import build_server

CORPUS = Path(__file__).resolve().parents[1] / "eval" / "corpus"


def _payload(result):
    if getattr(result, "structuredContent", None):
        data = result.structuredContent
        return data.get("result", data)
    items = [json.loads(c.text) for c in result.content]
    return items


async def test_tools_are_listed():
    names = {t.name for t in await build_server(str(CORPUS)).list_tools()}
    assert names == {"search_docs", "read_document", "list_documents"}


async def test_search_tool_returns_cited_passages():
    result = await build_server(str(CORPUS)).call_tool("search_docs", {"query": "plafond repas d'affaires", "k": 2})
    hits = _payload(result)
    assert hits[0]["source"] == "notes-de-frais.md"
    assert hits[0]["citation"].startswith("notes-de-frais.md#L")
    assert "25 euros" in hits[0]["text"]


async def test_list_documents_tool():
    docs = _payload(await build_server(str(CORPUS)).call_tool("list_documents", {}))
    assert {d["source"] for d in docs} == {"conges.md", "notes-de-frais.md", "securite-informatique.md", "onboarding.md"}
