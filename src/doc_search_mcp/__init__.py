"""doc-search-mcp: search your internal documents from Claude through MCP, with citations."""

from .index import DocumentIndex, SearchHit, chunk_document

__all__ = ["DocumentIndex", "SearchHit", "chunk_document"]
__version__ = "0.1.0"
