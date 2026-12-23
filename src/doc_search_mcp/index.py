"""Document index: chunking, BM25 retrieval and line-level citations."""

from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from rank_bm25 import BM25Okapi

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".rst"}

# Short stopword lists: enough to stop "the", "le", "de" from dominating BM25 scores.
STOPWORDS = set(
    """a an and are as at be by for from has have how in is it its of on or that the
    this to was what when where which who why will with
    au aux avec ce ces dans de des du elle en est et il ils la le les leur mais ne
    nous on ou par pas pour qu que qui sa se ses son sont sur un une vos votre vous""".split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


def normalize(text: str) -> str:
    """Lowercase and strip accents so 'Délai' and 'delai' match."""
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(normalize(text)) if t not in STOPWORDS and len(t) > 1]


@dataclass
class Chunk:
    source: str  # path relative to the indexed folder
    heading: str  # closest heading above the chunk, for context
    start_line: int  # 1-based, inclusive
    end_line: int  # 1-based, inclusive
    text: str
    tokens: list[str] = field(default_factory=list, repr=False)


def chunk_document(source: str, text: str, max_chars: int = 900, overlap_lines: int = 2) -> list[Chunk]:
    """Split a document into chunks that never cross a heading.

    Chunks keep their line numbers so every search result can be cited
    precisely and re-read with `read_document`.
    """
    lines = text.splitlines()
    chunks: list[Chunk] = []
    heading = ""
    buf: list[tuple[int, str]] = []

    def flush() -> None:
        body = "\n".join(line for _, line in buf).strip()
        if body:
            chunks.append(
                Chunk(
                    source=source,
                    heading=heading,
                    start_line=buf[0][0],
                    end_line=buf[-1][0],
                    text=body,
                    tokens=tokenize(f"{heading}\n{body}"),
                )
            )

    for number, line in enumerate(lines, start=1):
        match = _HEADING_RE.match(line)
        if match:
            flush()
            buf = []
            heading = match.group(2).strip()
            continue
        buf.append((number, line))
        if sum(len(l) + 1 for _, l in buf) >= max_chars:
            flush()
            buf = buf[-overlap_lines:] if overlap_lines else []
    flush()
    return chunks


@dataclass
class SearchHit:
    source: str
    heading: str
    start_line: int
    end_line: int
    score: float
    text: str

    @property
    def citation(self) -> str:
        return f"{self.source}#L{self.start_line}-L{self.end_line}"


class DocumentIndex:
    """BM25 index over a folder, rebuilt automatically when files change."""

    def __init__(self, root: str | os.PathLike[str]):
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise NotADirectoryError(f"Documents folder not found: {self.root}")
        self._signature: tuple = ()
        self.chunks: list[Chunk] = []
        self._bm25: BM25Okapi | None = None
        self.refresh()

    # ----- indexing -------------------------------------------------------
    def _files(self) -> list[Path]:
        return sorted(
            p for p in self.root.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES and not any(part.startswith(".") for part in p.relative_to(self.root).parts)
        )

    def refresh(self) -> bool:
        """Re-index if any file was added, removed or modified. Returns True if rebuilt."""
        files = self._files()
        signature = tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in files)
        if signature == self._signature:
            return False
        chunks: list[Chunk] = []
        for path in files:
            text = path.read_text(encoding="utf-8", errors="replace")
            chunks.extend(chunk_document(path.relative_to(self.root).as_posix(), text))
        self.chunks = chunks
        self._bm25 = BM25Okapi([c.tokens or ["_empty_"] for c in chunks]) if chunks else None
        self._signature = signature
        return True

    # ----- queries --------------------------------------------------------
    def search(self, query: str, k: int = 5) -> list[SearchHit]:
        self.refresh()
        terms = tokenize(query)
        if not terms or self._bm25 is None:
            return []
        scores = self._bm25.get_scores(terms)
        query_terms = set(terms)
        # BM25 IDF is zero or negative for terms present in half the chunks or more
        # (common in small folders), so relevance is "shares a query term",
        # and ties are broken by the number of distinct terms matched.
        overlap = [len(query_terms.intersection(c.tokens)) for c in self.chunks]
        candidates = [i for i in range(len(self.chunks)) if overlap[i] > 0]
        ranked = sorted(candidates, key=lambda i: (scores[i], overlap[i]), reverse=True)
        hits = []
        for i in ranked[: max(1, k)]:
            c = self.chunks[i]
            hits.append(SearchHit(c.source, c.heading, c.start_line, c.end_line, round(float(scores[i]), 3), c.text))
        return hits

    def documents(self) -> list[dict]:
        self.refresh()
        out: dict[str, dict] = {}
        for c in self.chunks:
            d = out.setdefault(c.source, {"source": c.source, "chunks": 0, "headings": []})
            d["chunks"] += 1
            if c.heading and c.heading not in d["headings"]:
                d["headings"].append(c.heading)
        return list(out.values())

    def read(self, source: str, start_line: int = 1, end_line: int | None = None) -> str:
        """Return a line range of a document. Paths outside the indexed folder are refused."""
        path = (self.root / source).resolve()
        if self.root not in path.parents or not path.is_file():
            raise FileNotFoundError(f"Unknown document: {source}")
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(1, start_line)
        end = len(lines) if end_line is None else min(len(lines), end_line)
        if start > end:
            return ""
        return "\n".join(f"{n:>5}  {lines[n - 1]}" for n in range(start, end + 1))
