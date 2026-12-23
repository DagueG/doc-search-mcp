import os
import time
from pathlib import Path

import pytest

from doc_search_mcp.index import DocumentIndex, chunk_document, normalize, tokenize

CORPUS = Path(__file__).resolve().parents[1] / "eval" / "corpus"


def test_normalize_folds_accents_and_case():
    assert normalize("Délai Été") == "delai ete"


def test_tokenize_drops_stopwords():
    assert tokenize("Le délai de la demande") == ["delai", "demande"]


def test_chunks_never_cross_headings_and_keep_lines():
    text = "# A\nline one\nline two\n# B\nline three\n"
    chunks = chunk_document("doc.md", text)
    assert [(c.heading, c.start_line, c.end_line) for c in chunks] == [("A", 2, 3), ("B", 5, 5)]


def test_long_sections_are_split_with_overlap():
    body = "\n".join(f"sentence number {i} about remote work policy" for i in range(60))
    chunks = chunk_document("doc.md", "# Long\n" + body, max_chars=400, overlap_lines=2)
    assert len(chunks) > 1
    assert chunks[1].start_line == chunks[0].end_line - 1  # two-line overlap


def test_search_returns_citation_of_the_right_passage():
    index = DocumentIndex(CORPUS)
    hit = index.search("combien de jours de télétravail par semaine", k=1)[0]
    assert hit.source == "conges.md"
    assert "3 jours par semaine" in hit.text
    assert hit.citation.startswith("conges.md#L")


def test_search_with_no_match_returns_nothing():
    assert DocumentIndex(CORPUS).search("kubernetes helm chart", k=3) == []


def test_index_picks_up_new_files(tmp_path):
    (tmp_path / "a.md").write_text("# Parking\nLe parking est au sous-sol.\n", encoding="utf-8")
    index = DocumentIndex(tmp_path)
    assert index.search("cantine") == []
    time.sleep(0.01)
    (tmp_path / "b.md").write_text("# Cantine\nLa cantine ouvre à midi.\n", encoding="utf-8")
    assert index.search("cantine")[0].source == "b.md"


def test_read_refuses_paths_outside_root(tmp_path):
    (tmp_path / "a.md").write_text("hello\n", encoding="utf-8")
    index = DocumentIndex(tmp_path)
    with pytest.raises(FileNotFoundError):
        index.read("../" + os.path.basename(__file__))


def test_read_returns_numbered_range():
    out = DocumentIndex(CORPUS).read("conges.md", 1, 2)
    assert out.splitlines()[0].strip().startswith("1")
    assert len(out.splitlines()) == 2
