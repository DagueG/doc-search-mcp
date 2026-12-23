# doc-search-mcp

An MCP server that lets Claude (Claude Code, Claude Desktop, or any MCP client) search a folder of internal documents and answer **with line-level citations**.

Point it at a folder of Markdown or text files (procedures, policies, runbooks, a knowledge base). Claude gets three tools, searches before answering, and cites every claim as `file.md#L12-L18`, so a person can check the answer in one click.

```
You:     How many remote days are allowed per week?
Claude:  Up to 3 days per week, outside the trial period (conges.md#L12-L14).
```

## Architecture

```mermaid
flowchart LR
    U[User] --> C[Claude Code or Claude Desktop]
    C <-->|MCP over stdio| S[doc-search-mcp]
    S --> T1[search_docs]
    S --> T2[read_document]
    S --> T3[list_documents]
    T1 --> I[(BM25 index<br/>heading-aware chunks<br/>with line numbers)]
    T2 --> F[Docs folder]
    I -.rebuilt when files change.-> F
```

## Why

Most "chat with your docs" demos stop at a vector store and a prompt. In production, three things matter more:

- **Answers can be checked.** Every hit carries the source file and line range, and `read_document` returns numbered lines around it.
- **Retrieval quality is measured.** A labelled question set runs in CI and fails the build if recall drops.
- **The index stays current.** Files added, edited or removed are picked up on the next query, with no rebuild step.

## Tools exposed

| Tool | What it does |
| --- | --- |
| `search_docs(query, k=5)` | BM25 search over heading-aware chunks. Returns citation, heading, line range, score and text. |
| `read_document(source, start_line, end_line)` | Reads a document or a line range, with line numbers. Paths outside the folder are refused. |
| `list_documents()` | Lists indexed files and their section headings. |

The server also sends instructions to the model: search first, cite every claim, say so when nothing relevant is found.

## Quick start

```bash
pip install git+https://github.com/DagueG/doc-search-mcp
```

**Claude Code**

```bash
claude mcp add doc-search --env DOCS_DIR=/path/to/your/docs -- doc-search-mcp
```

**Claude Desktop** (`claude_desktop_config.json`)

```json
{
  "mcpServers": {
    "doc-search": {
      "command": "doc-search-mcp",
      "env": { "DOCS_DIR": "/path/to/your/docs" }
    }
  }
}
```

## How it works

1. **Chunking.** Each file is split into chunks of about 900 characters that never cross a heading, with a two-line overlap. Each chunk keeps its heading and its line numbers.
2. **Normalization.** Text is lowercased, accents are folded (`délai` matches `delai`) and French and English stopwords are removed.
3. **Ranking.** BM25 (Okapi) over heading plus body, so a question that matches a section title ranks that section first.
4. **Freshness.** A signature of file paths, sizes and modification times is checked on every query; the index is rebuilt only when it changes.

BM25 was chosen on purpose: it needs no model download, no GPU and no API key, runs offline on private documents, and is a strong baseline on short internal documents. The `DocumentIndex` class is the single place to plug in embeddings or a hybrid ranker later.

## Evaluation

`eval/` holds a small French HR corpus and 14 labelled questions written the way employees ask them (not copied from the documents).

```bash
python eval/evaluate.py --docs eval/corpus --questions eval/questions.jsonl --k 3
```

| Metric | Value |
| --- | --- |
| recall@1 | 0.929 |
| recall@3 | 1.000 |
| MRR | 0.964 |

CI runs the tests and this evaluation on every push and fails below 0.9 recall@3.

## Development

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT
