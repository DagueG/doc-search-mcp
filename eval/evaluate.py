"""Retrieval evaluation: recall@k and MRR on a labelled question set.

    python eval/evaluate.py --docs eval/corpus --questions eval/questions.jsonl --k 3 --min-recall 0.9

Exits with code 1 if recall@k is below --min-recall, so CI catches retrieval regressions.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from doc_search_mcp import DocumentIndex


def evaluate(docs: str, questions: str, k: int) -> dict:
    index = DocumentIndex(docs)
    rows = [json.loads(l) for l in Path(questions).read_text(encoding="utf-8").splitlines() if l.strip()]
    hits_at_k, reciprocal_ranks, misses = 0, [], []
    for row in rows:
        sources = [h.source for h in index.search(row["question"], k=k)]
        if row["source"] in sources:
            hits_at_k += 1
            reciprocal_ranks.append(1 / (sources.index(row["source"]) + 1))
        else:
            reciprocal_ranks.append(0.0)
            misses.append({"question": row["question"], "expected": row["source"], "got": sources})
    n = len(rows)
    return {
        "questions": n,
        f"recall@{k}": round(hits_at_k / n, 3),
        "mrr": round(sum(reciprocal_ranks) / n, 3),
        "misses": misses,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--docs", default="eval/corpus")
    p.add_argument("--questions", default="eval/questions.jsonl")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--min-recall", type=float, default=0.0)
    a = p.parse_args()
    report = evaluate(a.docs, a.questions, a.k)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report[f"recall@{a.k}"] < a.min_recall:
        sys.exit(1)


if __name__ == "__main__":
    main()
