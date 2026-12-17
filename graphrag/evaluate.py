import csv
import hashlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from graphrag.index import dataset, encoding
from graphrag.search import Index, Match, prompt

OUTPUT = Path("docs/graphrag")
DEPTHS = (2, 3, 5, 10)
METHODS = ("tfidf", "bm25", "passage", "metadata", "graph", "compact")
BUDGETS = (48, 128)


def split() -> tuple[list[dict], list[dict]]:
    by_type = defaultdict(list)
    for row in dataset("MultiHopRAG.json"):
        by_type[row["question_type"]].append(row)
    dev, test = [], []
    for kind in sorted(by_type):
        rows = by_type[kind]
        rows.sort(key=lambda row: hashlib.sha256(row["query"].encode()).digest())
        cut = len(rows) // 5
        dev.extend(rows[:cut])
        test.extend(rows[cut:])
    return dev, test


@dataclass
class Totals:
    count: int = 0
    tokens: int = 0
    nulls: int = 0
    correct_nulls: int = 0
    false_nulls: int = 0
    recall: float = 0
    reciprocal: float = 0
    hits: int = 0
    complete: int = 0
    facts: float = 0

    def add(self, evidence: list[dict], results: dict[str, str], tokens: int) -> None:
        self.count += 1
        self.tokens += tokens
        if not evidence:
            self.nulls += 1
            self.correct_nulls += int(not results)
            return
        self.false_nulls += int(not results)
        gold = {e["url"] for e in evidence}
        ranks = [rank for rank, url in enumerate(results, 1) if url in gold]
        self.hits += int(bool(ranks))
        self.complete += int(len(ranks) == len(gold))
        self.recall += len(ranks) / len(gold)
        if ranks:
            self.reciprocal += 1 / ranks[0]
        found = sum(" ".join(e["fact"].split()) in results.get(e["url"], "") for e in evidence)
        self.facts += found / len(evidence)

    def summary(self) -> dict:
        positive = self.count - self.nulls
        return {
            "n": self.count,
            "positive": positive,
            "null": self.nulls,
            "recall": self.recall / positive if positive else None,
            "mrr": self.reciprocal / positive if positive else None,
            "hit": self.hits / positive if positive else None,
            "complete": self.complete / positive if positive else None,
            "fact_recall": self.facts / positive if positive else None,
            "correct_nulls": self.correct_nulls,
            "false_nulls": self.false_nulls,
            "avg_tokens": self.tokens / self.count,
        }


def contexts(
    index: Index, question: str, match: Match, docs: list[int], budget: int
) -> list[tuple]:
    blocks = index.blocks(match, docs, budget)
    excerpts = {
        index.articles[i]["url"]: " ".join(block.split("\n", 1)[1].split())
        for i, block in zip(docs, blocks, strict=True)
    }
    measurements = []
    for k in DEPTHS:
        text = prompt(question, blocks[:k])
        tokens = len(encoding().encode_ordinary(text))
        measurements.append((k, dict(list(excerpts.items())[:k]), tokens))
    return measurements


def evaluate(index: Index, rows: list[dict]) -> list[dict]:
    totals = defaultdict(Totals)
    for row in rows:
        question = row["query"]
        match = index.search(question, max(DEPTHS))
        for budget in BUDGETS:
            cache = {}
            for method in METHODS:
                docs = match.select(method, max(DEPTHS))
                key = tuple(docs)
                if key not in cache:
                    cache[key] = contexts(index, question, match, docs, budget)
                for depth, results, tokens in cache[key]:
                    for kind in ("all", row["question_type"]):
                        totals[method, budget, depth, kind].add(
                            row["evidence_list"], results, tokens
                        )
    return [
        {"method": method, "budget": budget, "k": k, "type": kind, **values.summary()}
        for (method, budget, k, kind), values in totals.items()
    ]


def benchmark() -> None:
    index = Index()
    dev, test = split()
    results = []
    for label, rows in (("dev", dev), ("test", test)):
        scores = evaluate(index, rows)
        results.extend({"split": label, **s} for s in scores)
        print(f"{label}: {len(rows)} вопросов")
        for s in scores:
            if s["type"] == "all" and s["k"] == 5 and s["budget"] == 48:
                print(
                    f"{s['method']:10} Recall@5 {s['recall']:.4f} | MRR@5 {s['mrr']:.4f} | "
                    f"Hit@5 {s['hit']:.4f} | токенов {s['avg_tokens']:.1f}"
                )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "scores.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    from graphrag.plot import plot

    plot([s for s in scores if s["type"] == "all"], OUTPUT / "pareto.png")
