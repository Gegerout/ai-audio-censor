import csv
import hashlib
import json
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from graphrag import index
from graphrag.__main__ import main
from graphrag.evaluate import METHODS, OUTPUT, Totals, split
from graphrag.plot import frontier
from graphrag.search import Index, diversify, prompt, token_ids


def test_metrics_count_urls_once_and_charge_false_refusals():
    totals = Totals()
    evidence = [
        {"url": "one", "fact": "A"},
        {"url": "one", "fact": "B"},
        {"url": "two", "fact": "C"},
    ]
    totals.add(evidence, {"miss": "B", "one": "A"}, 90)
    totals.add(evidence, {}, 0)
    totals.add([], {}, 0)
    totals.add([], {"one": "A"}, 30)
    result = totals.summary()
    assert result["recall"] == result["mrr"] == 0.25
    assert result["hit"] == 0.5
    assert result["fact_recall"] == pytest.approx(1 / 6)
    assert result["correct_nulls"] == result["false_nulls"] == 1
    assert result["avg_tokens"] == 30
    assert result["complete"] == 0


def test_pareto_rejects_more_expensive_ties():
    rows = [
        {"avg_tokens": x, "recall": y}
        for x, y in [(40, 0.7), (20, 0.5), (20, 0.6), (60, 0.7), (70, 0.65)]
    ]
    assert frontier(rows, "recall") == [rows[2], rows[0]]


def test_split_is_stratified_and_independent_of_input_order(monkeypatch):
    rows = [
        {"query": f"{t}{n}", "question_type": t} for t in ["comparison", "null"] for n in range(10)
    ]
    monkeypatch.setattr("graphrag.evaluate.dataset", lambda _: rows)
    dev, test = split()
    assert len(dev) == 4 and len(test) == 16
    assert {x["query"] for x in dev}.isdisjoint(x["query"] for x in test)
    rows.reverse()
    assert split() == (dev, test)


def test_two_hop_expansion_can_change_ranking():
    scores = np.array([5.0, 4.0, 3.0, 2.0, 1.9])
    features = np.zeros((5, 2))
    bridge = np.array([0, 0, 0, 0, 0.5])
    assert diversify(scores, features, [], 4) == [0, 1, 2, 3]
    assert diversify(scores, features, [], 4, bridge) == [0, 1, 2, 4]


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    index.ROOT.mkdir(parents=True)
    articles = [
        {
            "title": "Lunar project",
            "source": "Daily News",
            "body": "Alice Jones visited London. Alice Jones works at Orion.",
        },
        {"title": "Orbit", "source": "Tech World", "body": "Alice Jones launched a satellite."},
        {"title": "Sports", "source": "Daily News", "body": "The cricket match was cancelled."},
    ]
    for i, a in enumerate(articles):
        a.update(url=f"https://example.org/{i}", published_at=f"2023-10-0{i + 1}T00:00:00+00:00")
    data = json.dumps(articles).encode()
    (index.ROOT / "corpus.json").write_bytes(data)
    monkeypatch.setitem(index.CHECKSUMS, "corpus.json", hashlib.sha256(data).hexdigest())
    tokenizer = Mock(encode_ordinary=list, decode=lambda ids, errors: "".join(ids))
    monkeypatch.setattr("graphrag.index.encoding", lambda: tokenizer)
    monkeypatch.setattr("graphrag.search.encoding", lambda: tokenizer)
    monkeypatch.setattr("graphrag.evaluate.encoding", lambda: tokenizer)
    monkeypatch.setattr("graphrag.__main__.encoding", lambda: tokenizer)
    index.build()
    yield Index()
    token_ids.cache_clear()


def test_graph_index_and_live_search(corpus):
    assert corpus.edges["mentions"]["alice jones"] == [0, 1]
    assert corpus.neighbors[0, 1] > 0
    assert corpus.neighbors[0, 2] == 0
    match = corpus.search("Did Tech World report on Alice Jones on October 2, 2023?")
    assert match.dates == ["2023-10-02"]
    assert match.select("graph", 1) == [1]
    assert len(corpus.excerpt(match, 1, 10)) == 10
    assert prompt("question", []) == ""
    assert "answer" not in json.loads((index.ROOT / "graph.json").read_text())
    (index.ROOT / "corpus.json").write_bytes(b"bad")
    with pytest.raises(ValueError, match="сумма"):
        index.dataset("corpus.json")


def test_null_never_calls_generator(corpus, monkeypatch, capsys):
    generate = Mock()
    monkeypatch.setattr("graphrag.__main__.generate", generate)
    monkeypatch.setattr(sys, "argv", ["graphrag", "ask", "zzzyyyxxxx", "-k", "2", "--answer"])
    main()
    assert "Недостаточно подтверждений" in capsys.readouterr().out
    generate.assert_not_called()


def test_benchmark_cli_compares_the_same_queries(corpus, monkeypatch):
    rows = [
        {
            "query": "Tech World: Alice Jones launched a satellite on October 2, 2023?",
            "question_type": "temporal_query",
            "evidence_list": [
                {"url": corpus.articles[1]["url"], "fact": "Alice Jones launched a satellite."}
            ],
        },
        {"query": "zzzyyyxxxx", "question_type": "null_query", "evidence_list": []},
    ]
    monkeypatch.setattr("graphrag.evaluate.dataset", lambda _: rows)
    monkeypatch.setattr(sys, "argv", ["graphrag", "evaluate"])
    main()
    with (OUTPUT / "scores.csv").open() as file:
        scores = [r for r in csv.DictReader(file) if r["type"] == "all"]
    assert {r["method"] for r in scores} == set(METHODS)
    assert all(r["n"] == "2" for r in scores)
    compact = next(r for r in scores if r["method"] == "compact")
    assert compact["correct_nulls"] == "1"
    assert float(compact["fact_recall"]) == 1
    assert (OUTPUT / "pareto.png").stat().st_size > 0
