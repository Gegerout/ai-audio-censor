import json
import re
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize

from graphrag.index import REVISION, ROOT, dataset, encoding, entities, metadata, sentences, terms

DATE = re.compile(r"\b([A-Z][a-z]+ \d{1,2},? 20\d\d)\b")
THRESHOLD = 1.47
PROMPT = (
    "Answer the question in English using only the excerpts below. Cite the numbered "
    "sources for each claim. If evidence is insufficient, say 'Insufficient evidence'."
)


def bm25(counts: sparse.csr_matrix) -> sparse.csc_matrix:
    lengths = counts.sum(axis=1).A1
    df = counts.getnnz(axis=0)
    idf = np.log1p((counts.shape[0] - df + 0.5) / (df + 0.5))
    k1, b = 1.2, 0.65
    norm = k1 * (1 - b + b * lengths / lengths.mean())
    result = counts.copy()
    result.data = (k1 + 1) * counts.data / (counts.data + np.repeat(norm, np.diff(counts.indptr)))
    return result.multiply(idf).tocsc()


def relative(scores: np.ndarray) -> np.ndarray:
    return scores / max(float(scores.max()), 1e-10)


@dataclass
class Match:
    rankings: dict[str, list[int]]
    passages: np.ndarray
    confidence: float
    sources: list[str]
    dates: list[str]
    names: list[str]

    def select(self, method: str, k: int) -> list[int]:
        if method == "compact":
            if self.confidence < THRESHOLD:
                return []
            method = "graph"
        return self.rankings[method][:k]


def diversify(
    scores: np.ndarray,
    features: np.ndarray,
    groups: list[list[int]],
    k: int,
    expansion: np.ndarray | None = None,
) -> list[int]:
    scores = scores.copy()
    features = features.copy()
    chosen = []
    for _ in range(min(k, len(scores))):
        adjusted = scores + 0.6 * relative(features.sum(axis=1))
        if expansion is not None and len(chosen) >= 3:
            adjusted += expansion
        for group in groups:
            adjusted[group] += 1.3
        idx = int(adjusted.argmax())
        chosen.append(idx)
        features[:, features[idx] > 0] *= 0.1
        scores[idx] = -np.inf
        groups = [group for group in groups if idx not in group]
    return chosen


@lru_cache(maxsize=16000)
def token_ids(sentence: str) -> list[int]:
    return encoding().encode_ordinary(sentence)


def prompt(question: str, blocks: list[str]) -> str:
    if not blocks:
        return ""
    return "\n\n".join([PROMPT, question, *blocks])


class Index:
    def __init__(self) -> None:
        info = json.loads((ROOT / "graph.json").read_text(encoding="utf-8"))
        if info["revision"] != REVISION:
            raise ValueError("Перестройте индекс для текущей версии корпуса")
        self.articles = dataset("corpus.json")
        self.edges = info["relations"]
        self.vocab = {term: i for i, term in enumerate(info["vocabulary"])}
        docs = sparse.load_npz(ROOT / "articles.npz")
        self.bm = bm25(docs)
        self.tfidf = TfidfTransformer(sublinear_tf=True)
        self.vectors = self.tfidf.fit_transform(docs)
        self.snippets = [sentences(a) for a in self.articles]
        self.offsets = np.cumsum([0, *(len(s) for s in self.snippets)])
        self.passage_bm = bm25(sparse.load_npz(ROOT / "passages.npz"))
        rows, cols = [], []
        for j, ids in enumerate(self.edges["mentions"].values()):
            rows.extend(ids)
            cols.extend([j] * len(ids))
        links = sparse.csr_matrix(
            (np.ones(len(rows)), (rows, cols)),
            shape=(len(self.articles), len(self.edges["mentions"])),
        )
        if links.shape[1]:
            links = normalize(links.multiply(np.log(len(self.articles) / links.sum(axis=0).A1)))
        self.neighbors = (links @ links.T).toarray()
        np.fill_diagonal(self.neighbors, 0)

    def search(self, question: str, k: int = 10) -> Match:
        tokens = set(terms(question))
        ids = sorted(self.vocab[w] for w in tokens if w in self.vocab)
        query = sparse.csr_matrix(
            (np.ones(len(ids)), ([0] * len(ids), ids)), shape=(1, len(self.vocab))
        )
        cosine = (self.vectors @ self.tfidf.transform(query).T).toarray().ravel()
        lexical = self.bm[:, ids].sum(axis=1).A1
        passages = self.passage_bm[:, ids].sum(axis=1).A1
        best = np.maximum.reduceat(passages, self.offsets[:-1])
        local = relative(lexical) + relative(best)
        sources = [
            s
            for s in self.edges["published_in"]
            if re.search(rf"\b{re.escape(s)}\b", question, re.I)
        ]
        content = tokens - set(terms(" ".join(sources)))
        content_ids = sorted(self.vocab[w] for w in content if w in self.vocab)
        features = self.bm[:, content_ids].toarray()
        scores = relative(features.sum(axis=1)) + 2.0 * relative(best)
        candidates = [idx for s in sources for idx in self.edges["published_in"][s]]
        supported = features[candidates] if candidates else features
        coverage = (supported > 0).any(axis=0).sum() / max(1, len(content))
        strength = supported.sum(axis=1).max() / max(1, len(content))
        confidence = coverage + 0.40 * bool(sources) + 0.22 * strength
        dates = []
        for phrase in DATE.findall(question):
            try:
                day = datetime.strptime(phrase.replace(",", ""), "%B %d %Y").date().isoformat()
            except ValueError:
                continue
            if day in self.edges["published_on"]:
                dates.append(day)
        dates = sorted(set(dates))
        uncovered = [self.edges["published_in"][s] for s in sources]
        for group in uncovered:
            scores[group] += 1.6
        for day in dates:
            group = self.edges["published_on"][day]
            scores[group] += 2.0
            uncovered.append(group)
        rankings = {
            name: np.argsort(-values, kind="stable")[:k].tolist()
            for name, values in (("tfidf", cosine), ("bm25", lexical), ("passage", local))
        }
        rankings["metadata"] = diversify(scores, features, uncovered, k)
        names = sorted(set(entities(question)) & self.edges["mentions"].keys())
        for name in names:
            scores[self.edges["mentions"][name]] += 0.03
        seeds = np.argsort(-scores, kind="stable")[:8]
        bridge = self.neighbors[:, seeds] @ relative(scores[seeds]) ** 3
        rankings["graph"] = diversify(scores, features, uncovered, k, 0.5 * relative(bridge))
        return Match(rankings, passages, float(confidence), sources, dates, names)

    def excerpt(self, match: Match, idx: int, limit: int) -> str:
        start, end = self.offsets[idx : idx + 2]
        scores = match.passages[start:end]
        selected = []
        for pos in np.argsort(-scores, kind="stable"):
            if (scores[pos] == 0 and selected) or limit <= 0:
                break
            sentence = self.snippets[idx][pos]
            tokens = token_ids(sentence)
            if selected and len(tokens) > limit:
                continue
            selected.append(encoding().decode(tokens[:limit], errors="ignore"))
            limit -= len(tokens) + 1
        return "\n".join(selected)

    def blocks(self, match: Match, docs: list[int], limit: int) -> list[str]:
        return [
            f"[{rank}] {metadata(self.articles[idx])}\n{self.excerpt(match, idx, limit)}"
            for rank, idx in enumerate(docs, 1)
        ]
