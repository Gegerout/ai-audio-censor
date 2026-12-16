import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import date
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx
import snowballstemmer
import tiktoken
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

ROOT = Path("data/multihop")
REVISION = "71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82"
CHECKSUMS = {
    "corpus.json": "20b61b5ab84de84a927420c5d265b7ec8d859ae49980699958a787ade9e4d28f",
    "MultiHopRAG.json": "03cfb4926461f868684903aadc8024447bdda5bb3f6804741424cce338515bff",
}
STEMMER = snowballstemmer.stemmer("english")
NAME = re.compile(r"\b[A-Z][\w-]*(?:\s+(?:(?:of|and|de|the)\s+)?[A-Z][\w-]*){0,3}\b")
STOP = ENGLISH_STOP_WORDS | {"said", "says", "according", "reported", "report", "article"}


def dataset(filename: str) -> list[dict]:
    path = ROOT / filename
    if not path.exists():
        url = f"https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/{REVISION}/{filename}"
        response = httpx.get(url, follow_redirects=True, timeout=60)
        response.raise_for_status()
        data = response.content
    else:
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != CHECKSUMS[filename]:
        raise ValueError(f"Контрольная сумма {path} не совпадает с {REVISION}")
    if not path.exists():
        ROOT.mkdir(exist_ok=True, parents=True)
        save(path, data)
    return json.loads(data)


def save(path: Path, data: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary.write(data)
    Path(temporary.name).replace(path)


@lru_cache
def encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding("cl100k_base")


@lru_cache(maxsize=100000)
def stem(word: str) -> str:
    return STEMMER.stemWord(word)


def terms(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 1 and w not in STOP]


def metadata(article: dict) -> str:
    day = date.fromisoformat(article["published_at"][:10])
    return f"{article['source']} | {day:%B} {day.day}, {day.year} | {article['title']}"


def sentences(article: dict) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.?!])\s+|\n+", article["body"]) if s.strip()]


def entities(text: str) -> list[str]:
    result = []
    for name in NAME.findall(text):
        words = name.lower().split()
        while words and words[0] in STOP:
            words.pop(0)
        if words and len(words[0]) > 1:
            result.append(" ".join(words))
    return result


def graph(articles: list[dict]) -> dict:
    sources = defaultdict(list)
    days = defaultdict(list)
    mentions = defaultdict(set)
    lowercase = Counter()
    capitalized = Counter()
    for i, article in enumerate(articles):
        sources[article["source"]].append(i)
        days[article["published_at"][:10]].append(i)
        text = article["title"] + ". " + article["body"]
        lowercase.update(re.findall(r"\b[a-z][\w-]*\b", text))
        for name in entities(text):
            capitalized[name] += 1
            mentions[name].add(i)
    return {
        "published_in": dict(sources),
        "published_on": dict(days),
        "mentions": {
            name: sorted(ids)
            for name, ids in mentions.items()
            if 2 <= len(ids) <= 60 and capitalized[name] > lowercase[name]
        },
    }


def build() -> None:
    articles = dataset("corpus.json")
    edges = graph(articles)
    num_tokens = sum(
        len(encoding().encode_ordinary(metadata(a) + "\n" + a["body"])) for a in articles
    )
    vectorizer = CountVectorizer(analyzer=terms, dtype="float64")
    docs = vectorizer.fit_transform(metadata(a) + "\n" + a["body"] for a in articles)
    passages = vectorizer.transform(s for a in articles for s in sentences(a))
    for name, matrix in (("articles", docs), ("passages", passages)):
        buffer = BytesIO()
        sparse.save_npz(buffer, matrix)
        save(ROOT / f"{name}.npz", buffer.getvalue())
    info = {
        "revision": REVISION,
        "input_tokens": num_tokens,
        "vocabulary": vectorizer.get_feature_names_out().tolist(),
        "relations": edges,
    }
    save(ROOT / "graph.json", json.dumps(info, ensure_ascii=False).encode())
    print(f"Статей {len(articles)}, исходный текст {num_tokens} токенов, LLM при индексации 0")
    for relation, nodes in edges.items():
        print(f"{relation}: {len(nodes)} узлов, {sum(map(len, nodes.values()))} связей")
