import argparse

import httpx
from openai import OpenAI, OpenAIError

from graphrag.evaluate import METHODS, benchmark, split
from graphrag.index import build, encoding, metadata
from graphrag.search import THRESHOLD, Index, prompt
from src.agent import AgentSettings


def generate(text: str) -> None:
    config = AgentSettings()
    with OpenAI(
        base_url=str(config.llm_base_url),
        api_key=config.llm_api_key.get_secret_value(),
        max_retries=0,
        timeout=45,
    ) as client:
        result = client.chat.completions.create(
            model=config.llm_model,
            messages=[{"role": "user", "content": text}],
            temperature=0,
            max_tokens=250,
        )
    if not result.choices or not result.choices[0].message.content:
        raise ValueError("Шлюз вернул пустой ответ")
    print(result.choices[0].message.content)
    if result.usage:
        print(f"Шлюз: вход {result.usage.prompt_tokens}, выход {result.usage.completion_tokens}")


def show_graph(index: Index, name: str) -> None:
    for kind, nodes in index.edges.items():
        print(f"{kind}: {len(nodes)} узлов, {sum(map(len, nodes.values()))} связей")
    selected = index.edges["mentions"].get(name.casefold(), [])
    if not selected:
        raise ValueError("Такого узла нет в графе")
    for idx in selected:
        print(f"{name} ← mentions ← #{idx} | {metadata(index.articles[idx])}")


def ask(index: Index, args: argparse.Namespace) -> None:
    question = args.question
    if args.example is not None:
        rows = split()[1]
        if not 0 <= args.example < len(rows):
            raise ValueError(f"Номер вопроса от 0 до {len(rows) - 1}")
        question = rows[args.example]["query"]
    if not question.strip() or not 1 <= args.k <= len(index.articles) or args.budget < 1:
        raise ValueError("Укажите вопрос, корректную глубину поиска и положительный бюджет")
    print(question)
    match = index.search(question, args.k)
    docs = match.select(args.method, args.k)
    if args.method == "compact":
        print(f"Оценка опоры на корпус {match.confidence:.3f}, порог {THRESHOLD}")
    if not docs:
        print("Недостаточно подтверждений в корпусе. Входных токенов 0.")
        return
    if args.method in {"graph", "compact"}:
        print("Узлы запроса:", ", ".join([*match.sources, *match.dates, *match.names]) or "—")
    blocks = index.blocks(match, docs, args.budget)
    text = prompt(question, blocks)
    for idx, block in zip(docs, blocks, strict=True):
        print(f"\n{block}\n{index.articles[idx]['url']}")
    print(
        f"\nВходной текст: {len(encoding().encode_ordinary(text))} токенов cl100k_base", flush=True
    )
    if args.answer:
        generate(text)


def main() -> None:
    parser = argparse.ArgumentParser(description="GraphRAG для MultiHop-RAG")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="Скачать корпус и построить индекс")
    commands.add_parser("evaluate", help="Посчитать метрики и построить график Парето")
    graph = commands.add_parser("graph", help="Показать связанные статьи")
    graph.add_argument("entity")
    query = commands.add_parser(
        "ask", help="Найти подтверждения и при необходимости вызвать модель"
    )
    source = query.add_mutually_exclusive_group(required=True)
    source.add_argument("question", nargs="?")
    source.add_argument("--example", type=int, help="Номер вопроса на контроле, начиная с 0")
    query.add_argument("-k", type=int, default=5)
    query.add_argument("--budget", type=int, default=48)
    query.add_argument("--method", choices=METHODS, default="compact")
    query.add_argument("--answer", action="store_true", help="Отправить найденные фрагменты модели")
    args = parser.parse_args()
    try:
        if args.command == "build":
            build()
        elif args.command == "evaluate":
            benchmark()
        elif args.command == "graph":
            show_graph(Index(), args.entity)
        else:
            ask(Index(), args)
    except FileNotFoundError:
        parser.exit(1, "Сначала выполните python -m graphrag build\n")
    except (OpenAIError, httpx.HTTPError) as exc:
        parser.exit(1, f"Ошибка сетевого запроса ({type(exc).__name__}).\n")
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
