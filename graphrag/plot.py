from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

SERIES = {
    "tfidf": ("TF-IDF", "#748099", "s"),
    "bm25": ("BM25", "#cf6331", "^"),
    "passage": ("BM25 + фразы", "#b64b83", "v"),
    "metadata": ("+ метаданные", "#8057bb", "D"),
    "graph": ("GraphRAG", "#1663c7", "o"),
    "compact": ("GraphRAG + отказ", "#008474", "P"),
}
INK = "#142b42"


def frontier(rows: list[dict], metric: str) -> list[dict]:
    best = -1
    result = []
    for row in sorted(rows, key=lambda r: (r["avg_tokens"], -r[metric])):
        if row[metric] > best:
            result.append(row)
            best = row[metric]
    return result


def plot(rows: list[dict], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.6))
    fig.subplots_adjust(left=0.065, right=0.973, bottom=0.24, top=0.73, wspace=0.18)
    fig.text(0.035, 0.905, "MultiHop-RAG", weight="bold", fontsize=22, color=INK)
    fig.text(
        0.035,
        0.848,
        f"Контрольная выборка  /  {rows[0]['n']} вопросов  /  "
        "k = 2, 3, 5, 10  /  48 или 128 токенов на фрагмент",
        fontsize=12,
        color="#47627c",
    )
    for ax, key, title in zip(
        axes,
        ["recall", "fact_recall"],
        ["Полнота по статьям", "Дословно сохранённые факты"],
        strict=True,
    ):
        ax.set_title(title, loc="left", weight="bold", fontsize=14, color=INK, pad=13)
        ax.set_facecolor("#f5f8fc")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8, colors="#43596f")
        ax.grid(axis="y", color="#dae3ed", lw=0.8)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("Входные токены на вопрос", color=INK, labelpad=10)
        ax.set_xlim(125, 1700)
        ax.set_xticks(range(200, 1700, 200))
        front = frontier(rows, key)
        ax.plot(
            [r["avg_tokens"] for r in front],
            [r[key] for r in front],
            color=INK,
            lw=1.4,
            ls="--",
            zorder=2,
        )
        for method, (_, color, marker) in SERIES.items():
            points = [r for r in rows if r["method"] == method]
            ax.scatter(
                [r["avg_tokens"] for r in points],
                [r[key] for r in points],
                color=color,
                marker=marker,
                s=56,
                edgecolors="white",
                linewidth=0.7,
                zorder=3,
            )
        ax.margins(y=0.13)
        best = front[-1]
        ax.annotate(
            f"{best[key]:.1%}",
            (best["avg_tokens"], best[key]),
            xytext=(-5, 10),
            textcoords="offset points",
            ha="right",
            color=INK,
            weight="bold",
        )
    handles = [
        Line2D([], [], marker=marker, label=name, color=color, ls="", markersize=8)
        for name, color, marker in SERIES.values()
    ]
    handles.append(Line2D([], [], color=INK, ls="--", label="Граница Парето"))
    fig.legend(
        handles=handles,
        ncol=7,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.035),
        frameon=False,
        columnspacing=1.3,
        handletextpad=0.4,
        fontsize=10,
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)
