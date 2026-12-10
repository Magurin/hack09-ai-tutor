"""Графики сравнения моделей для README (данные — summary.json оценок и итоги слепых судей).

  python tools/plot_models.py   # docs/models_check.png, docs/holdout_judges.png
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "kaggle" / "_out"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
KK, RU = "#257de0", "#f47230"

# Путь экспериментов: что меняли и к чему пришли (оценка на check.csv, CPU Kaggle, одинаковые условия)
STEPS = [
    ("final-c", "ранг 64, 41 тема (прежняя модель)"),
    ("w1-wide", "ранг 64, 73 темы"),
    ("w1-wide-lr1", "ранг 64, 73 темы, шаг 1e-4"),
    ("w2-wide-r128-lr1", "ранг 128, 73 темы, шаг 1e-4"),
    ("w1-wide-r128", "ранг 128, 73 темы"),
    ("w2-wide-r256", "ранг 256, 73 темы"),
    ("x-r128", "ранг 128, 113 тем (рецепт финальной модели)"),
    ("all-r128-lr3", "ранг 128, 122 темы"),
    ("allfix-r128-lr3", "ранг 128, 122 темы, сверенные kk-термины"),
]


def score(name: str) -> tuple[float, float] | None:
    f = OUT / f"ev-{name}" / "summary.json"
    if not f.exists():
        return None
    detail = json.loads(f.read_text(encoding="utf-8"))["check"]["ref_detail"]
    lang = dict(re.findall(r"lang=(kk|ru) ([\d.]+)", detail))
    return float(lang["kk"]), float(lang["ru"])


def style(ax) -> None:
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT2, length=0)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def check_chart() -> None:
    rows = [(label, s) for name, label in STEPS if (s := score(name))]
    fig, ax = plt.subplots(figsize=(10, 0.5 * len(rows) + 1.6), dpi=150)
    style(ax)
    for i, (label, (kk, ru)) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([min(kk, ru), max(kk, ru)], [y, y], color=GRID, linewidth=2, zorder=1)
        ax.scatter(ru, y, s=70, marker="s", color=RU, edgecolor="white", linewidth=2, zorder=3,
                   label="ru" if i == 0 else None)
        ax.scatter(kk, y, s=80, marker="o", color=KK, edgecolor="white", linewidth=2, zorder=4,
                   label="kk" if i == 0 else None)
        ax.annotate(f"kk {kk:.1f} · ru {ru:.1f}", (1.01, y), xycoords=("axes fraction", "data"), va="center",
                    ha="left", fontsize=8, color=TEXT2, annotation_clip=False)
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)], fontsize=9, color=TEXT)
    ax.set_xlim(80, 100.8)
    ax.set_xlabel("Близость к эталону на check.csv, 0–100 (chrF с весами рубрики 45/40/15)", color=TEXT2,
                  fontsize=9)
    ax.set_title("Что меняли в обучении и как это отразилось на качестве", loc="left", color=TEXT, fontsize=11,
                 pad=24)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9, labelcolor=TEXT,
              borderaxespad=0.2, handletextpad=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "models_check.png", facecolor="white")


def holdout_chart() -> None:
    # Слепые судьи по рубрике ТЗ на holdout2.csv (144 записи, 9 тем, которых не было в обучении)
    bars = [("шаблоны сервиса", 24.3), ("модель ранга 128, 41 тема", 18.2),
            ("модель ранга 64, 73 темы", 14.2), ("модель ранга 128, 73 темы", 10.5)]
    fig, ax = plt.subplots(figsize=(9, 2.6), dpi=150)
    style(ax)
    for i, (label, v) in enumerate(bars):
        y = len(bars) - 1 - i
        ax.barh(y, v, height=0.55, color=KK if i == 0 else "#b3b3b3", zorder=2)
        ax.text(v + 0.4, y, f"{v:.1f}", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(range(len(bars)), [b[0] for b in reversed(bars)], fontsize=9, color=TEXT)
    ax.set_xlim(0, 30)
    ax.set_xlabel("Балл слепых судей по рубрике ТЗ, 0–100", color=TEXT2, fontsize=9)
    ax.set_title("Незнакомые темы (holdout2.csv): шаблон надёжнее модели", loc="left", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "holdout_judges.png", facecolor="white")


if __name__ == "__main__":
    check_chart()
    holdout_chart()
    print("docs/models_check.png, docs/holdout_judges.png")
