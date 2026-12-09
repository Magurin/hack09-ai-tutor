"""Знакома ли модели тема задачи: похожесть условия на задачи из обучающих данных.

Символьные 4-граммы условия с вычищенными числами, косинус к ближайшей задаче того же языка и предмета.
Задачи одной темы составлены по шаблону и почти совпадают текстом, поэтому у знакомой темы похожесть
около 1, а у новой — заметно ниже (замер: знакомые 0,72–1,00, новые 0,07–0,55). Индекс строится один раз
при старте сервиса из CSV в образе; поиск — по обратному индексу, единицы миллисекунд.
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

_NUM = re.compile(r"[-−]?\d+(?:[.,]\d+)?")
N = 4


def _grams(text: str) -> Counter:
    t = _NUM.sub("#", " ".join(str(text).lower().split()))
    return Counter(t[i:i + N] for i in range(max(0, len(t) - N + 1)))


class NoveltyIndex:
    def __init__(self, paths: list[Path]):
        docs: list[tuple[tuple[str, str], Counter]] = []
        self.df: Counter = Counter()
        for p in paths:
            if not p.exists():
                continue
            with p.open(encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    g = _grams(r["task"])
                    docs.append(((r["language"], r["subject"]), g))
                    self.df.update(g.keys())
        self.n = max(1, len(docs))
        # обратный индекс: (язык, предмет) -> n-грамма -> [(номер задачи, вес)]
        self.postings: dict[tuple[str, str], dict[str, list[tuple[int, float]]]] = defaultdict(lambda: defaultdict(list))
        for doc_id, (group, g) in enumerate(docs):
            for gram, w in self._weigh(g).items():
                self.postings[group][gram].append((doc_id, w))

    def _weigh(self, g: Counter) -> dict[str, float]:
        v = {k: c * math.log(1 + self.n / (1 + self.df.get(k, 0))) for k, c in g.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {k: x / norm for k, x in v.items()}

    def similarity(self, task: str, language: str, subject: str) -> float:
        """Косинус к ближайшей задаче того же языка и предмета из обучающих данных (0..1)."""
        index = self.postings.get((language, subject))
        if not index:
            return 0.0
        scores: dict[int, float] = defaultdict(float)
        for gram, w in self._weigh(_grams(task)).items():
            for doc_id, dw in index.get(gram, ()):
                scores[doc_id] += w * dw
        return max(scores.values(), default=0.0)
