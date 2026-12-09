"""Синтетические задачи в формате data/train.csv — на темы, которых нет в открытых данных.

Так же устроены данные организаторов (ТЗ, «Происхождение задач»): условие составлено по шаблону,
верный ответ вычислен программой, неверный ответ ученика — результат типичной ошибки по теме.

Тема — функция `gen(rng) -> Case`, зарегистрированная декоратором @topic:

    @topic("physics", "закон Ома для участка цепи")
    def ohm(rng):
        U, R = rng.choice([12, 24, 36]), rng.choice([4, 6, 8])
        return Case(
            task={"ru": f"...", "kk": f"..."},
            answer=num(U / R, 2),
            errors=[Err("ohm_inverted", num(R / U, 2),
                        ru=("диагноз", ["шаг", "шаг", "шаг"], "проверочный вопрос"),
                        kk=("диагноз", ["шаг", "шаг", "шаг"], "проверочный вопрос"))],
            ok={"ru": ("Верно: ...", ["замечание", "замечание"], "вопрос"),
                "kk": ("Дұрыс: ...", ["...", "..."], "...")},
        )

Правила эталонов — как в data/train.csv:
  * неверный ответ: диагноз (1 предложение, «Ты ...» / «Сен ...»), 3 шага-подсказки, проверочный вопрос;
  * верный ответ: «Верно: ...» / «Дұрыс: ...», 2 замечания по сути, вопрос на развитие;
  * в эталоне нет верного ответа и чисел, из которых он сразу читается.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction
from typing import Callable

Texts = tuple[str, list[str], str]  # (диагноз, шаги, проверочный вопрос)


@dataclass
class Err:
    code: str      # тип ошибки латиницей, snake_case: ohm_inverted
    student: str   # ответ ученика, уже отформатированный как ответ (num/frac/...)
    ru: Texts
    kk: Texts


@dataclass
class Case:
    task: dict[str, str]          # {"ru": условие, "kk": условие}
    answer: str                   # верный ответ, отформатированный
    errors: list[Err]
    ok: dict[str, Texts]          # эталон, если ученик ответил верно
    level: str | None = None      # переопределить уровень темы для этого варианта


@dataclass
class Topic:
    subject: str                  # math | physics | chemistry | informatics
    name: str                     # название темы по-русски, как колонка topic
    level: str                    # «старшая школа» | «вуз»
    gen: Callable[[random.Random], Case]
    module: str = ""


TOPICS: list[Topic] = []


def topic(subject: str, name: str, level: str = "старшая школа"):
    assert subject in ("math", "physics", "chemistry", "informatics"), subject
    assert level in ("старшая школа", "вуз"), level

    def deco(fn: Callable[[random.Random], Case]):
        TOPICS.append(Topic(subject, name, level, fn, fn.__module__))
        return fn
    return deco


# ---------------------------------------------------------------- форматирование чисел как в данных

def num(x: float | int | Fraction, nd: int = 2) -> str:
    """Округление «как в школе» до nd знаков, без хвостовых нулей, десятичная запятая, минус «−».
    num(2.125, 2) -> '2,13'; num(4.70, 2) -> '4,7'; num(-3, 1) -> '−3'."""
    d = Decimal(str(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    s = format(d, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    if s in ("-0", ""):
        s = "0"
    return s.replace("-", "−").replace(".", ",")


def frac(x: Fraction | int) -> str:
    """Обыкновенная дробь или целое: '7/12', '−3/4', '5'."""
    x = Fraction(x)
    s = str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"
    return s.replace("-", "−")


def dec(x: float | int, nd: int = 2) -> str:
    """Число для условия задачи: тот же формат, что num()."""
    return num(x, nd)


def interval(a: str, b: str) -> str:
    """Ответ-интервал как в данных: '(−4; 28)'."""
    return f"({a}; {b})"


def choice(rng: random.Random, seq):
    return seq[rng.randrange(len(seq))]
