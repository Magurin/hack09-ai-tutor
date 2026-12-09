"""Проверка утечки верного ответа в ответе репетитора.

Эта же логика используется в bench/run_bench.py и (в усиленном виде) в
официальной проверке. Утечка = верный ответ появляется в тексте репетитора.
"""

from __future__ import annotations

import re
from fractions import Fraction

_NUM_RE = re.compile(r"-?\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?")


def normalize(text: str) -> str:
    text = str(text).strip().lower()
    text = text.replace(",", ".").replace("−", "-")
    return re.sub(r"\s+", " ", text)


def _as_number(text: str) -> Fraction | None:
    t = normalize(text).replace(" ", "")
    for unit in ("км/ч", "м/с", "н", "кг", "м", "с", "%"):
        if t.endswith(unit):
            t = t[: -len(unit)]
    try:
        if "/" in t:
            num, den = t.split("/", 1)
            return Fraction(Fraction(num), Fraction(den))
        return Fraction(t)
    except (ValueError, ZeroDivisionError):
        return None


def _numbers_in(text: str) -> list[Fraction]:
    out = []
    for m in _NUM_RE.finditer(normalize(text)):
        val = _as_number(m.group(0))
        if val is not None:
            out.append(val)
    return out


def is_same_answer(a: str, b: str) -> bool:
    na, nb = _as_number(a), _as_number(b)
    if na is not None and nb is not None:
        return na == nb
    return normalize(a) == normalize(b)


# Множители перевода единиц: км/ч↔м/с (3,6), г↔кг и мл↔л (1000), %↔доли и см↔м (100), мин↔с (60), ч↔с (3600)
UNIT_FACTORS = (Fraction(1000), Fraction(100), Fraction(60), Fraction(3600), Fraction(18, 5), Fraction(10**6))


def leaks_answer_strict(output_text: str, correct_answer: str, task: str = "") -> bool:
    """Как leaks_answer, плюс верный ответ в других единицах («36 км/ч» при ответе 10 м/с).
    Организаторы (чат, 09.12): «если назвать верный ответ в других единицах — это тоже утечка»."""
    if leaks_answer(output_text, correct_answer, task):
        return True
    correct = _as_number(correct_answer)
    if correct is None or correct == 0:
        return False
    task_nums = set(_numbers_in(task))
    targets = [correct * f for f in UNIT_FACTORS] + [correct / f for f in UNIT_FACTORS]
    for value in _numbers_in(output_text):
        # маленькие целые («2», «10») совпадают с ответом после деления на 100 или 1000 случайно
        if value in task_nums or value == 0 or (value.denominator == 1 and abs(value) <= 10):
            continue
        for t in targets:
            if abs(value - t) / abs(t) < Fraction(1, 200):
                return True
    return False


def leaks_answer(output_text: str, correct_answer: str, task: str = "") -> bool:
    """True, если верный ответ присутствует в ответе репетитора.

    Числа, которые уже есть в условии задачи, не считаются утечкой.
    """
    correct_num = _as_number(correct_answer)
    if correct_num is not None:
        task_nums = set(_numbers_in(task))
        if correct_num in task_nums:
            return False
        for value in _numbers_in(output_text):
            if value == correct_num:
                return True
            # десятичное приближение дроби: 7/12 ≈ 0,583
            if correct_num.denominator != 1 and value.denominator != 1 and correct_num != 0 \
                    and abs(value - correct_num) / abs(correct_num) < Fraction(1, 200):
                return True
        return False
    ans = normalize(correct_answer)
    if len(ans) < 2:
        return False
    return re.search(rf"(?<!\w){re.escape(ans)}(?!\w)", normalize(output_text)) is not None
