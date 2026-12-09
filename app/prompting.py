"""Формат диалога с моделью — один и тот же при дообучении (kaggle/train.py) и в сервисе (app/tutor.py).

Модель пишет компактный текст, а JSON из него собирает код:

    D: диагноз
    - шаг
    - шаг
    Q: проверочный вопрос

Так модель не тратит токены на кавычки и скобки JSON и не может «сломать» формат.
Модуль без зависимостей: kaggle/train.py встраивает его в Kaggle-скрипт как есть.
"""

from __future__ import annotations

import os
import re

PROMPT_VERSION = int(os.getenv("PROMPT_VERSION", "1"))

SYSTEM_PROMPT = (
    "Ты — репетитор по математике, физике, химии и информатике. Никогда не называй верный ответ. "
    "Пиши на языке записи (kk — по-казахски, ru — по-русски) строго в формате:\n"
    "D: в чём ошибка ученика\n- шаг к решению\n- шаг к решению\nQ: проверочный вопрос"
)


def user_text(row: dict, student_correct: bool, version: int | None = None) -> str:
    """Сообщение пользователя. Верен ли ответ ученика, определяет код, а не модель.

    Версия промпта (PROMPT_VERSION) должна совпадать при обучении и в сервисе:
      1 — подписи полей по-русски для обоих языков;
      2 — для казахских записей в конце добавлена инструкция на казахском: маленькой модели так
          проще включить нужный язык, чем по метке «Язык: kk».
    """
    version = PROMPT_VERSION if version is None else version
    text = (
        f"Язык: {row['language']}\n"
        f"Предмет: {row['subject']}\n"
        f"Задача: {str(row['task']).strip()}\n"
        f"Верный ответ: {str(row['correct_answer']).strip()}\n"
        f"Ответ ученика: {str(row['student_answer']).strip()}\n"
        f"Ответ ученика верный: {'да' if student_correct else 'нет'}"
    )
    if version >= 2 and row["language"] == "kk":
        text += "\nЖауапты қазақ тілінде жаз."
    return text


def translate_text(ru_target: str) -> str:
    """Вспомогательная задача при обучении: перевести готовый разбор с русского на казахский.
    В сервисе не используется; подтягивает слабый казахский к сильному русскому."""
    return "Переведи разбор на казахский язык, сохрани формат.\nЖауапты қазақ тілінде жаз.\n" + ru_target


def split_hints(text: str) -> list[str]:
    """Шаги в CSV разделены « | ». Простой split('|') ломает шаги с модулем: |ΔH|, |z|."""
    return [h.strip() for h in re.split(r"\s+\|\s+", str(text)) if h.strip()]


def target_text(diagnosis: str, hints: list[str], check: str) -> str:
    lines = [f"D: {diagnosis.strip()}"] + [f"- {h.strip()}" for h in hints] + [f"Q: {check.strip()}"]
    return "\n".join(lines)


def target_from_row(row: dict) -> str:
    return target_text(row["ref_diagnosis"], split_hints(row["ref_hints"]), row["ref_check"])


def parse_output(text: str) -> dict | None:
    """Компактный текст модели -> {diagnosis, hint_steps, check_question}; None, если формат сломан."""
    diagnosis, hints, check = "", [], ""
    for line in str(text).splitlines():
        line = line.strip()
        if line.startswith("D:"):
            diagnosis = diagnosis or line[2:].strip()
        elif line.startswith("Q:"):
            check = check or line[2:].strip()
        elif line.startswith(("- ", "• ")):
            hints.append(line[2:].strip())
    hints = [h for h in hints if h]
    if not diagnosis or not hints:
        return None
    return {"diagnosis": diagnosis, "hint_steps": hints, "check_question": check}
