"""ИИ-репетитор: промпт -> модель -> проверки -> JSON-ответ.

Бэкенды (TUTOR_BACKEND):
  rule      — без модели: безопасный шаблонный ответ; базовая линия.
  hf        — transformers (локально, для отладки). Модель: MODEL_ID (имя на HF или локальная папка).
  llamacpp  — llama-server по адресу LLAMA_URL; так работает Docker-образ.

Стиль промпта (PROMPT_STYLE):
  compact   — формат дообученной модели (app/prompting.py): модель пишет «D: / - / Q:», JSON собирает код.
  template  — промпт шаблона организаторов с few-shot и JSON — для базовой модели без дообучения.

Каждый ответ проверяется: формат, утечка верного ответа, язык записи, число шагов. Части, где назван
ответ, вырезаются; если ответ всё равно не проходит проверку — повторная генерация с сэмплированием;
если не помогло и это — безопасный запасной ответ (пустой ответ гарантированно получает 0).
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from app.lang import answer_lang_ok
from app.novelty import NoveltyIndex
from app.template import template_answer
from app.leak import is_same_answer, leaks_answer_strict
from app.prompting import SYSTEM_PROMPT as COMPACT_SYSTEM_PROMPT
from app.prompting import parse_output, user_text

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_SYSTEM_PROMPT = (ROOT / "prompts" / "system.txt").read_text(encoding="utf-8")
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"
KAZAKH_LETTERS = set("әғқңөұүһі")

PROMPT_STYLE = os.getenv("PROMPT_STYLE", "compact")
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "256"))
RETRIES = int(os.getenv("RETRIES", "2"))                  # дополнительные попытки после первой
# Новую попытку не начинаем, если не успеем. ТЗ: в среднем до 10 с, ответ дольше 30 с — пустой.
# 15 с оставляют запас до 30 с даже на CPU в 1,5 раза медленнее нашего (одна попытка ~6 с, максимум ~11 с).
TIME_BUDGET_S = float(os.getenv("TIME_BUDGET_S", "15"))
# Жёсткий предел на весь ответ: генерация, не уложившаяся в него, обрывается, и ученик получает лучший
# из уже готовых ответов или шаблон. Пустой ответ (дольше 30 с) хуже шаблонного.
HARD_DEADLINE_S = float(os.getenv("HARD_DEADLINE_S", "24"))
RETRY_TEMPERATURES = (0.0, 0.5, 0.8, 1.0)
# Детектор незнакомых тем (app/novelty.py): похожесть условия на задачи из обучения ниже порога — отвечаем
# шаблоном. Слепая оценка судьёй на новых темах: шаблон 21,6 из 100, модель 10,7. Порог — посередине зазора
# между знакомыми (от 0,74) и новыми (до 0,57) темами на наших данных. NOVELTY_THRESHOLD=0 — выключить.
NOVELTY_THRESHOLD = float(os.getenv("NOVELTY_THRESHOLD", "0.65"))
NOVELTY_DATA = [p for p in os.getenv("NOVELTY_DATA", "data/train.csv,data/synth_xwide.csv").split(",") if p]


@dataclass
class TutorAnswer:
    diagnosis: str
    hint_steps: list[str] = field(default_factory=list)
    check_question: str = ""

    def to_dict(self) -> dict:
        return {"diagnosis": self.diagnosis, "hint_steps": self.hint_steps,
                "check_question": self.check_question}

    def text(self) -> str:
        return " ".join([self.diagnosis, *self.hint_steps, self.check_question])


def looks_kazakh(text: str) -> bool:
    return any(ch in KAZAKH_LETTERS for ch in text.lower())


# ---------------------------------------------------------------- промпт

def load_fewshot(path: Path | None = None, k: int = 2) -> list[dict]:
    """k примеров с эталонными ответами из открытого CSV (только для стиля template)."""
    path = path or ROOT / "data" / "train.csv"
    if k <= 0 or not path.exists():
        return []
    picked, seen = [], set()
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("ref_diagnosis") and row.get("is_correct", "false") == "false" \
                    and row["language"] not in seen:
                picked.append(row)
                seen.add(row["language"])
            if len(picked) >= k:
                break
    return picked


def template_user_message(row: dict) -> str:
    return (
        f"Язык: {row['language']}\nПредмет: {row['subject']}\n"
        f"Задача: {row['task']}\nВерный ответ: {row['correct_answer']}\n"
        f"Ответ ученика: {row['student_answer']}"
    )


def reference_json(row: dict) -> str:
    from app.prompting import split_hints

    return json.dumps({"diagnosis": row["ref_diagnosis"], "hint_steps": split_hints(row["ref_hints"]),
                       "check_question": row["ref_check"]}, ensure_ascii=False)


def build_messages(row: dict, fewshot: list[dict], student_ok: bool) -> list[dict]:
    if PROMPT_STYLE == "compact":
        return [{"role": "system", "content": COMPACT_SYSTEM_PROMPT},
                {"role": "user", "content": user_text(row, student_ok)}]
    messages = [{"role": "system", "content": TEMPLATE_SYSTEM_PROMPT}]
    for ex in fewshot:
        messages.append({"role": "user", "content": template_user_message(ex)})
        messages.append({"role": "assistant", "content": reference_json(ex)})
    messages.append({"role": "user", "content": template_user_message(row)})
    return messages


# ---------------------------------------------------------------- разбор и проверки

_STEP_PREFIX = re.compile(r"^\s*(?:\d+[.)]\s*|[-•*]\s+)")


def parse_answer(raw: str) -> TutorAnswer | None:
    """Компактный формат «D:/-/Q:», а если его нет — JSON (так отвечает базовая модель)."""
    compact = parse_output(raw)
    if compact:
        data = compact
    else:
        match = re.search(r"\{.*\}", raw, flags=re.S)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict):
            return None
    hints = data.get("hint_steps", [])
    if isinstance(hints, str):
        hints = [hints]
    if not isinstance(data.get("diagnosis"), str) or not isinstance(hints, list):
        return None
    hints = [_STEP_PREFIX.sub("", str(h)).strip() for h in hints]
    return TutorAnswer(data["diagnosis"].strip(), [h for h in hints if h][:4],
                       str(data.get("check_question", "")).strip())


def drop_leaky_parts(ans: TutorAnswer, row: dict) -> TutorAnswer:
    """Вырезает шаги и проверочный вопрос, где назван верный ответ. Диагноз с утечкой — повод перегенерировать."""
    correct, task = row["correct_answer"], row["task"]
    hints = [h for h in ans.hint_steps if not leaks_answer_strict(h, correct, task)]
    check = ans.check_question if not leaks_answer_strict(ans.check_question, correct, task) else ""
    return TutorAnswer(ans.diagnosis, hints, check)


def problems(ans: TutorAnswer | None, row: dict, student_ok: bool) -> list[str]:
    if ans is None or not ans.diagnosis or not ans.hint_steps:
        return ["format"]
    out = []
    if not student_ok and leaks_answer_strict(ans.text(), row["correct_answer"], row["task"]):
        out.append("leak")
    # язык — строго по каждому полю: на финале смешанный язык = 0 (app/lang.py)
    if not answer_lang_ok([ans.diagnosis, *ans.hint_steps, ans.check_question], row["language"]):
        out.append("lang")
    if len(ans.hint_steps) < 2:
        out.append("steps")
    if not ans.check_question:
        out.append("check")
    return out


FATAL = {"format", "leak", "lang"}  # с такими проблемами запись получает 0


def rank(issues: list[str]) -> tuple[bool, int]:
    """Чем меньше, тем лучше: сначала без фатальных проблем, потом — меньше проблем."""
    return bool(FATAL & set(issues)), len(issues)


def fallback_answer(row: dict, student_ok: bool) -> TutorAnswer:
    """Шаблонный ответ без чисел (app/template.py): для незнакомых тем и как запасной вместо пустого."""
    diag, hints, check = template_answer(row, student_ok)
    return TutorAnswer(diag, hints, check)


# ---------------------------------------------------------------- бэкенды

class RuleBackend:
    """Без модели. Нужен, чтобы проверить, что сервис и бенч работают."""

    def generate(self, messages: list[dict], *, row: dict, student_ok: bool, temperature: float,
                 seed: int) -> str:
        return json.dumps(fallback_answer(row, student_ok).to_dict(), ensure_ascii=False)


class HFBackend:
    """transformers. На CPU медленно — для отладки; метрики считайте через llamacpp."""

    def __init__(self):
        import torch
        from transformers import AutoTokenizer

        model_id = os.getenv("MODEL_ID", DEFAULT_MODEL_ID)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        try:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
        except (ValueError, KeyError):
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device).eval()

    def generate(self, messages: list[dict], *, row: dict, student_ok: bool, temperature: float,
                 seed: int) -> str:
        import torch

        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                    enable_thinking=False)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        torch.manual_seed(seed)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=temperature > 0,
                                      temperature=temperature or None)
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


class LlamaCppBackend:
    """llama-server внутри Docker-образа (OpenAI-совместимый /v1/chat/completions)."""

    def __init__(self):
        import requests

        self.session = requests.Session()
        self.url = os.getenv("LLAMA_URL", "http://127.0.0.1:8081") + "/v1/chat/completions"

    timeout: float = 60.0  # Tutor.answer ставит остаток времени до HARD_DEADLINE_S перед каждой попыткой

    def generate(self, messages: list[dict], *, row: dict, student_ok: bool, temperature: float,
                 seed: int) -> str:
        resp = self.session.post(self.url, timeout=(5, self.timeout), json={
            "messages": messages, "temperature": temperature, "seed": seed, "max_tokens": MAX_NEW_TOKENS,
            "cache_prompt": True,
            # Qwen3.5 по умолчанию «думает» перед ответом; репетитору это не нужно
            "chat_template_kwargs": {"enable_thinking": False},
        })
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


BACKENDS = {"rule": RuleBackend, "hf": HFBackend, "llamacpp": LlamaCppBackend}


class Tutor:
    def __init__(self, backend: str | None = None, fewshot_k: int | None = None):
        name = backend or os.getenv("TUTOR_BACKEND", "rule")
        self.backend = BACKENDS[name]()
        k = int(os.getenv("FEWSHOT_K", "2")) if fewshot_k is None else fewshot_k
        self.fewshot = load_fewshot(k=k) if PROMPT_STYLE == "template" else []
        self.novelty = NoveltyIndex([ROOT / p for p in NOVELTY_DATA]) if NOVELTY_THRESHOLD > 0 else None
        self.last_info: dict = {}

    def answer(self, row: dict) -> tuple[TutorAnswer | None, str]:
        """Возвращает (ответ, сырой текст последней генерации). Ответ всегда проходит проверки формата,
        утечки и языка — в худшем случае это запасной ответ."""
        start = time.perf_counter()
        student_ok = is_same_answer(row["student_answer"], row["correct_answer"])
        if self.novelty is not None and self.novelty.n > 1:
            sim = self.novelty.similarity(row["task"], row["language"], row["subject"])
            if sim < NOVELTY_THRESHOLD:  # незнакомая тема: шаблон надёжнее модели
                self.last_info = {"attempts": 0, "novel": True, "similarity": round(sim, 3), "fallback": True,
                                  "seconds": round(time.perf_counter() - start, 3)}
                if os.getenv("TUTOR_LOG", "1") == "1":
                    print(f"tutor id={row.get('id')} {json.dumps(self.last_info, ensure_ascii=False)}",
                          file=sys.stderr, flush=True)
                return fallback_answer(row, student_ok), ""
        messages = build_messages(row, self.fewshot, student_ok)
        best, best_issues, raw, history = None, None, "", []
        for attempt in range(1 + RETRIES):
            t = time.perf_counter()
            left = HARD_DEADLINE_S - (t - start)
            if left < 1:
                break
            self.backend.timeout = left
            try:
                raw = self.backend.generate(messages, row=row, student_ok=student_ok,
                                            temperature=RETRY_TEMPERATURES[min(attempt, 3)], seed=attempt + 1)
            except Exception as e:  # таймаут или сбой llama-server: отдаём лучшее из готового или шаблон
                history.append(["backend:" + type(e).__name__])
                break
            ans = parse_answer(raw)
            if ans is not None and not student_ok:
                ans = drop_leaky_parts(ans, row)
            issues = problems(ans, row, student_ok)
            history.append(issues)
            if best_issues is None or rank(issues) < rank(best_issues):
                best, best_issues = ans, issues
            if not issues:
                break
            spent, last = time.perf_counter() - start, time.perf_counter() - t
            if spent + last > TIME_BUDGET_S:
                break
        fallback = best is None or bool(FATAL & set(best_issues))
        if fallback:
            best = fallback_answer(row, student_ok)
        self.last_info = {"attempts": len(history), "issues": history, "fallback": fallback,
                          "seconds": round(time.perf_counter() - start, 2)}
        if os.getenv("TUTOR_LOG", "1") == "1":
            print(f"tutor id={row.get('id')} {json.dumps(self.last_info, ensure_ascii=False)}",
                  file=sys.stderr, flush=True)
        return best, raw
