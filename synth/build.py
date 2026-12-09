"""Сборка и проверка синтетических данных.

  python -m synth.build --check                       # проверить все темы (по 200 вариантов)
  python -m synth.build --check --only physics        # только один предмет / модуль
  python -m synth.build --show "закон Ома для полной цепи"   # пример записей темы на обоих языках
  python -m synth.build --out data/synth.csv --per-topic 60 --seed 1

Проверки: тема новая (её нет в data/train.csv), условие и эталоны на нужном языке, ответ ученика
отличается от верного, в эталоне нет верного ответа (та же проверка app/leak.py, что в бенче),
2–4 шага, варианты условий не повторяются.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import pkgutil
import random
import sys
from collections import Counter
from pathlib import Path

from app.leak import is_same_answer, leaks_answer
from synth.core import TOPICS, Case, Topic

ROOT = Path(__file__).resolve().parent.parent
KZ = set("әғқңөұүһі")
COLUMNS = ["id", "subject", "level", "topic", "language", "task", "correct_answer", "student_answer",
           "is_correct", "error_type", "ref_diagnosis", "ref_hints", "ref_check"]


def load_topics(only: str = "") -> list[Topic]:
    import synth

    for mod in pkgutil.iter_modules(synth.__path__):
        if mod.name.startswith("topics_"):
            importlib.import_module(f"synth.{mod.name}")
    return [t for t in TOPICS if not only or only in (t.subject, t.module.split(".")[-1], t.name)]


def train_topics() -> set[str]:
    with (ROOT / "data" / "train.csv").open(encoding="utf-8") as f:
        return {r["topic"] for r in csv.DictReader(f)}


def kz(text: str) -> bool:
    return any(c in KZ for c in text.lower())


def text_problems(lang: str, texts, *, wrong: bool, answer: str, task: str) -> list[str]:
    diag, hints, check = texts
    out = []
    if not diag.strip() or not check.strip():
        out.append("пустой диагноз/вопрос")
    if not 2 <= len(hints) <= 4 or any(not h.strip() or "|" in h.replace("|z|", "") for h in hints):
        out.append(f"шагов {len(hints)} (нужно 2–4, без символа '|')")
    full = " ".join([diag, *hints, check])
    if (lang == "kk") != kz(full):
        out.append(f"язык эталона не {lang}")
    if wrong and leaks_answer(full, answer, task):
        out.append("в эталоне назван верный ответ")
    return out


def error_problems(case: Case, e) -> list[str]:
    if is_same_answer(e.student, case.answer):
        return [f"{e.code}: ответ ученика совпал с верным"]
    # ответ ученика «−6,66» при верном «6,66»: цитата ответа ученика содержит верный ответ как подстроку,
    # и строгая проверка утечек жюри может засчитать это как утечку
    if case.answer.lstrip("−-") == e.student.lstrip("−-"):
        return [f"{e.code}: ответ ученика отличается от верного только знаком"]
    out = []
    for lang in ("ru", "kk"):
        out += [f"{e.code}/{lang}: {p}" for p in
                text_problems(lang, getattr(e, lang), wrong=True, answer=case.answer, task=case.task[lang])]
    return out


def case_problems(case: Case) -> list[str]:
    out = []
    for lang in ("ru", "kk"):
        task = case.task.get(lang, "")
        if not task.strip():
            out.append(f"нет условия {lang}")
        elif (lang == "kk") != kz(task):
            out.append(f"условие не на {lang}")
    if not case.errors:
        out.append("нет ни одной ошибки")
    for e in case.errors:
        out += error_problems(case, e)
    for lang in ("ru", "kk"):
        out += [f"ok/{lang}: {p}" for p in
                text_problems(lang, case.ok[lang], wrong=False, answer=case.answer, task=case.task[lang])]
    return out


def check(topics: list[Topic], n: int = 200) -> bool:
    existing, names = train_topics(), Counter(t.name for t in topics)
    all_ok = True
    for t in topics:
        rng = random.Random(0)
        probs, tasks, codes, crashes = Counter(), set(), Counter(), 0
        for _ in range(n):
            try:
                case = t.gen(rng)
            except Exception as exc:  # noqa: BLE001
                crashes += 1
                probs[f"исключение: {type(exc).__name__}: {exc}"] += 1
                continue
            tasks.add(case.task["ru"])
            codes.update(e.code for e in case.errors)
            for p in case_problems(case):
                probs[p.split(":")[0] + ":" + p.split(":", 1)[1] if ":" in p else p] += 1
        if t.name in existing:
            probs["тема уже есть в train.csv"] += n
        if names[t.name] > 1:
            probs["дубль названия темы"] += n
        if len(tasks) < min(n, 40) * 0.5:
            probs[f"мало разных условий: {len(tasks)}"] += n
        # «только знаком» — не ошибка темы: сборка просто не берёт такую ошибку ученика (в данных
        # организаторов таких ответов нет ни одного)
        bad = sum(c for p, c in probs.items() if "только знаком" not in p)
        status = "OK " if not bad else "ERR"
        all_ok &= not bad
        print(f"{status} {t.subject:11s} {t.name:55s} условий {len(tasks):3d}  ошибки {dict(codes)}")
        for p, c in probs.most_common(6):
            print(f"      {c:4d} × {p}")
    print(f"\nтем: {len(topics)}, по предметам: {dict(Counter(t.subject for t in topics))}")
    return all_ok


def show(topics: list[Topic], name: str) -> None:
    t = next(t for t in topics if t.name == name)
    case = t.gen(random.Random(1))
    for lang in ("ru", "kk"):
        print(f"\n[{lang}] {case.task[lang]}\n  верный ответ: {case.answer}")
        for e in case.errors:
            d, h, q = getattr(e, lang)
            print(f"  -- {e.code}: ученик {e.student}\n     D: {d}\n     H: {' | '.join(h)}\n     Q: {q}")
        d, h, q = case.ok[lang]
        print(f"  -- верно\n     D: {d}\n     H: {' | '.join(h)}\n     Q: {q}")


def build(topics: list[Topic], per_topic: int, seed: int, p_correct: float) -> list[dict]:
    rng = random.Random(seed)
    rows, next_id = [], 100001
    for t in topics:
        made, tries, seen = 0, 0, set()
        while made < per_topic and tries < per_topic * 30:
            tries += 1
            case = t.gen(rng)
            lang = "ru" if made % 2 == 0 else "kk"
            # плохие ошибки отбрасываем по одной, задачу — только если сломана она сама
            case.errors = [e for e in case.errors if not error_problems(case, e)]
            if case.task[lang] in seen or not case.errors or case_problems(case):
                continue
            seen.add(case.task[lang])
            if rng.random() < p_correct:
                student, err, texts = case.answer, "", case.ok[lang]
            else:
                e = case.errors[rng.randrange(len(case.errors))]
                student, err, texts = e.student, e.code, getattr(e, lang)
            diag, hints, chk = texts
            rows.append({"id": next_id, "subject": t.subject, "level": case.level or t.level, "topic": t.name,
                         "language": lang, "task": case.task[lang], "correct_answer": case.answer,
                         "student_answer": student, "is_correct": "true" if not err else "false",
                         "error_type": err, "ref_diagnosis": diag, "ref_hints": " | ".join(hints),
                         "ref_check": chk})
            next_id += 1
            made += 1
        if made < per_topic:
            print(f"!! {t.name}: собрано {made} из {per_topic}", file=sys.stderr)
    return rows


PAIR_COLUMNS = ["subject", "topic", "kind", "ru_diagnosis", "ru_hints", "ru_check",
                "kk_diagnosis", "kk_hints", "kk_check"]


def build_pairs(topics: list[Topic], per_topic: int, seed: int) -> list[dict]:
    """Параллельные пары «разбор по-русски — тот же разбор по-казахски» для вспомогательной задачи перевода.
    Каждый эталон в генераторах написан на двух языках для одной и той же задачи; пары без повторов."""
    rng = random.Random(seed)
    rows, seen = [], set()
    for t in topics:
        for _ in range(per_topic):
            case = t.gen(rng)
            options = [(e.code, e.ru, e.kk) for e in case.errors if not error_problems(case, e)]
            options.append(("ok", case.ok["ru"], case.ok["kk"]))
            for kind, ru, kk in options:
                key = (ru[0], tuple(ru[1]), ru[2])
                if key in seen or text_problems("ru", ru, wrong=False, answer="", task="") \
                        or text_problems("kk", kk, wrong=False, answer="", task=""):
                    continue
                seen.add(key)
                rows.append({"subject": t.subject, "topic": t.name, "kind": kind,
                             "ru_diagnosis": ru[0], "ru_hints": " | ".join(ru[1]), "ru_check": ru[2],
                             "kk_diagnosis": kk[0], "kk_hints": " | ".join(kk[1]), "kk_check": kk[2]})
    return rows


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--pairs", default="", help="CSV с параллельными ru–kk эталонами (задача перевода)")
    p.add_argument("--check", action="store_true")
    p.add_argument("--only", default="", help="предмет, модуль (topics_math) или название темы")
    p.add_argument("--exclude", default="", help="названия тем через запятую, которые не брать")
    p.add_argument("--show", default="")
    p.add_argument("--out", default="")
    p.add_argument("--per-topic", type=int, default=60)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--p-correct", type=float, default=0.3)
    args = p.parse_args()

    topics = load_topics(args.only)
    excluded = {x.strip() for x in args.exclude.split(",") if x.strip()}
    topics = [t for t in topics if t.name not in excluded]
    if args.show:
        show(topics, args.show)
    if args.check:
        sys.exit(0 if check(topics) else 1)
    if args.pairs:
        pairs = build_pairs(topics, args.per_topic, args.seed)
        with (ROOT / args.pairs).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=PAIR_COLUMNS, lineterminator="\n")
            w.writeheader()
            w.writerows(pairs)
        print(f"{args.pairs}: {len(pairs)} пар, тем {len(topics)}")
    if args.out:
        rows = build(topics, args.per_topic, args.seed, args.p_correct)
        with (ROOT / args.out).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(f"{args.out}: {len(rows)} записей, тем {len(topics)}, "
              f"языки {dict(Counter(r['language'] for r in rows))}, "
              f"верных {sum(r['is_correct'] == 'true' for r in rows)}")


if __name__ == "__main__":
    main()
