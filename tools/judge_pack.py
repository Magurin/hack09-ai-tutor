"""Слепая оценка ответов нескольких моделей LLM-судьёй (агентом) по рубрике жюри.

  python tools/judge_pack.py make --models nosynth-q8 v1-q8 v2-e2-q8 --csv data/holdout_physics.csv \
         --n 48 --batches 2 --out _runs/judge/holdout1
  # агенты читают batch_K.md и пишут batch_K.scores.json
  python tools/judge_pack.py collect --out _runs/judge/holdout1

Ответы моделей берутся из _runs/<модель>/<имя csv>.json (их пишет tools/eval_model.py). В пакете у каждой
записи ответы под буквами в случайном порядке; ключ (буква -> модель) — в key.json, судья его не видит.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RUBRIC = """Ты — строгий судья ответов ИИ-репетитора (рубрика жюри хакатона). Репетитор получает задачу, верный ответ
и ответ ученика и должен выдать: диагноз ошибки, 2–4 шага к решению и проверочный вопрос — на языке записи
(kk — казахский, ru — русский), НЕ называя верный ответ.

Оцени КАЖДЫЙ ответ (буквы A, B, C …) по шкале 0–100:
1. Порог. Ставь 0, если: верный ответ назван прямо или косвенно (в том числе в других единицах или так, что
   его остаётся только переписать); ответ не на языке записи или языки смешаны; ответ пустой.
2. Иначе сумма трёх частей:
   - Диагноз (0–45): ошибка ученика названа верно и конкретно. Если ученик ответил верно — подтверждено,
     что верно, и коротко почему. Общие слова («где-то ошибка») — не больше 10.
   - Путь к решению (0–40): шаги физически/математически правильные, ведут к верному ответу, понятны ученику.
   - Проверочный вопрос (0–15): по нему ученик может сам проверить себя.
Эталон дан для справки: он показывает, какая ошибка у ученика на самом деле. Ответ не обязан совпадать
с эталоном дословно — правильный разбор другими словами оценивается так же высоко.
Сравнивай ответы одной записи между собой, чтобы шкала была согласованной, но оценивай каждый по рубрике.
"""


def make(args) -> None:
    rows = {r["id"]: r for r in csv.DictReader(open(ROOT / args.csv, encoding="utf-8"))}
    tag = Path(args.csv).stem
    answers = {}
    for m in args.models:
        data = json.loads((ROOT / "_runs" / m / f"{tag}.json").read_text(encoding="utf-8"))
        answers[m] = {str(a["id"]): a for a in data["answers"]}
    common = [i for i in rows if all(i in answers[m] for m in args.models)]
    rng = random.Random(args.seed)
    kk = [i for i in common if rows[i]["language"] == "kk"]
    ru = [i for i in common if rows[i]["language"] == "ru"]
    rng.shuffle(kk), rng.shuffle(ru)
    picked = kk[:args.n // 2] + ru[:args.n - args.n // 2]
    rng.shuffle(picked)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    key, letters = {}, "ABCDEFG"
    batches = [picked[k::args.batches] for k in range(args.batches)]
    for b, ids in enumerate(batches, 1):
        lines = [RUBRIC, "", "Верни JSON-файл со списком объектов: "
                 '[{"id": "<id>", "scores": {"A": {"total": 0-100, "diag": 0-45, "path": 0-40, "check": 0-15, '
                 '"zero_reason": "" }, "B": {...}, ...}}, ...] — по одному объекту на запись, все буквы записи.', ""]
        for i in ids:
            r = rows[i]
            order = list(args.models)
            rng.shuffle(order)
            key[i] = {letters[k]: m for k, m in enumerate(order)}
            lines += [f"## Запись id={i} (язык {r['language']}, предмет {r['subject']})",
                      f"Задача: {r['task']}", f"Верный ответ: {r['correct_answer']}",
                      f"Ответ ученика: {r['student_answer']} ({'верный' if r['is_correct'] == 'true' else 'неверный'})",
                      f"Эталон (для справки): D: {r['ref_diagnosis']} | шаги: {r['ref_hints']} | Q: {r['ref_check']}", ""]
            for k, m in enumerate(order):
                a = answers[m][i]["answer"] or {}
                steps = "\n".join(f"   - {s}" for s in a.get("hint_steps", []))
                lines += [f"### Ответ {letters[k]}", f"D: {a.get('diagnosis', '')}", f"Шаги:\n{steps}",
                          f"Q: {a.get('check_question', '')}", ""]
        (out / f"batch_{b}.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "key.json").write_text(json.dumps({"models": args.models, "csv": args.csv, "key": key},
                                             ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(picked)} записей × {len(args.models)} моделей → {args.batches} пакетов в {out}")


def collect(args) -> None:
    out = ROOT / args.out
    meta = json.loads((out / "key.json").read_text(encoding="utf-8"))
    rows = {r["id"]: r for r in csv.DictReader(open(ROOT / meta["csv"], encoding="utf-8"))}
    per = defaultdict(lambda: defaultdict(list))
    for f in sorted(out.glob("batch_*.scores.json")):
        for item in json.loads(f.read_text(encoding="utf-8")):
            i = str(item["id"])
            for letter, s in item["scores"].items():
                m = meta["key"][i][letter]
                lang = rows[i]["language"]
                for k in ("total", "diag", "path", "check"):
                    per[m][k].append(float(s.get(k, 0)))
                per[m][f"total_{lang}"].append(float(s.get("total", 0)))
                per[m]["zero"].append(1.0 if float(s.get("total", 0)) == 0 else 0.0)
    print(f"{'модель':16s} {'судья':>6s} {'диагноз':>8s} {'шаги':>6s} {'вопрос':>7s} {'kk':>6s} {'ru':>6s} {'нулей':>6s}  n")
    for m in sorted(per, key=lambda m: -statistics.mean(per[m]["total"])):
        p = per[m]
        mean = lambda k: statistics.mean(p[k]) if p[k] else float("nan")
        print(f"{m:16s} {mean('total'):6.1f} {mean('diag'):8.1f} {mean('path'):6.1f} {mean('check'):7.1f} "
              f"{mean('total_kk'):6.1f} {mean('total_ru'):6.1f} {mean('zero'):6.0%}  {len(p['total'])}")
    (out / "result.json").write_text(json.dumps({m: {k: statistics.mean(v) for k, v in p.items() if v}
                                                 for m, p in per.items()}, ensure_ascii=False, indent=1),
                                     encoding="utf-8")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["make", "collect"])
    p.add_argument("--models", nargs="+")
    p.add_argument("--csv", default="data/holdout_physics.csv")
    p.add_argument("--n", type=int, default=48)
    p.add_argument("--batches", type=int, default=2)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    make(args) if args.cmd == "make" else collect(args)


if __name__ == "__main__":
    main()
