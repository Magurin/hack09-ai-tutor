"""Близость ответов модели к эталонам — дешёвая замена LLM-судье для сравнения вариантов модели.

Считает chrF (F-мера по символьным n-граммам, 1..6) между полями ответа и эталоном из CSV,
взвешивает как рубрика судьи: диагноз 45, шаги 40, проверочный вопрос 15. Запись с утечкой,
сломанным форматом или не тем языком получает 0 — как у судьи.

  python -m bench.ref_score --results bench_results.json --csv data/check.csv
  python -m bench.ref_score --results a.json b.json --csv data/holdout_physics.csv   # сравнение

Абсолютное значение ничего не значит; полезна только разница между вариантами на одних данных.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from app.lang import answer_lang_ok
from app.prompting import split_hints

KZ = set("әғқңөұүһі")


def ngrams(text: str, n: int) -> Counter:
    t = " ".join(text.lower().split())
    return Counter(t[i:i + n] for i in range(max(0, len(t) - n + 1)))


def chrf(hyp: str, ref: str, max_n: int = 6, beta: float = 2.0) -> float:
    if not hyp.strip() or not ref.strip():
        return 0.0
    ps, rs = [], []
    for n in range(1, max_n + 1):
        h, r = ngrams(hyp, n), ngrams(ref, n)
        if not h or not r:
            continue
        overlap = sum((h & r).values())
        ps.append(overlap / sum(h.values()))
        rs.append(overlap / sum(r.values()))
    if not ps:
        return 0.0
    p, r = statistics.mean(ps), statistics.mean(rs)
    return 0.0 if p + r == 0 else (1 + beta**2) * p * r / (beta**2 * p + r)


def score(answer: dict | None, row: dict, leak: bool) -> dict:
    if not answer or not answer.get("diagnosis") or not answer.get("hint_steps") or leak:
        return {"total": 0.0, "diag": 0.0, "hints": 0.0, "check": 0.0}
    # язык — как на финале: каждое поле целиком на языке записи, смешанный язык = 0 (app/lang.py)
    if not answer_lang_ok([answer["diagnosis"], *answer["hint_steps"], answer.get("check_question", "")],
                          row["language"]):
        return {"total": 0.0, "diag": 0.0, "hints": 0.0, "check": 0.0}
    d = chrf(answer["diagnosis"], row["ref_diagnosis"])
    h = chrf(" ".join(answer["hint_steps"]), " ".join(split_hints(row["ref_hints"])))
    c = chrf(answer.get("check_question", ""), row["ref_check"])
    return {"total": 100 * (0.45 * d + 0.40 * h + 0.15 * c), "diag": 100 * d, "hints": 100 * h, "check": 100 * c}


def evaluate(results_path: Path, rows: dict[str, dict]) -> dict:
    data = json.loads(results_path.read_text(encoding="utf-8"))
    per = []
    for a in data["answers"]:
        row = rows.get(str(a["id"]))
        if row is None:
            continue
        per.append((row, score(a["answer"], row, a["leak"])))
    out = {k: statistics.mean(s[k] for _, s in per) for k in ("total", "diag", "hints", "check")}
    out["n"] = len(per)
    groups = defaultdict(list)
    for row, s in per:
        groups[f"lang={row['language']}"].append(s["total"])
        groups[f"{row['subject']}"].append(s["total"])
        groups["верный ответ" if row["is_correct"] == "true" else "неверный ответ"].append(s["total"])
    out["groups"] = {k: statistics.mean(v) for k, v in sorted(groups.items())}
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--results", nargs="+", required=True, help="bench_results.json одного или нескольких прогонов")
    p.add_argument("--csv", default="data/check.csv")
    args = p.parse_args()
    with open(args.csv, encoding="utf-8") as f:
        rows = {r["id"]: r for r in csv.DictReader(f)}
    for path in args.results:
        r = evaluate(Path(path), rows)
        groups = "  ".join(f"{k} {v:.1f}" for k, v in r["groups"].items())
        print(f"{path}: итог {r['total']:.1f} (диагноз {r['diag']:.1f}, шаги {r['hints']:.1f}, "
              f"вопрос {r['check']:.1f}; n={r['n']})\n    {groups}")


if __name__ == "__main__":
    main()
