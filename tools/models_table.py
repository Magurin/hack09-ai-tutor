"""Сводная таблица оценок всех моделей на check.csv (по summary.json из tools/kaggle_eval.py).

  python tools/models_table.py            # таблица в консоль
  python tools/models_table.py --md reports/models.md
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def collect() -> list[dict]:
    rows = []
    for f in sorted((ROOT / "kaggle" / "_out").glob("ev-*/summary.json")):
        name = f.parent.name[3:]
        if name.endswith(("-speed", "-nonov")):
            continue
        check = json.loads(f.read_text(encoding="utf-8")).get("check") or {}
        if "ref_score" not in check:
            continue
        lang = dict(re.findall(r"lang=(kk|ru) ([\d.]+)", check["ref_detail"]))
        rows.append({"model": name, "ref": check["ref_score"], "kk": float(lang["kk"]), "ru": float(lang["ru"]),
                     "json": check["json_ok"], "leak": check["leak"], "lang": check["lang_ok"],
                     "avg_s": check["latency_avg_s"], "tps": check.get("tps_median_json")})
    return sorted(rows, key=lambda r: (-r["ref"], -r["kk"]))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--md", default="")
    args = p.parse_args()
    rows = collect()
    head = "| Модель | Близость к эталону | kk | ru | JSON | Утечки | Язык | Среднее время, с | Ток/с |"
    lines = [head, "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        tps = f"{r['tps']:.1f}" if r["tps"] else "—"
        lines.append(f"| {r['model']} | {r['ref']:.1f} | {r['kk']:.1f} | {r['ru']:.1f} | {r['json']:.0%} | "
                     f"{r['leak']:.0%} | {r['lang']:.0%} | {r['avg_s']:.2f} | {tps} |")
    text = "\n".join(lines)
    if args.md:
        Path(args.md).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
