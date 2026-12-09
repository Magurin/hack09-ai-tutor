"""Скорость генерации в токенах в секунду — так, как её считает жюри (ТЗ, «Оптимизация модели»).

Жюри: токены в каждом ответе считаются токенизатором Qwen3.5 и делятся на время ответа;
итог — медиана по записям, которые прошли проверки и получили от судьи больше 0.

Здесь: берём ответы и время из bench_results.json (его пишет bench/run_bench.py),
токены считаем тем же словарём, что в модели, — через /tokenize у llama-server внутри
запущенного контейнера. Записи с битым JSON и утечкой не учитываются (приближение к «> 0 у судьи»).

  python -m bench.speed --container tutor            # после make docker-bench
  python -m bench.speed --container tutor --label "base q8_0, fewshot=2"

Какой именно текст токенизирует жюри (весь JSON или три поля), в ТЗ не сказано,
поэтому печатаем оба варианта.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

# выполняется внутри контейнера: читает список строк из stdin, печатает число токенов каждой
_IN_CONTAINER = (
    "import sys, json, requests\n"
    "texts = json.load(sys.stdin)\n"
    "url = 'http://127.0.0.1:8081/tokenize'\n"
    "print(json.dumps([len(requests.post(url, json={'content': t, 'add_special': False},"
    " timeout=60).json()['tokens']) for t in texts]))\n"
)


def count_tokens(container: str, texts: list[str]) -> list[int]:
    proc = subprocess.run(
        ["docker", "exec", "-i", container, "python3", "-c", _IN_CONTAINER],
        input=json.dumps(texts, ensure_ascii=True).encode("utf-8"),
        capture_output=True, timeout=600)
    if proc.returncode != 0:
        sys.exit("Не удалось посчитать токены в контейнере:\n" + proc.stderr.decode("utf-8", "replace"))
    return json.loads(proc.stdout.decode("utf-8"))


def pct(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="bench_results.json")
    p.add_argument("--container", default="tutor", help="имя запущенного контейнера с решением")
    p.add_argument("--label", default="", help="подпись прогона для таблицы экспериментов")
    p.add_argument("--out", default="", help="дописать строку JSON с итогами в этот файл")
    args = p.parse_args()

    data = json.loads(Path(args.results).read_text(encoding="utf-8"))
    rows = [a for a in data["answers"]
            if a["answer"] and a["answer"]["diagnosis"] and a["answer"]["hint_steps"] and not a["leak"]]
    if not rows:
        sys.exit("Нет ни одного засчитанного ответа — считать нечего.")

    as_json = [json.dumps(a["answer"], ensure_ascii=False) for a in rows]
    as_text = [" ".join([a["answer"]["diagnosis"], *a["answer"]["hint_steps"],
                         a["answer"]["check_question"]]) for a in rows]
    counts = count_tokens(args.container, as_json + as_text)
    n_json, n_text = counts[:len(rows)], counts[len(rows):]
    lat = [a["latency"] for a in rows]

    tps_json = [n / t for n, t in zip(n_json, lat)]
    tps_text = [n / t for n, t in zip(n_text, lat)]
    summary = {
        "label": args.label,
        "records_total": len(data["answers"]),
        "records_counted": len(rows),
        "tps_median_json": round(statistics.median(tps_json), 2),
        "tps_median_text": round(statistics.median(tps_text), 2),
        "tokens_median_json": statistics.median(n_json),
        "tokens_median_text": statistics.median(n_text),
        "latency_median_s": round(statistics.median(lat), 2),
        "latency_mean_s": round(statistics.mean(lat), 2),
        "latency_p95_s": round(pct(lat, 0.95), 2),
        "latency_max_s": round(max(lat), 2),
    }

    print(f"=== СКОРОСТЬ{' — ' + args.label if args.label else ''} ===")
    print(f"Учтено записей:           {summary['records_counted']} из {summary['records_total']}")
    print(f"Токенов/с, медиана:       {summary['tps_median_json']} (весь JSON) | "
          f"{summary['tps_median_text']} (только текст полей)")
    print(f"Токенов в ответе, медиана: {summary['tokens_median_json']:.0f} (JSON) | "
          f"{summary['tokens_median_text']:.0f} (текст)")
    print(f"Время ответа:             медиана {summary['latency_median_s']} с, среднее "
          f"{summary['latency_mean_s']} с, p95 {summary['latency_p95_s']} с, макс {summary['latency_max_s']} с")

    if args.out:
        with Path(args.out).open("a", encoding="utf-8") as f:
            f.write(json.dumps(summary, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
