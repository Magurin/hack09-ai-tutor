"""Таблица результатов всех оценённых моделей (_runs/*/summary.json) по формуле автоматической оценки жюри.

  python tools/leaderboard.py

Качество  = 0,8 · check + 0,2 · новые темы  — в закрытом наборе 400 задач на знакомые темы и 100 на новые.
Балл      = 0,35 · качество + 15 · (ток/с ÷ лучшие ток/с в таблице)  — как в ТЗ, максимум 50.

Оговорки: «качество» здесь — близость к эталону (bench/ref_score.py), а не оценка LLM-судьи; лучшая
скорость берётся среди наших вариантов, а не среди команд. Таблица годится для сравнения вариантов
между собой, а не как прогноз итогового балла.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def tok_s(v: dict) -> float | None:
    try:
        return float(str(v.get("tok_s", "")).split()[0])
    except (ValueError, IndexError):
        return None


def run_info(model_path: str) -> dict:
    """Время обучения и железо — из run_report.json рядом с моделью (на уровень-два выше gguf/)."""
    p = (ROOT / model_path).resolve()
    for d in (p.parent, p.parent.parent, p.parent.parent.parent):
        f = d / "run_report.json"
        if f.exists():
            r = json.loads(f.read_text(encoding="utf-8"))
            gpu = (r.get("env", {}).get("gpus") or ["?"])[0].replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "")
            return {"train_min": r.get("steps", {}).get("train", 0) / 60, "total_min": r.get("elapsed_s", 0) / 60,
                    "epochs": r.get("config", {}).get("EPOCHS") or (r.get("train", {}).get("log") or [{}])[-1].get("epoch"),
                    "gpu": gpu}
    return {}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    rows = []
    for f in sorted((ROOT / "_runs").glob("*/summary.json")):
        s = json.loads(f.read_text(encoding="utf-8"))
        c, h = s.get("check", {}), s.get("holdout_physics", {})
        if c.get("ref_score") is None or h.get("ref_score") is None:
            continue
        quality = 0.8 * c["ref_score"] + 0.2 * h["ref_score"]
        zero = 1 - min(c["json_ok"], c["lang_ok"], 1 - c["leak"])  # доля заведомых нулей на check
        rows.append({"name": s["name"], "check": c["ref_score"], "new": h["ref_score"], "quality": quality,
                     "tps": tok_s(c), "lat": max(c["latency_avg_s"], h["latency_avg_s"]), "zero": zero,
                     "mb": s.get("size_mb"), "fb": s.get("service", {}).get("fallbacks", 0),
                     **run_info(s.get("model", ""))})
    best = max((r["tps"] or 0) for r in rows) if rows else 0
    for r in rows:
        r["score"] = 0.35 * r["quality"] + (15 * r["tps"] / best if r["tps"] and best else 0)
    rows.sort(key=lambda r: -r["score"])
    print(f"{'модель':20s} {'балл':>6s} {'качество':>9s} {'check':>6s} {'новые':>6s} {'ток/с':>6s} "
          f"{'с/ответ':>8s} {'нули':>5s} {'МБ':>5s}  {'обучение':>8s} {'всего':>6s}  где")
    for r in rows:
        slow = " !" if r["lat"] > 10 else ""
        print(f"{r['name']:20s} {r['score']:6.1f} {r['quality']:9.1f} {r['check']:6.1f} {r['new']:6.1f} "
              f"{r['tps'] or 0:6.1f} {r['lat']:7.1f}{slow:2s} {r['zero']:5.0%} {r['mb'] or 0:5d}  "
              f"{r.get('train_min', 0):6.0f}мин {r.get('total_min', 0):4.0f}мин  {r.get('gpu', '?')}")
    if any(r["lat"] > 10 for r in rows):
        print("\n! — среднее время ответа выше лимита 10 с (замер мог идти при загруженной машине)")


if __name__ == "__main__":
    main()
