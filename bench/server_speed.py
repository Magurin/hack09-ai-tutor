"""Замер скорости llama-server с разными флагами — внутри Docker-образа, в лимитах ТЗ.

Запускает llama-server с заданной моделью и флагами, прогоняет N записей и считает скорость так же,
как жюри: токены ответа / время ответа, медиана по записям. Сравнивает тексты с эталонным прогоном:
спекулятивное декодирование при temperature=0 не должно менять ответы.

  docker run --rm --cpuset-cpus=0-3 --cpus=4 --memory=8g -v "S:/hack_09:/work" --entrypoint bash ai-tutor:dev \
    -c "cd /work && python3 -m bench.server_speed --model /opt/models/base.gguf --rows 20 \
        --config base='' --config mtp='--spec-type draft-mtp'"
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shlex
import signal
import statistics
import subprocess
import time
from pathlib import Path

import requests

from app.leak import is_same_answer

ROOT = Path(__file__).resolve().parent.parent


def start(model: str, flags: str, port: int) -> subprocess.Popen:
    cmd = ["llama-server", "-m", model, "--host", "127.0.0.1", "--port", str(port), "-t", "4", "-c", "4096",
           "--log-disable", *shlex.split(flags)]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < 120:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server упал: {' '.join(cmd)}\n{proc.stderr.read().decode()[-3000:]}")
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=1).status_code == 200:
                return proc
        except requests.RequestException:
            pass
        time.sleep(0.3)
    raise RuntimeError("llama-server не запустился за 120 с")


def run(rows: list[dict], port: int, style: str) -> list[dict]:
    os.environ["PROMPT_STYLE"] = style
    from app import tutor  # стиль промпта читается при импорте

    fewshot = tutor.load_fewshot(k=2) if style == "template" else []
    out = []
    for row in rows:
        ok = is_same_answer(row["student_answer"], row["correct_answer"])
        msgs = tutor.build_messages(row, fewshot, ok)
        t = time.perf_counter()
        r = requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", timeout=120, json={
            "messages": msgs, "temperature": 0, "max_tokens": 256, "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False}}).json()
        dt = time.perf_counter() - t
        text = r["choices"][0]["message"]["content"]
        out.append({"id": row["id"], "dt": dt, "tokens": r["usage"]["completion_tokens"], "text": text,
                    "prompt_tokens": r["usage"]["prompt_tokens"], "timings": r.get("timings", {})})
    return out


def summary(label: str, res: list[dict], ref: list[dict] | None) -> dict:
    tps = [r["tokens"] / r["dt"] for r in res]
    same = sum(a["text"] == b["text"] for a, b in zip(res, ref)) if ref else len(res)
    acc = [r["timings"].get("draft_n_accepted", 0) / max(1, r["timings"].get("draft_n", 0))
           for r in res if r["timings"].get("draft_n")]
    s = {"label": label, "tok_s_median": round(statistics.median(tps), 2),
         "latency_mean_s": round(statistics.mean(r["dt"] for r in res), 2),
         "tokens_median": statistics.median(r["tokens"] for r in res),
         "prompt_tokens_median": statistics.median(r["prompt_tokens"] for r in res),
         "same_text_as_first": f"{same}/{len(res)}",
         "draft_accept": round(statistics.mean(acc), 2) if acc else None,
         "texts_sha": hashlib.sha256("".join(r["text"] for r in res).encode()).hexdigest()[:10]}
    print(json.dumps(s, ensure_ascii=False), flush=True)
    return s


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.getenv("MODEL_PATH", "/opt/models/base.gguf"))
    p.add_argument("--csv", default="data/check.csv")
    p.add_argument("--rows", type=int, default=20)
    p.add_argument("--style", default="template", choices=["template", "compact"])
    p.add_argument("--config", action="append", default=[], help="label='флаги llama-server'")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--out", default="")
    args = p.parse_args()

    with (ROOT / args.csv).open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[:args.rows]
    configs = [c.split("=", 1) for c in (args.config or ["base="])]
    ref, results = None, []
    for i, (label, flags) in enumerate(configs):
        proc = start(args.model, flags, 8090 + i)
        try:
            run(rows[:args.warmup], 8090 + i, args.style)
            res = run(rows, 8090 + i, args.style)
        finally:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait()
        results.append(summary(f"{label} [{flags}]", res, ref))
        ref = ref or res
    if args.out:
        with open(args.out, "a", encoding="utf-8") as f:
            for s in results:
                f.write(json.dumps({"model": args.model, "style": args.style, "rows": args.rows, **s},
                                   ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
