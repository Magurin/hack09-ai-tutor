"""Оценка одной модели в лимитах ТЗ — одинаково для всех вариантов.

Запускает образ решения (4 CPU, 8 ГБ, только чтение) с заданным GGUF и текущим кодом app/ и prompts/
(подключаются томами — пересобирать образ не нужно), прогоняет бенч на check.csv и на контрольных
темах, меряет токены/с и близость к эталону. Всё складывает в _runs/<name>/, строку итогов дописывает
в reports/experiments.jsonl.

  python tools/eval_model.py --name v1 --model kaggle/_out/hack09-v1/model.gguf
  python tools/eval_model.py --name v1 --model ... --csv data/check.csv     # только check
  python tools/eval_model.py --name v1-fa --model ... --llama-args "-fa on"
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
PORT = 8001


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=ROOT, text=True, encoding="utf-8", errors="replace", **kw)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--csv", nargs="+", default=["data/check.csv", "data/holdout_physics.csv"])
    p.add_argument("--image", default="ai-tutor:dev")
    p.add_argument("--llama-args", default="", help="доп. флаги llama-server (переменная LLAMA_EXTRA_ARGS)")
    p.add_argument("--env", action="append", default=[], help="KEY=VALUE для сервиса, напр. RETRIES=0")
    args = p.parse_args()

    out = ROOT / "_runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    model = (ROOT / args.model).resolve()
    container = f"tutor-eval-{args.name}".replace("_", "-")
    run(["docker", "rm", "-f", container], capture_output=True)
    env_flags = []
    for kv in [f"LLAMA_EXTRA_ARGS={args.llama_args}", *args.env]:
        env_flags += ["-e", kv]
    cmd = ["docker", "run", "-d", "--name", container, "-p", f"{PORT}:8000",
           "--cpuset-cpus=0-3", "--cpus=4", "--memory=8g", "--memory-swap=8g",
           "--read-only", "--tmpfs", "/tmp:size=512m",
           "-v", f"{model}:/srv/tutor/models/model.gguf:ro",
           "-v", f"{ROOT / 'app'}:/srv/tutor/app:ro",
           "-v", f"{ROOT / 'prompts'}:/srv/tutor/prompts:ro",
           "-v", f"{ROOT / 'docker' / 'entrypoint.sh'}:/entrypoint.sh:ro",
           *env_flags, args.image]
    started = time.time()
    r = run(cmd, capture_output=True, env={**os.environ, "MSYS_NO_PATHCONV": "1"})
    if r.returncode != 0:
        sys.exit(r.stderr)
    import requests

    while time.time() - started < 120:
        try:
            if requests.get(f"http://localhost:{PORT}/health", timeout=1).ok:
                break
        except requests.RequestException:
            pass
        time.sleep(0.5)
    load_s = round(time.time() - started, 1)
    print(f"[{args.name}] сервис поднялся за {load_s} с", flush=True)

    summary = {"name": args.name, "model": str(args.model), "size_mb": model.stat().st_size // 2**20,
               "llama_args": args.llama_args, "env": args.env, "load_s": load_s}
    try:
        for csv_path in args.csv:
            tag = Path(csv_path).stem
            res = out / f"{tag}.json"
            env = {**os.environ, "PYTHONUTF8": "1"}
            run([PY, "-m", "bench.run_bench", "--url", f"http://localhost:{PORT}", "--csv", csv_path,
                 "--examples", "0", "--out", str(res), "--no-report"], env=env, capture_output=True)
            metrics = json.loads(res.read_text(encoding="utf-8"))["metrics"]
            sp = run([PY, "-m", "bench.speed", "--container", container, "--results", str(res)],
                     env=env, capture_output=True).stdout
            tps = next((l.split(":", 1)[1].strip() for l in sp.splitlines() if "Токенов/с" in l), "")
            rs = run([PY, "-m", "bench.ref_score", "--results", str(res), "--csv", csv_path],
                     env=env, capture_output=True).stdout.strip()
            ref_total = float(rs.split("итог ", 1)[1].split()[0]) if "итог " in rs else None
            summary[tag] = {"json_ok": metrics["json_ok"], "leak": metrics["leak"], "lang_ok": metrics["lang_ok"],
                            "latency_avg_s": round(metrics["latency_avg_s"], 2),
                            "latency_p95_s": round(metrics["latency_p95_s"], 2), "tok_s": tps,
                            "ref_score": ref_total}
            print(f"[{args.name}] {tag}: JSON {metrics['json_ok']:.0%}, утечки {metrics['leak']:.0%}, "
                  f"язык {metrics['lang_ok']:.0%}, {metrics['latency_avg_s']:.2f} с (p95 "
                  f"{metrics['latency_p95_s']:.2f}), {tps}\n    {rs.replace(chr(10), chr(10) + '    ')}", flush=True)
        logs = run(["docker", "logs", container], capture_output=True).stderr
        fallbacks = sum('"fallback": true' in l for l in logs.splitlines())
        retries = sum('"attempts": 1,' not in l for l in logs.splitlines() if "tutor id=" in l)
        summary["service"] = {"fallbacks": fallbacks, "retried": retries}
        (out / "service.log").write_text(logs, encoding="utf-8")
        print(f"[{args.name}] сервис: повторных генераций {retries}, запасных ответов {fallbacks}")
    finally:
        run(["docker", "rm", "-f", container], capture_output=True)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (ROOT / "reports" / "experiments.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
