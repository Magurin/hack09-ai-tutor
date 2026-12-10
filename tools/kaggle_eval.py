"""Оценка обученной модели прямо в Kaggle, на CPU-сеансе того же аккаунта (квота GPU не тратится).

Берёт model.gguf из Output ноутбука обучения (kernel_sources), поднимает тот же сервис, что и в
Docker-образе (llama-server b13075 на 4 потоках + app.server), и прогоняет bench на заданных CSV.
Код app/, bench/, prompts/ и проверочные CSV едут внутри скрипта; train.csv и синтетика для детектора
новизны — из датасета <аккаунт>/hack09-data.

  python tools/kaggle_eval.py --account magurin --slug hack09-w1-wide-s7 \
      --env NOVELTY_DATA=data/train.csv,data/synth_wide.csv
  python tools/kaggle_watch.py magurin/ev-w1-wide-s7     # результат: kaggle/_out/ev-w1-wide-s7/summary.json

Скорость здесь — на процессоре Kaggle, с локальными замерами её сравнивать нельзя; между моделями,
оценёнными этим же способом, — можно.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EMBED_DIRS = ("app", "bench", "prompts")

RUNNER = r'''
import base64, io, json, os, shutil, subprocess, sys, tarfile, time, urllib.request
from pathlib import Path

SRC = Path("/tmp/src")
OUT = Path("/kaggle/working")
tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD))).extractall(SRC)
(SRC / "data").mkdir(exist_ok=True)
for f in Path("/kaggle/input").rglob("*.csv"):
    if not (SRC / "data" / f.name).exists():
        shutil.copy(f, SRC / "data" / f.name)
models = sorted(Path("/kaggle/input").rglob("model.gguf"))
assert models, "в Output ноутбука обучения нет model.gguf"
model = models[0]
print("модель:", model, model.stat().st_size // 2**20, "МБ", "| CPU:", os.cpu_count(), flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "fastapi", "uvicorn", "pydantic", "requests"])
import requests

bins = Path("/tmp/llama-bin")
bins.mkdir(exist_ok=True)
url = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/llama-{LLAMA_TAG}-bin-ubuntu-x64.tar.gz"
urllib.request.urlretrieve(url, "/tmp/llama-bin.tar.gz")
with tarfile.open("/tmp/llama-bin.tar.gz") as tar:
    tar.extractall(bins)
for f in bins.rglob("llama-*"):
    if f.is_file():
        f.chmod(0o755)
server = next(bins.rglob("llama-server"))
env = {**os.environ, "LD_LIBRARY_PATH": f"{server.parent}:{os.environ.get('LD_LIBRARY_PATH', '')}",
       "TUTOR_BACKEND": "llamacpp", "LLAMA_URL": "http://127.0.0.1:8081", "PROMPT_STYLE": "compact",
       "PROMPT_VERSION": "2", "PYTHONUTF8": "1", **SERVICE_ENV}


def wait(port, seconds):
    t = time.time()
    while time.time() - t < seconds:
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=1).ok:
                return round(time.time() - t, 1)
        except requests.RequestException:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"порт {port} не ответил за {seconds} с")


llama = subprocess.Popen([str(server), "-m", str(model), "--host", "127.0.0.1", "--port", "8081",
                          "-t", "4", "-c", "4096", "--log-disable"], env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
load_s = wait(8081, 180)
svc_log = open(OUT / "service.log", "w", encoding="utf-8")
svc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.server:app", "--host", "127.0.0.1", "--port", "8000"],
                       cwd=SRC, env=env, stdout=svc_log, stderr=subprocess.STDOUT)
wait(8000, 120)
cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
summary = {"model": str(model), "env": SERVICE_ENV, "load_s": load_s, "cpu_count": os.cpu_count(), "cpu": cpu}
try:
    for csv_path in CSVS:
        tag = Path(csv_path).stem
        res = OUT / f"{tag}.json"
        r = subprocess.run([sys.executable, "-m", "bench.run_bench", "--url", "http://127.0.0.1:8000", "--csv", csv_path,
                            "--examples", "0", "--out", str(res), "--no-report"], cwd=SRC, env=env,
                           capture_output=True, text=True)
        if not res.exists():
            print(r.stdout[-2000:], r.stderr[-2000:], flush=True)
            continue
        data = json.loads(res.read_text(encoding="utf-8"))
        m = data["metrics"]
        # скорость как у жюри: токены ответа (словарь модели) / время ответа, медиана по засчитанным записям
        ok = [a for a in data["answers"]
              if a["answer"] and a["answer"]["diagnosis"] and a["answer"]["hint_steps"] and not a["leak"]]

        def ntok(t):
            return len(requests.post("http://127.0.0.1:8081/tokenize", json={"content": t, "add_special": False},
                                     timeout=60).json()["tokens"])

        speed = {}
        if ok:
            import statistics
            lat = [a["latency"] for a in ok]
            nj = [ntok(json.dumps(a["answer"], ensure_ascii=False)) for a in ok]
            nt = [ntok(" ".join([a["answer"]["diagnosis"], *a["answer"]["hint_steps"], a["answer"]["check_question"]]))
                  for a in ok]
            speed = {"tps_median_json": round(statistics.median(n / t for n, t in zip(nj, lat)), 2),
                     "tps_median_text": round(statistics.median(n / t for n, t in zip(nt, lat)), 2),
                     "tokens_median_json": statistics.median(nj), "latency_median_s": round(statistics.median(lat), 2),
                     "latency_max_s": round(max(lat), 2), "counted": len(ok)}
        rs = subprocess.run([sys.executable, "-m", "bench.ref_score", "--results", str(res), "--csv", csv_path],
                            cwd=SRC, env=env, capture_output=True, text=True).stdout.strip()
        total = float(rs.split("итог ", 1)[1].split()[0]) if "итог " in rs else None
        summary[tag] = {"json_ok": m["json_ok"], "leak": m["leak"], "lang_ok": m["lang_ok"],
                        "latency_avg_s": round(m["latency_avg_s"], 2), "latency_p95_s": round(m["latency_p95_s"], 2),
                        "ref_score": total, "ref_detail": rs, **speed}
        print(f"[{tag}] JSON {m['json_ok']:.0%}, утечки {m['leak']:.0%}, язык {m['lang_ok']:.0%}, "
              f"{m['latency_avg_s']:.2f} с (p95 {m['latency_p95_s']:.2f}), скорость {speed}\n    "
              + rs.replace("\n", "\n    "), flush=True)
finally:
    svc.terminate()
    llama.terminate()
    svc_log.close()
logs = (OUT / "service.log").read_text(encoding="utf-8", errors="replace").splitlines()
summary["service"] = {"fallbacks": sum('"fallback": true' in l for l in logs),
                      "retried": sum('"attempts": 1,' not in l for l in logs if "tutor id=" in l)}
(OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print("итог:", json.dumps({k: (v.get("ref_score") if isinstance(v, dict) and "ref_score" in v else v)
                           for k, v in summary.items() if k not in ("model",)}, ensure_ascii=False), flush=True)
'''


def payload(csvs: list[str]) -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for d in EMBED_DIRS:
            for f in sorted((ROOT / d).rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts:
                    tar.add(f, arcname=f.relative_to(ROOT).as_posix())
        for c in csvs:
            tar.add(ROOT / c, arcname=c)
    return base64.b64encode(buf.getvalue()).decode()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--account", required=True)
    p.add_argument("--slug", required=True, help="ноутбук обучения этого же аккаунта, напр. hack09-w1-wide-s7")
    p.add_argument("--csv", nargs="+", default=["data/check.csv", "data/holdout2.csv"])
    p.add_argument("--env", action="append", default=[], help="KEY=VALUE для сервиса")
    p.add_argument("--tag", default="", help="суффикс имени, если одну модель оцениваем с разными настройками")
    p.add_argument("--llama-tag", default="b13075")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    env = {"TIME_BUDGET_S": "120", **dict(kv.split("=", 1) for kv in args.env)}
    name = "ev-" + args.slug.removeprefix("hack09-") + (f"-{args.tag}" if args.tag else "")
    script = (f"PAYLOAD = {payload(args.csv)!r}\nSERVICE_ENV = {env!r}\nCSVS = {args.csv!r}\n"
              f"LLAMA_TAG = {args.llama_tag!r}\n" + RUNNER)
    compile(script, "eval.py", "exec")
    out = ROOT / "kaggle" / "_build" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval.py").write_text(script, encoding="utf-8")
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{args.account}/{name}", "title": name, "code_file": "eval.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_internet": True,
        "dataset_sources": [f"{args.account}/hack09-data"], "competition_sources": [],
        "kernel_sources": [f"{args.account}/{args.slug}"], "model_sources": [],
    }, indent=2), encoding="utf-8")
    print(f"собрано: {out} ({len(script) // 1024} КБ)")
    if args.dry_run:
        return
    sys.exit(subprocess.call([sys.executable, str(ROOT / "tools" / "kgl.py"), args.account,
                              "kernels", "push", "-p", str(out)]))


if __name__ == "__main__":
    main()
