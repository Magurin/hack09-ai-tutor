"""Следит за Kaggle-прогонами: печатает смену статуса и прогресс обучения, по завершении скачивает Output.

  python tools/kaggle_watch.py heyyazamat/hack09-v1 limbys/hack09-nosynth
  python tools/kaggle_watch.py --peek heyyazamat/hack09-v1      # один раз показать хвост лога

Результаты: kaggle/_out/<slug>/ (model.gguf, run_report.json, лог). Выход — когда все прогоны закончились.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DONE = ("COMPLETE", "ERROR", "CANCEL")


def kgl(account: str, *args: str) -> str:
    p = subprocess.run([sys.executable, str(ROOT / "tools" / "kgl.py"), account, *args],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    return (p.stdout + p.stderr).strip()


def log_tail(ref: str, n: int = 6) -> list[str]:
    raw = kgl(ref.split("/")[0], "kernels", "logs", ref)
    lines = []
    try:
        for item in json.loads(raw):
            lines += item.get("data", "").replace("\r", "\n").splitlines()
    except (json.JSONDecodeError, TypeError):
        lines = raw.replace("\r", "\n").splitlines()
    keep = [l.strip() for l in lines
            if re.match(r"^\[ *[\d.]+s\]", l.strip()) and "$ " not in l
            or re.search(r"\d+/\d+ \[[\d:]+<", l) or "Error" in l or "Traceback" in l]
    return keep[-n:]


def status(ref: str) -> str:
    out = kgl(ref.split("/")[0], "kernels", "status", ref).splitlines()
    m = re.search(r'status "(?:KernelWorkerStatus\.)?(\w+)"', out[-1] if out else "")
    return m.group(1) if m else (out[-1] if out else "?")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    if args and args[0] == "--peek":
        for ref in args[1:]:
            print(f"=== {ref}: {status(ref)}")
            print("\n".join(log_tail(ref, 12)))
        return
    pending, last = set(args), {}
    tick = 0
    while pending:
        for ref in sorted(pending):
            st = status(ref)
            if st != last.get(ref):
                print(f"{time.strftime('%H:%M:%S')} {ref}: {st}", flush=True)
                last[ref] = st
            if any(d in st.upper() for d in DONE):
                out = ROOT / "kaggle" / "_out" / ref.split("/")[1]
                out.mkdir(parents=True, exist_ok=True)
                kgl(ref.split("/")[0], "kernels", "output", ref, "-p", str(out), "-o")
                files = ", ".join(f"{f.name} ({f.stat().st_size // 2**20} МБ)" for f in sorted(out.iterdir()))
                print(f"   скачано в {out.relative_to(ROOT)}: {files}", flush=True)
                for line in log_tail(ref, 8):
                    print("   " + line[:250], flush=True)
                pending.discard(ref)
            elif st.upper() == "RUNNING" and tick % 10 == 0:
                for line in log_tail(ref, 2):
                    print(f"   {ref}: {line[:200]}", flush=True)
        tick += 1
        if pending:
            time.sleep(60)


if __name__ == "__main__":
    main()
