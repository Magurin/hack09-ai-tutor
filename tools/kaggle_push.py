"""Собирает самодостаточный Kaggle-скрипт из kaggle/train.py и запускает его в Kaggle.

app/*.py встраиваются в скрипт (Kaggle-скрипт — один файл), переменные окружения — в его начало.

  python tools/kaggle_push.py --account magurin --slug hack09-smoke --env MODE=smoke
  python tools/kaggle_push.py --account magurin --slug hack09-lora-r64 --env EPOCHS=3 --env LORA_R=64
  python tools/kaggle_push.py ... --dry-run      # только собрать папку kaggle/_build/<slug>

Статус и результат:
  python tools/kgl.py magurin kernels status magurin/<slug>
  python tools/kgl.py magurin kernels output magurin/<slug> -p kaggle/_out/<slug>
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "kaggle" / "train.py"


def inline(path: Path) -> str:
    out = [f"# ---- встроено из {path.relative_to(ROOT).as_posix()} ----"]
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("from __future__") or line.startswith("from app."):
            continue
        out.append(line)
    out.append(f"# ---- конец {path.relative_to(ROOT).as_posix()} ----")
    return "\n".join(out)


def build_script(env: dict[str, str]) -> str:
    lines = []
    for line in SRC.read_text(encoding="utf-8").splitlines():
        if line.strip() == "#<<ENV>>":
            lines.append("# ---- параметры запуска (tools/kaggle_push.py) ----")
            lines.extend(f"os.environ[{k!r}] = {v!r}" for k, v in env.items())
        elif m := re.fullmatch(r"#<<INLINE (\S+)>>", line.strip()):
            lines.append(inline(ROOT / m.group(1)))
        elif line.rstrip().endswith("# INLINED-REMOVE"):
            continue
        else:
            lines.append(line)
    script = "\n".join(lines) + "\n"
    compile(script, "train.py", "exec")  # синтаксис проверяем до отправки
    return script


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--account", required=True)
    p.add_argument("--slug", required=True, help="имя ноутбука в Kaggle: латиница, цифры, дефисы")
    p.add_argument("--env", action="append", default=[], help="KEY=VALUE, можно несколько раз")
    p.add_argument("--accelerator", default="NvidiaTeslaT4")
    p.add_argument("--public", action="store_true", help="сделать ноутбук публичным (для сдачи)")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{2,49}", args.slug):
        sys.exit("slug: 3–50 символов, строчная латиница, цифры и дефисы")
    env = dict(kv.split("=", 1) for kv in args.env)
    out = ROOT / "kaggle" / "_build" / args.slug
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.py").write_text(build_script(env), encoding="utf-8")
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{args.account}/{args.slug}",
        "title": args.slug,
        "code_file": "train.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": not args.public,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": args.accelerator,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": [],
    }, indent=2), encoding="utf-8")
    print(f"собрано: {out}")
    if args.dry_run:
        return
    sys.exit(subprocess.call([sys.executable, str(ROOT / "tools" / "kgl.py"), args.account,
                              "kernels", "push", "-p", str(out), "--accelerator", args.accelerator]))


if __name__ == "__main__":
    main()
