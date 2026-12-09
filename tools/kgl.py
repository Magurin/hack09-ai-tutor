"""Kaggle CLI с выбором аккаунта команды.

Токены лежат ВНЕ репозитория: ~/.kaggle/accounts/<логин>/access_token (по одному на участника).
Скрипт подставляет путь к нужному токену в KAGGLE_API_TOKEN и вызывает kaggle CLI.

  python tools/kgl.py                        # список аккаунтов и их квота GPU
  python tools/kgl.py magurin kernels list --mine
  python tools/kgl.py magurin kernels push -p kaggle/train --accelerator NvidiaTeslaT4
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ACCOUNTS = Path.home() / ".kaggle" / "accounts"


def kaggle_exe() -> str:
    local = Path(sys.executable).with_name("kaggle.exe" if os.name == "nt" else "kaggle")
    return str(local) if local.exists() else (shutil.which("kaggle") or "kaggle")


def env_for(account: str) -> dict:
    token = ACCOUNTS / account / "access_token"
    if not token.exists():
        known = ", ".join(sorted(p.name for p in ACCOUNTS.iterdir() if p.is_dir())) if ACCOUNTS.exists() else "—"
        sys.exit(f"Нет токена для '{account}' ({token}). Есть: {known}")
    env = dict(os.environ)
    env["KAGGLE_API_TOKEN"] = str(token)          # SDK принимает путь к файлу с токеном
    env["KAGGLE_CONFIG_DIR"] = str(token.parent)  # кеш логина — отдельно для каждого аккаунта
    env.setdefault("PYTHONUTF8", "1")
    return env


def run(account: str, args: list[str]) -> int:
    return subprocess.call([kaggle_exe(), *args], env=env_for(account))


def main() -> None:
    if len(sys.argv) >= 2:
        sys.exit(run(sys.argv[1], sys.argv[2:]))
    accounts = sorted(p.name for p in ACCOUNTS.iterdir() if p.is_dir()) if ACCOUNTS.exists() else []
    if not accounts:
        sys.exit(f"Нет аккаунтов в {ACCOUNTS}")
    for acc in accounts:
        print(f"=== {acc}")
        run(acc, ["quota"])


if __name__ == "__main__":
    main()
