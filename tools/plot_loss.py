"""График train loss по эпохам для нескольких прогонов.

    python tools/plot_loss.py --out docs/loss_epochs.png \
        v2-e5=kaggle/_out/hack09-v2-e5/run_report.json v2-e2=_runs/v2-e2/run_report.json
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load(path):
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    log = [e for e in report["train"]["log"] if "loss" in e]
    return [e["epoch"] for e in log], [e["loss"] for e in log]


def per_epoch(epochs, losses):
    buckets = defaultdict(list)
    top = max(1, round(max(epochs)))
    for ep, loss in zip(epochs, losses):
        buckets[min(int(ep - 1e-9), top - 1) + 1].append(loss)
    return {k: sum(v) / len(v) for k, v in sorted(buckets.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="имя=путь/к/run_report.json")
    ap.add_argument("--out", default="docs/loss_epochs.png")
    args = ap.parse_args()

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=130)
    for spec in args.runs:
        name, path = spec.split("=", 1)
        epochs, losses = load(path)
        ax.plot(epochs, losses, linewidth=1.4, label=name)
        means = per_epoch(epochs, losses)
        print(name, "  ".join(f"эпоха {k}: {v:.4f}" for k, v in means.items()))
    ax.set_yscale("log")
    ax.set_xlabel("эпоха")
    ax.set_ylabel("train loss (по токенам ответа, лог. шкала)")
    ax.set_title("Обучение LoRA Qwen3.5-0.8B: loss по эпохам")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    print("сохранено:", args.out, file=sys.stderr)


if __name__ == "__main__":
    main()
