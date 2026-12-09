"""Дообучение Qwen3.5-0.8B для ИИ-репетитора и сборка model.gguf для CPU. Запускается в Kaggle (GPU T4).

Шаги: данные -> SFT с LoRA (loss только по ответу) -> слияние весов -> GGUF (llama.cpp той же версии,
что в базовом образе) -> квантование -> проверка ответов в llama-server на CPU.

Результат в /kaggle/working:
  model.gguf          — модель для образа (квантование FINAL_QUANT)
  gguf/model-*.gguf   — остальные варианты квантования
  run_report.json     — параметры, версии библиотек, loss, метрики проверки, SHA-256 модели

Параметры — переменные окружения (значения по умолчанию ниже). MODE=smoke — короткий прогон
всего пайплайна, чтобы проверить, что он работает.

Запуск из клона репозитория:   python kaggle/train.py
Из Kaggle-скрипта без репозитория: tools/kaggle_push.py встраивает app/*.py в этот файл.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import random
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

#<<ENV>>

MODE = os.getenv("MODE", "full")
SMOKE = MODE == "smoke"

REPO_URL = os.getenv("REPO_URL", "https://github.com/Pavlentiyys/ai-hackathon-example.git")
REPO_REF = os.getenv("REPO_REF", "")
BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen3.5-0.8B")
LLAMA_TAG = os.getenv("LLAMA_TAG", "b13075")              # как в базовом образе организатора
EXTRA_CSV = [p for p in os.getenv("EXTRA_CSV", "").split(",") if p]  # доп. данные, пути от корня репо

EPOCHS = float(os.getenv("EPOCHS", "3"))
MAX_STEPS = int(os.getenv("MAX_STEPS", "30" if SMOKE else "-1"))
LIMIT_ROWS = int(os.getenv("LIMIT_ROWS", "400" if SMOKE else "0"))
LR = float(os.getenv("LR", "2e-4"))
LORA_R = int(os.getenv("LORA_R", "64"))
LORA_ALPHA = int(os.getenv("LORA_ALPHA", "64"))
LORA_DROPOUT = float(os.getenv("LORA_DROPOUT", "0.05"))
BATCH = int(os.getenv("BATCH", "4"))
GRAD_ACC = int(os.getenv("GRAD_ACC", "4"))
MAX_LEN = int(os.getenv("MAX_LEN", "640"))
PRECISION = os.getenv("PRECISION", "fp16")                  # fp16 (смешанная) | fp32; T4 не умеет bf16
GRAD_CKPT = os.getenv("GRAD_CKPT", "0") == "1"
SEED = int(os.getenv("SEED", "42"))
GPUS = os.getenv("GPUS", "0")

QUANTS = [q for q in os.getenv("QUANTS", "Q8_0,Q4_K_M" if SMOKE else "Q8_0,Q6_K,Q5_K_M,Q4_K_M").split(",") if q]
FINAL_QUANT = os.getenv("FINAL_QUANT", "Q8_0")
EVAL_ROWS = int(os.getenv("EVAL_ROWS", "6" if SMOKE else "40"))
EVAL_THREADS = int(os.getenv("EVAL_THREADS", "4"))
SKIP_TRAIN = os.getenv("SKIP_TRAIN", "0") == "1"           # только конвертация базовой модели (сравнение)

os.environ["CUDA_VISIBLE_DEVICES"] = GPUS
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ON_KAGGLE = Path("/kaggle/working").exists()
WORK = Path("/kaggle/working") if ON_KAGGLE else Path.cwd() / "_kaggle_out"
TMP = Path("/tmp/hack09") if ON_KAGGLE else Path.cwd() / "_kaggle_tmp"
WORK.mkdir(parents=True, exist_ok=True)
TMP.mkdir(parents=True, exist_ok=True)

_here = Path(globals().get("__file__", "train.py")).resolve().parent
ROOT = _here.parent if (_here.parent / "app").is_dir() else _here
sys.path.insert(0, str(ROOT))

#<<INLINE app/leak.py>>
#<<INLINE app/prompting.py>>
from app.leak import is_same_answer, leaks_answer  # INLINED-REMOVE
from app.prompting import SYSTEM_PROMPT, parse_output, target_from_row, user_text  # INLINED-REMOVE

REPORT: dict = {"mode": MODE, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": {}}
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def sh(cmd: str, **kw) -> None:
    log("$ " + cmd)
    subprocess.run(cmd, shell=True, check=True, **kw)


def step(name: str):
    def wrap(fn):
        def run(*a, **kw):
            t = time.time()
            log(f"===== {name}")
            out = fn(*a, **kw)
            REPORT["steps"][name] = round(time.time() - t, 1)
            save_report()
            return out
        return run
    return wrap


def save_report() -> None:
    REPORT["elapsed_s"] = round(time.time() - T0, 1)
    (WORK / "run_report.json").write_text(json.dumps(REPORT, ensure_ascii=False, indent=2), encoding="utf-8")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ окружение и данные

@step("setup")
def setup() -> None:
    sh('pip install -q -U "transformers>=5" "peft>=0.17" accelerate huggingface_hub safetensors '
       'sentencepiece protobuf')
    import peft
    import torch
    import transformers

    REPORT["env"] = {
        "python": platform.python_version(), "torch": torch.__version__,
        "transformers": transformers.__version__, "peft": peft.__version__,
        "cuda": torch.version.cuda, "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "cpu_count": os.cpu_count(),
    }
    log(json.dumps(REPORT["env"], ensure_ascii=False))
    subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True)


@step("data")
def load_data() -> tuple[list[dict], list[dict]]:
    root = ROOT
    if not (root / "data" / "train.csv").exists():
        root = TMP / "repo"
        if not root.exists():
            ref = f"--branch {REPO_REF}" if REPO_REF else ""
            sh(f"git clone -q --depth 1 {ref} {REPO_URL} {root}")
    REPORT["data_root"] = str(root)
    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    REPORT["data_commit"] = commit

    def read(path: Path) -> list[dict]:
        with path.open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    train = read(root / "data" / "train.csv")
    for extra in EXTRA_CSV:
        rows = read(root / extra)
        log(f"доп. данные {extra}: {len(rows)}")
        train += rows
    check = read(root / "data" / "check.csv")
    random.Random(SEED).shuffle(train)
    if LIMIT_ROWS:
        train = train[:LIMIT_ROWS]
    REPORT["train_rows"], REPORT["check_rows"] = len(train), len(check)
    log(f"train {len(train)}, check {len(check)}")
    return train, check


def chat_prompt(tok, row: dict, student_correct: bool) -> str:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text(row, student_correct)}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


# ------------------------------------------------------------------ дообучение

@step("train")
def train_model(train_rows: list[dict]) -> Path:
    import torch
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoTokenizer, Trainer, TrainingArguments, set_seed

    set_seed(SEED)
    base_dir = Path(snapshot_download(BASE_MODEL, local_dir=str(TMP / "base")))
    tok = AutoTokenizer.from_pretrained(base_dir)
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else end_id

    # --- примеры: промпт (без loss) + эталонный ответ репетитора (loss)
    examples, too_long = [], 0
    for row in train_rows:
        prompt_ids = tok(chat_prompt(tok, row, row["is_correct"].strip().lower() == "true"),
                         add_special_tokens=False)["input_ids"]
        target_ids = tok(target_from_row(row), add_special_tokens=False)["input_ids"] + [end_id]
        ids = prompt_ids + target_ids
        if len(ids) > MAX_LEN:
            too_long += 1
            continue
        examples.append({"input_ids": ids, "labels": [-100] * len(prompt_ids) + target_ids})
    lens = sorted(len(e["input_ids"]) for e in examples)
    tgt = sorted(sum(1 for x in e["labels"] if x != -100) for e in examples)
    REPORT["tokens"] = {"examples": len(examples), "dropped_too_long": too_long,
                        "len_median": lens[len(lens) // 2], "len_max": lens[-1],
                        "target_median": tgt[len(tgt) // 2], "target_max": tgt[-1]}
    log(f"токены: {REPORT['tokens']}")
    log("пример промпта:\n" + tok.decode(examples[0]["input_ids"]))

    def collate(batch: list[dict]) -> dict:
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):  # паддинг справа: рекуррентные слои его не видят
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"])
            labels[i, :k] = torch.tensor(b["labels"])
            att[i, :k] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": att}

    # --- модель: грузим тем же классом, что в оригинале, чтобы веса сохранились с теми же именами
    model = AutoModelForImageTextToText.from_pretrained(base_dir, dtype=torch.float32)
    lm_linear = sorted({
        name for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear)
        and not any(s in name for s in ("visual", "vision", "lm_head", "mtp", "embed"))
    })
    kinds: dict[str, int] = {}
    for name in lm_linear:
        kinds[name.rsplit(".", 1)[-1]] = kinds.get(name.rsplit(".", 1)[-1], 0) + 1
    REPORT["lora_targets"] = kinds
    log(f"LoRA на {len(lm_linear)} линейных слоях: {kinds}")

    model = get_peft_model(model, LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                                             target_modules=lm_linear, bias="none"))
    if GRAD_CKPT:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    REPORT["params"] = {"trainable": trainable, "total": total}
    log(f"обучаемых параметров {trainable / 1e6:.1f}M из {total / 1e6:.1f}M")

    per_epoch = -(-len(examples) // (BATCH * GRAD_ACC))
    total_steps = MAX_STEPS if MAX_STEPS > 0 else int(per_epoch * EPOCHS)
    args = TrainingArguments(
        output_dir=str(TMP / "ckpt"), per_device_train_batch_size=BATCH, gradient_accumulation_steps=GRAD_ACC,
        num_train_epochs=EPOCHS, max_steps=MAX_STEPS, learning_rate=LR, lr_scheduler_type="cosine",
        warmup_steps=max(1, int(0.05 * total_steps)), weight_decay=0.0, logging_steps=5,
        save_strategy="no", report_to="none", fp16=PRECISION == "fp16", seed=SEED, data_seed=SEED,
        dataloader_num_workers=2, remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=args, train_dataset=examples, data_collator=collate)
    result = trainer.train()
    REPORT["train"] = {"steps": total_steps, "train_loss": result.training_loss,
                       "runtime_s": round(result.metrics.get("train_runtime", 0), 1),
                       "log": [h for h in trainer.state.log_history if "loss" in h]}
    log(f"обучение: loss {result.training_loss:.4f}, {REPORT['train']['runtime_s']} с")

    # --- слияние LoRA и сохранение в исходном формате (bf16, как оригинал)
    model = model.merge_and_unload().to(torch.bfloat16)
    merged = TMP / "merged"
    shutil.rmtree(merged, ignore_errors=True)
    model.save_pretrained(merged, safe_serialization=True)
    copy_side_files(base_dir, merged)
    compare_weight_names(base_dir, merged)
    del model, trainer
    torch.cuda.empty_cache()
    return merged


def copy_side_files(base_dir: Path, out: Path) -> None:
    """Токенизатор и шаблон чата — байт в байт из оригинала."""
    for f in base_dir.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and f.name not in (
                "model.safetensors.index.json", "config.json", "README.md", ".gitattributes"):
            shutil.copy(f, out / f.name)


def compare_weight_names(base_dir: Path, merged: Path) -> None:
    from safetensors import safe_open

    def names(d: Path) -> set[str]:
        out: set[str] = set()
        for f in d.glob("*.safetensors"):
            with safe_open(str(f), "pt") as sf:
                out |= set(sf.keys())
        return out

    a, b = names(base_dir), names(merged)
    REPORT["weights_diff"] = {"base": len(a), "merged": len(b), "only_base": sorted(a - b)[:20],
                              "only_merged": sorted(b - a)[:20]}
    log(f"имена весов: {REPORT['weights_diff']}")
    if b - a:
        log("!! в сохранённой модели есть веса, которых нет в оригинале — конвертер может их не узнать")
    missing = a - b
    if missing:
        # например, MTP-голова: transformers её не грузит, а конвертер может ждать. Мы её не обучали,
        # поэтому кладём рядом нетронутые веса оригинала — структура GGUF как у базовой модели.
        from safetensors.torch import save_file

        tensors = {}
        for f in base_dir.glob("*.safetensors"):
            with safe_open(str(f), "pt") as sf:
                for k in sf.keys():
                    if k in missing:
                        tensors[k] = sf.get_tensor(k).contiguous()
        save_file(tensors, str(merged / "model-extra.safetensors"), metadata={"format": "pt"})
        log(f"добавлено {len(tensors)} нетронутых тензоров оригинала в model-extra.safetensors")


# ------------------------------------------------------------------ GGUF

@step("gguf")
def build_gguf(hf_dir: Path) -> dict[str, Path]:
    src = TMP / "llama.cpp"
    if not src.exists():
        sh(f"git clone -q --depth 1 --branch {LLAMA_TAG} https://github.com/ggml-org/llama.cpp {src}")
    bins = TMP / "llama-bin"
    if not bins.exists():
        bins.mkdir()
        sh(f"curl -fsSL https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/"
           f"llama-{LLAMA_TAG}-bin-ubuntu-x64.tar.gz | tar xz -C {bins}")
    server = next(bins.rglob("llama-server"))
    os.environ["LD_LIBRARY_PATH"] = f"{server.parent}:{os.environ.get('LD_LIBRARY_PATH', '')}"
    REPORT["llama_bin_dir"] = str(server.parent)

    full = TMP / "model-bf16.gguf"
    sh(f"{sys.executable} {src}/convert_hf_to_gguf.py {hf_dir} --outtype bf16 --outfile {full}")
    out_dir = WORK / "gguf"
    out_dir.mkdir(exist_ok=True)
    paths: dict[str, Path] = {}
    for q in QUANTS:
        dst = out_dir / f"model-{q}.gguf"
        sh(f"{server.parent / 'llama-quantize'} {full} {dst} {q} > {TMP / ('quantize-' + q + '.log')} 2>&1")
        paths[q] = dst
        log(f"{q}: {dst.stat().st_size / 2**20:.0f} МБ")
    REPORT["gguf_mb"] = {q: round(p.stat().st_size / 2**20) for q, p in paths.items()}
    return paths


# ------------------------------------------------------------------ проверка на CPU

def start_server(model: Path, port: int = 8091) -> subprocess.Popen:
    server = Path(REPORT["llama_bin_dir"]) / "llama-server"
    proc = subprocess.Popen([str(server), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
                             "-t", str(EVAL_THREADS), "-c", "2048", "--log-disable"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    import requests

    for _ in range(120):
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=1).status_code == 200:
                return proc
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.5)
    raise RuntimeError("llama-server не запустился")


@step("eval")
def eval_gguf(paths: dict[str, Path], check_rows: list[dict]) -> None:
    import requests
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TMP / "base")
    rows = check_rows[:EVAL_ROWS]
    REPORT["eval"] = {}
    for q, path in paths.items():
        proc = start_server(path)
        ok = leaks = 0
        speeds, latencies, samples = [], [], []
        try:
            for i, row in enumerate(rows):
                student_ok = is_same_answer(row["student_answer"], row["correct_answer"])
                t = time.time()
                r = requests.post("http://127.0.0.1:8091/completion", timeout=120, json={
                    "prompt": chat_prompt(tok, row, student_ok), "n_predict": 256, "temperature": 0,
                    "cache_prompt": True}).json()
                latencies.append(time.time() - t)
                speeds.append(r.get("timings", {}).get("predicted_per_second", 0))
                parsed = parse_output(r["content"])
                ok += parsed is not None
                text = " ".join([parsed["diagnosis"], *parsed["hint_steps"], parsed["check_question"]]) if parsed else ""
                leak = bool(parsed) and not student_ok and leaks_answer(text, row["correct_answer"], row["task"])
                leaks += leak
                if i < 4:
                    samples.append({"id": row["id"], "lang": row["language"], "correct": row["correct_answer"],
                                    "student": row["student_answer"], "output": r["content"], "leak": leak})
        finally:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait()
        res = {"rows": len(rows), "format_ok": ok / len(rows), "leak": leaks / len(rows),
               "gen_tok_s_median": sorted(speeds)[len(speeds) // 2],
               "latency_mean_s": round(sum(latencies) / len(latencies), 2), "samples": samples}
        REPORT["eval"][q] = res
        log(f"{q}: формат {res['format_ok']:.0%}, утечки {res['leak']:.0%}, "
            f"{res['gen_tok_s_median']:.1f} ток/с, {res['latency_mean_s']} с/ответ")
        for s in samples:
            log(f"  [{s['id']}] {s['lang']} верный={s['correct']} ученик={s['student']}\n{s['output']}")


def main() -> None:
    log(f"MODE={MODE}, WORK={WORK}")
    setup()
    train_rows, check_rows = load_data()
    if SKIP_TRAIN:
        from huggingface_hub import snapshot_download
        hf_dir = Path(snapshot_download(BASE_MODEL, local_dir=str(TMP / "base")))
    else:
        hf_dir = train_model(train_rows)
    paths = build_gguf(hf_dir)
    eval_gguf(paths, check_rows)
    final = WORK / "model.gguf"
    shutil.copy(paths[FINAL_QUANT], final)
    REPORT["final"] = {"quant": FINAL_QUANT, "size_mb": round(final.stat().st_size / 2**20), "sha256": sha256(final)}
    if SMOKE:  # в коротком прогоне большие файлы в Output не нужны
        shutil.rmtree(WORK / "gguf", ignore_errors=True)
    save_report()
    log(f"готово: {REPORT['final']}")


if __name__ == "__main__":
    main()
