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
KK_OVERSAMPLE = float(os.getenv("KK_OVERSAMPLE", "1"))     # 1.5 = каждая вторая казахская запись дважды
AUX_PAIRS = os.getenv("AUX_PAIRS", "")                      # CSV с парами ru–kk для задачи перевода
AUX_ROWS: list[dict] = []

EPOCHS = float(os.getenv("EPOCHS", "2"))                    # loss выходит на плато к концу 2-й эпохи
MAX_STEPS = int(os.getenv("MAX_STEPS", "30" if SMOKE else "-1"))
LIMIT_ROWS = int(os.getenv("LIMIT_ROWS", "400" if SMOKE else "0"))
LR = float(os.getenv("LR", "2e-4"))
LORA_R = int(os.getenv("LORA_R", "64"))
LORA_ALPHA = int(os.getenv("LORA_ALPHA", "64"))
LORA_DROPOUT = float(os.getenv("LORA_DROPOUT", "0.05"))
BATCH = int(os.getenv("BATCH", "4"))
GRAD_ACC = int(os.getenv("GRAD_ACC", "4"))
MAX_LEN = int(os.getenv("MAX_LEN", "640"))
PRECISION = os.getenv("PRECISION", "fp16")                  # fp16 | bf16 (Ampere+, не T4) | fp32
GRAD_CKPT = os.getenv("GRAD_CKPT", "0") == "1"
SEED = int(os.getenv("SEED", "42"))
GPUS = os.getenv("GPUS", "0")

QUANTS = [q for q in os.getenv("QUANTS", "Q8_0,Q4_K_M" if SMOKE else "Q8_0,Q6_K,Q5_K_M,Q4_K_M").split(",") if q]
FINAL_QUANT = os.getenv("FINAL_QUANT", "Q8_0")
# Матрица важности (llama-imatrix) на наших обучающих текстах: квантование k-quants сохраняет точнее
# веса, важные для наших ответов. Замер: Q4_K_S 97,1 → 99,1 на check.csv, казахский 96,0 → 98,7.
IMATRIX = os.getenv("IMATRIX", "0") == "1"
IMATRIX_ROWS = int(os.getenv("IMATRIX_ROWS", "200"))      # примеров для калибровки (55% казахских)
EVAL_ROWS = int(os.getenv("EVAL_ROWS", "8"))               # проверка, что GGUF рабочий; качество меряет бенч
EVAL_ALL_QUANTS = os.getenv("EVAL_ALL_QUANTS", "0") == "1"  # иначе проверяется только FINAL_QUANT
EVAL_THREADS = int(os.getenv("EVAL_THREADS", "4"))
SKIP_TRAIN = os.getenv("SKIP_TRAIN", "0") == "1"           # только конвертация базовой модели (сравнение)

os.environ["CUDA_VISIBLE_DEVICES"] = GPUS
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# Быстрые ядра линейного внимания берём из пакета flash-linear-attention (см. setup: ставится и проверяется
# тестом на этой GPU). Автозагрузку ядер с HF Hub выключаем: один предсказуемый путь вместо двух.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
# На T4 ядрам fla не хватает разделяемой памяти GPU (нужно 69,6 КБ при пределе 64 КБ) — тест их отключит сам.
FAST_KERNELS = os.getenv("FAST_KERNELS", "1") == "1"

# Проверка ядер gated delta rule на текущей GPU: прямой и обратный проход в dtype обучения.
_FLA_TEST = r"""
import torch, torch.nn.functional as F
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
import os
dt = torch.bfloat16 if os.environ.get("PRECISION") == "bf16" else torch.float16  # как при обучении
B, T, H, K = 2, 100, 4, 128
q, k, v = (torch.randn(B, T, H, K, device="cuda", dtype=dt, requires_grad=True) for _ in range(3))
g = F.logsigmoid(torch.randn(B, T, H, device="cuda", dtype=torch.float32)).requires_grad_()
beta = torch.rand(B, T, H, device="cuda", dtype=dt).requires_grad_()
o, _ = chunk_gated_delta_rule(q, k, v, g, beta, use_qk_l2norm_in_kernel=True)
o.float().sum().backward()
assert torch.isfinite(o.float()).all() and torch.isfinite(q.grad.float()).all()
print("fla ok", torch.cuda.get_device_name(0), dt)
"""

ON_KAGGLE = Path("/kaggle/working").exists()
WORK = Path(os.getenv("WORK_DIR", "/kaggle/working" if ON_KAGGLE else "_kaggle_out")).resolve()
TMP = Path(os.getenv("TMP_DIR", "/tmp/hack09" if ON_KAGGLE else "_kaggle_tmp")).resolve()
# Готовые бинарники llama.cpp (квантование, проверка на CPU) есть только под Linux. Локально на Windows
# конвертер сразу пишет Q8_0, а квантование и проверку делает Docker-образ (bench/server_speed.py).
NATIVE_BINS = os.getenv("NATIVE_BINS", "1" if sys.platform.startswith("linux") else "0") == "1"
WORK.mkdir(parents=True, exist_ok=True)
TMP.mkdir(parents=True, exist_ok=True)

_here = Path(globals().get("__file__", "train.py")).resolve().parent
ROOT = _here.parent if (_here.parent / "app").is_dir() else _here
sys.path.insert(0, str(ROOT))

#<<INLINE app/leak.py>>
#<<INLINE app/prompting.py>>
from app.leak import is_same_answer, leaks_answer  # INLINED-REMOVE
from app.prompting import (SYSTEM_PROMPT, parse_output, split_hints, target_from_row,  # INLINED-REMOVE
                           target_text, translate_text, user_text)  # INLINED-REMOVE

REPORT: dict = {"mode": MODE, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": {}}
# все параметры запуска — чтобы по отчёту было видно, как обучена модель (в т. ч. версия промпта для сервиса)
REPORT["config"] = {k: v for k, v in globals().items()
                    if k.isupper() and isinstance(v, (str, int, float, bool, list)) and k not in ("AUX_ROWS",)}
REPORT["config"]["PROMPT_VERSION"] = int(os.getenv("PROMPT_VERSION", "1"))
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
    if ON_KAGGLE:
        sh('pip install -q -U "transformers>=5" "peft>=0.17" accelerate huggingface_hub safetensors '
           'sentencepiece protobuf')
    REPORT["fast_kernels"] = False
    if FAST_KERNELS and sys.platform.startswith("linux"):
        if ON_KAGGLE:
            subprocess.run("pip install -q flash-linear-attention", shell=True)
        test = subprocess.run([sys.executable, "-c", _FLA_TEST], capture_output=True, text=True,
                              env={**os.environ, "PRECISION": PRECISION})
        REPORT["fast_kernels"] = test.returncode == 0
        if test.returncode == 0:
            log(test.stdout.strip())
        else:
            err = test.stderr.strip().splitlines()
            REPORT["fast_kernels_error"] = err[-1] if err else ""
            log("fla не работает на этой GPU — обучаю на эталонной реализации PyTorch. Ошибка: "
                + " / ".join(err[-4:]))
        if test.returncode != 0:  # пакет удаляем, иначе transformers всё равно возьмёт его ядра
            subprocess.run("pip uninstall -y -q flash-linear-attention fla-core", shell=True)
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
    # Откуда данные: 1) Kaggle-датасет, приложенный к ноутбуку (tools/kaggle_push.py --data);
    # 2) репозиторий, из которого запущен скрипт; 3) клон REPO_URL.
    attached = sorted(Path("/kaggle/input").rglob("train.csv")) if ON_KAGGLE else []
    if attached:
        data_dir = attached[0].parent
    else:
        root = ROOT
        if not (root / "data" / "train.csv").exists():
            root = TMP / "repo"
            if not root.exists():
                ref = f"--branch {REPO_REF}" if REPO_REF else ""
                sh(f"git clone -q --depth 1 {ref} {REPO_URL} {root}")
        data_dir = root / "data"
        try:
            REPORT["data_commit"] = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                                                   capture_output=True, text=True).stdout.strip()
        except FileNotFoundError:  # в образе без git коммит не узнать — данные всё равно описаны SHA-256
            REPORT["data_commit"] = ""
    REPORT["data_dir"] = str(data_dir)

    def read(path: Path) -> list[dict]:
        with path.open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()[:16]

    train = read(data_dir / "train.csv")
    REPORT["data_sha"] = {"train.csv": sha(data_dir / "train.csv")}
    for extra in EXTRA_CSV:
        path = data_dir / Path(extra).name
        rows = read(path)
        REPORT["data_sha"][path.name] = sha(path)
        log(f"доп. данные {path.name}: {len(rows)}")
        train += rows
    check = read(data_dir / "check.csv")
    rng = random.Random(SEED)
    if KK_OVERSAMPLE > 1:  # казахский режется токенизатором в 1,5 раза мельче русского — даём ему больше примеров
        kk = [r for r in train if r["language"] == "kk"]
        extra = rng.sample(kk, min(len(kk), int(len(kk) * (KK_OVERSAMPLE - 1))))
        train += extra
        log(f"казахские записи продублированы: +{len(extra)}")
    rng.shuffle(train)
    if LIMIT_ROWS:
        train = train[:LIMIT_ROWS]
    if AUX_PAIRS:
        path = data_dir / Path(AUX_PAIRS).name
        AUX_ROWS.extend(read(path)[:LIMIT_ROWS or None])
        REPORT["data_sha"][path.name] = sha(path)
        log(f"пары для задачи перевода ru→kk: {len(AUX_ROWS)}")
    REPORT["train_rows"], REPORT["check_rows"], REPORT["aux_rows"] = len(train), len(check), len(AUX_ROWS)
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
    # --- вспомогательная задача: перевод готового разбора с русского на казахский (только при обучении)
    for pair in AUX_ROWS:
        ru = target_text(pair["ru_diagnosis"], split_hints(pair["ru_hints"]), pair["ru_check"])
        kk = target_text(pair["kk_diagnosis"], split_hints(pair["kk_hints"]), pair["kk_check"])
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": translate_text(ru)}]
        prompt_ids = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False), add_special_tokens=False)["input_ids"]
        target_ids = tok(kk, add_special_tokens=False)["input_ids"] + [end_id]
        if len(prompt_ids) + len(target_ids) <= MAX_LEN:
            examples.append({"input_ids": prompt_ids + target_ids,
                             "labels": [-100] * len(prompt_ids) + target_ids})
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
    # bf16: базовые веса в bf16, LoRA-адаптеры peft держит в fp32; fp16/fp32: всё в fp32 + autocast
    model = AutoModelForImageTextToText.from_pretrained(
        base_dir, dtype=torch.bfloat16 if PRECISION == "bf16" else torch.float32)
    lm_linear = sorted({
        name for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear)
        and not any(s in name for s in ("visual", "vision", "lm_head", "mtp", "embed"))
        and min(mod.in_features, mod.out_features) >= 64  # in_proj_a/b: 16 выходов, LoRA там не нужна
    })
    kinds: dict[str, int] = {}
    for name in lm_linear:
        kinds[name.rsplit(".", 1)[-1]] = kinds.get(name.rsplit(".", 1)[-1], 0) + 1
    REPORT["lora_targets"] = kinds
    log(f"LoRA на {len(lm_linear)} линейных слоях: {kinds}")

    model = get_peft_model(model, LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                                             target_modules=lm_linear, bias="none"))
    if GRAD_CKPT:  # пересчёт активаций при обратном проходе: дольше на ~30%, памяти в разы меньше
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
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
        save_strategy="no", report_to="none", fp16=PRECISION == "fp16", bf16=PRECISION == "bf16",
        seed=SEED, data_seed=SEED, remove_unused_columns=False,
        dataloader_num_workers=0 if os.name == "nt" else 2,  # на Windows collate из замыкания не пиклится
    )
    class AnswerOnlyTrainer(Trainer):
        """Два ускорения обучения, которые не меняют сам loss.

        1. Логиты считаем только для токенов ответа. Словарь Qwen3.5 — 248 тыс. токенов, и логиты по всему
           промпту (а loss по нему всё равно не считается) занимают больше памяти, чем вся остальная модель.
        2. Батчи собираем из примеров близкой длины — меньше паддинга.
        """

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs["labels"]
            core = model.get_base_model() if hasattr(model, "get_base_model") else model
            hidden = core.model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                                use_cache=False)[0]
            keep = labels[:, 1:] != -100                      # позиция t предсказывает токен t+1
            logits = core.lm_head(hidden[:, :-1][keep])
            loss = torch.nn.functional.cross_entropy(logits.float(), labels[:, 1:][keep])
            return (loss, {"loss": loss}) if return_outputs else loss

        def get_train_dataloader(self):
            ds, rng = self.train_dataset, random.Random(SEED)
            order = sorted(range(len(ds)), key=lambda i: len(ds[i]["input_ids"]))
            batches = [order[i:i + BATCH] for i in range(0, len(order), BATCH)]

            class ShuffledBatches(torch.utils.data.Sampler):
                def __iter__(self):                           # новый порядок батчей на каждой эпохе
                    rng.shuffle(batches)
                    return iter(batches)

                def __len__(self):
                    return len(batches)

            return torch.utils.data.DataLoader(ds, batch_sampler=ShuffledBatches(), collate_fn=self.data_collator)

    trainer = AnswerOnlyTrainer(model=model, args=args, train_dataset=examples, data_collator=collate)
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

def calibration_text(rows: list[dict]) -> str:
    """Калибровочный текст для llama-imatrix: диалоги в точном формате чата Qwen, с эталонными ответами."""
    rng = random.Random(SEED + 1)
    rows = list(rows)
    rng.shuffle(rows)
    n_kk = int(IMATRIX_ROWS * 0.55)
    kk = [r for r in rows if r["language"] == "kk"][:n_kk]
    picked = kk + [r for r in rows if r["language"] == "ru"][:IMATRIX_ROWS - n_kk]
    parts = []
    for r in picked:
        student_ok = r["is_correct"].strip().lower() == "true"
        parts.append("<|im_start|>system\n" + SYSTEM_PROMPT + "<|im_end|>\n<|im_start|>user\n"
                     + user_text(r, student_ok) + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                     + target_from_row(r) + "<|im_end|>\n")
    return "".join(parts)


@step("gguf")
def build_gguf(hf_dir: Path, train_rows: list[dict] | None = None) -> dict[str, Path]:
    src = TMP / "llama.cpp"
    if not src.exists():
        sh(f"git clone -q --depth 1 --branch {LLAMA_TAG} https://github.com/ggml-org/llama.cpp {src}")
    out_dir = WORK / "gguf"
    out_dir.mkdir(exist_ok=True)
    if not NATIVE_BINS:  # квантование из bf16 потом делает Docker-образ с llama-quantize
        paths = {}
        for outtype, name in (("q8_0", "Q8_0"), ("bf16", "bf16")):
            dst = out_dir / f"model-{name}.gguf"
            sh(f'"{sys.executable}" "{src / "convert_hf_to_gguf.py"}" "{hf_dir}" --outtype {outtype} '
               f'--outfile "{dst}" > "{TMP / ("convert-" + name + ".log")}" 2>&1')
            paths[name] = dst
        REPORT["gguf_mb"] = {k: round(p.stat().st_size / 2**20) for k, p in paths.items()}
        return {"Q8_0": paths["Q8_0"]}
    bins = TMP / "llama-bin"
    if not bins.exists():
        bins.mkdir()
        import tarfile
        import urllib.request

        url = (f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/"
               f"llama-{LLAMA_TAG}-bin-ubuntu-x64.tar.gz")
        log(f"скачиваю {url}")
        archive = TMP / "llama-bin.tar.gz"
        urllib.request.urlretrieve(url, archive)
        with tarfile.open(archive) as tar:
            tar.extractall(bins)
        for f in bins.rglob("*"):  # права на запуск сохраняются не везде
            if f.is_file() and f.name.startswith("llama-"):
                f.chmod(0o755)
    server = next(bins.rglob("llama-server"))
    os.environ["LD_LIBRARY_PATH"] = f"{server.parent}:{os.environ.get('LD_LIBRARY_PATH', '')}"
    REPORT["llama_bin_dir"] = str(server.parent)

    full = TMP / "model-bf16.gguf"
    sh(f"{sys.executable} {src}/convert_hf_to_gguf.py {hf_dir} --outtype bf16 --outfile {full}")
    imatrix_flag = ""
    if IMATRIX and train_rows:
        calib = TMP / "imatrix-calib.txt"
        calib.write_text(calibration_text(train_rows), encoding="utf-8")
        imat = WORK / "imatrix.dat"
        t = time.time()
        sh(f"{server.parent / 'llama-imatrix'} -m {full} -f {calib} -o {imat} --parse-special "
           f"-t {os.cpu_count()} -c 512 > {TMP / 'imatrix.log'} 2>&1")
        REPORT["imatrix"] = {"rows": IMATRIX_ROWS, "seconds": round(time.time() - t), "sha256": sha256(imat)[:16]}
        log(f"матрица важности: {REPORT['imatrix']}")
        imatrix_flag = f"--imatrix {imat} "
    paths: dict[str, Path] = {}
    for q in QUANTS:
        dst = out_dir / f"model-{q}.gguf"
        flag = imatrix_flag if q.upper().startswith(("Q2", "Q3", "Q4", "Q5", "Q6", "IQ")) else ""
        sh(f"{server.parent / 'llama-quantize'} {flag}{full} {dst} {q} > {TMP / ('quantize-' + q + '.log')} 2>&1")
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
        if not EVAL_ALL_QUANTS and q != FINAL_QUANT:
            continue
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
    paths = build_gguf(hf_dir, train_rows)
    if NATIVE_BINS:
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
