# Окружение для дообучения на локальной NVIDIA GPU — то же, что в Kaggle (Linux + triton).
# Под Windows нет triton, и слои линейного внимания Qwen3.5 считаются медленной эталонной
# реализацией на PyTorch; здесь работают быстрые ядра flash-linear-attention.
#
#   docker build -f docker/train.Dockerfile -t ai-tutor-train .
#   docker run --rm --gpus all -v "S:/hack_09:/work" -w /work -e MODE=smoke ai-tutor-train python kaggle/train.py
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends git curl ca-certificates build-essential \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu128
RUN pip install --no-cache-dir "transformers>=5" "peft>=0.17" accelerate huggingface_hub safetensors \
    sentencepiece protobuf requests numpy pyyaml kernels flash-linear-attention

ENV PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1 USE_HUB_KERNELS=YES
WORKDIR /work
