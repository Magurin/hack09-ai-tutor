# Окружение для дообучения на локальной NVIDIA GPU — то же, что в Kaggle (Linux, torch 2.11, triton).
# Под Windows нет triton, и слои линейного внимания Qwen3.5 считаются медленной эталонной
# реализацией на PyTorch; здесь работают быстрые ядра flash-linear-attention.
# Готовый образ PyTorch качается слоями с докачкой — надёжнее, чем pip-колёса CUDA через Docker Desktop.
#
#   docker build -f docker/train.Dockerfile -t ai-tutor-train .
#   docker run --rm --gpus all -v "S:/hack_09:/work" -e MODE=smoke ai-tutor-train python kaggle/train.py
FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime

RUN pip install --no-cache-dir --break-system-packages --default-timeout=300 --retries 10 \
    "transformers>=5" "peft>=0.17" accelerate huggingface_hub safetensors sentencepiece protobuf \
    requests numpy pyyaml flash-linear-attention

ENV PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1 USE_HUB_KERNELS=NO
WORKDIR /work
