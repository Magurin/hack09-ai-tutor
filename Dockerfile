# Образ решения команды. Базовый образ организатора уже содержит llama.cpp (CPU),
# Python с зависимостями сервиса и базовую модель Qwen3.5-0.8B (/opt/models/base.gguf).
# Сборка базового образа — base/Dockerfile.
ARG BASE_IMAGE=ghcr.io/pavlentiyys/ai-hackathon-base:latest
FROM ${BASE_IMAGE}

WORKDIR /srv/tutor
COPY requirements.txt .
RUN pip3 install --no-cache-dir --break-system-packages -r requirements.txt

COPY app/ app/
COPY prompts/ prompts/
COPY data/train.csv data/synth_xwide.csv data/
COPY models/ models/
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

# PROMPT_VERSION должен совпадать с версией, на которой обучена модель в models/model.gguf
# (она записана в run_report.json Kaggle-ноутбука: config.PROMPT_VERSION)
ENV TUTOR_BACKEND=llamacpp \
    MODEL_PATH=/srv/tutor/models/model.gguf \
    LLAMA_URL=http://127.0.0.1:8081 \
    LLAMA_THREADS=4 \
    PROMPT_STYLE=compact \
    PROMPT_VERSION=2

EXPOSE 8000
ENTRYPOINT ["/entrypoint.sh"]
