# Throwaway image for bench/qwen3tts_latency.py, run as a gpuq job (DESIGN_REMOTE_DAEMON.md 13.4).
# Not the speak image. Build from the repo root:
#   docker build -f bench/qwen3tts_latency.Dockerfile -t registry.home.arpa:5000/speak/qwen3tts-bench:<tag> .
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

RUN pip install --no-cache-dir qwen-tts==0.1.1 nvidia-ml-py==13.580.82 \
    && python -c "import torch, torchaudio, qwen_tts; print(torch.__version__, torchaudio.__version__)"

WORKDIR /bench
COPY bench/qwen3tts_latency.py /bench/qwen3tts_latency.py
