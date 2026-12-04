# Throwaway image for bench/qwen3tts_latency.py, bench/qwen3tts_voice_probe.py and bench/qwen3tts_palette.py, run as a gpuq job (DESIGN_REMOTE_DAEMON.md 13.4).
# Not the speak image. Build from the repo root:
#   docker build -f bench/qwen3tts_latency.Dockerfile -t registry.home.arpa:5000/speak/qwen3tts-bench:<tag> .
# gcc: torch.compile's Triton backend builds a small C launcher at run time.
# flash-attn 2.8.3: the prebuilt wheel for torch 2.8, CUDA 12, cxx11 ABI, CPython 3.11.
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir qwen-tts==0.1.1 nvidia-ml-py==13.580.82 \
    https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl \
    && python -c "import torch, torchaudio, qwen_tts, flash_attn; print(torch.__version__, torchaudio.__version__, flash_attn.__version__)"

WORKDIR /bench
COPY bench/qwen3tts_latency.py bench/qwen3tts_graphs.py bench/qwen3tts_voice_probe.py bench/qwen3tts_palette.py /bench/
