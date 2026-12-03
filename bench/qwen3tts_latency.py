"""Qwen3-TTS streaming latency benchmark for speak (DESIGN_REMOTE_DAEMON.md section 13.4).

Runs as a gpuq job on patrick's pool GPU (an RTX 3060), image built from
bench/qwen3tts_latency.Dockerfile. It never runs in the speak container.

Model: Qwen3-TTS-12Hz-1.7B-CustomVoice, the only Qwen3-TTS variant with both a fixed
voice (a preset speaker id) and a natural-language instruction per call (the 0.6B
CustomVoice and the Base cloning models take no instruction). One preset speaker
holds Lester's voice; the per-sentence instruction carries the mood.

The qwen-tts package (0.1.1) has no streaming generation: generate_custom_voice
returns the whole waveform. This script streams the way a daemon would: it wraps the
talker's forward so each generated codec frame (12.5 frames per second of audio, 16
codebooks) is collected as it is made, and decodes audio chunks inline with the
package's own speech tokenizer as soon as enough frames exist (first chunk
--first-chunk-frames, then every --chunk-frames, each with --left-context frames of
context, as the package's chunked_decode does). Decoding blocks generation, as a
single-stream pipeline on one GPU would.

Per sentence it records:
- first_audio_ms: call start to the first decoded chunk on the CPU;
- full_ms: call start to the last chunk on the CPU;
- audio_s and the real-time factor full_ms / audio length;
- max_stall_ms: if playback starts when the first chunk lands, the longest wait for a
  later chunk past the moment it is due (0 = no gap);
- stream_vs_full_snr_db: the streamed waveform against one decode of all frames.

It also records model load time, peak VRAM (torch max allocated and reserved, and the
device's used memory from NVML sampled every 100 ms), the GPU and the precision.

    python qwen3tts_latency.py --model /gpuq/in/<set>/Qwen3-TTS-12Hz-1.7B-CustomVoice \
        --dtype bf16 --out /gpuq/out/bf16

Writes the WAVs and results.json under --out. Any error exits non-zero.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import platform
import statistics
import sys
import threading
import time
from datetime import datetime, timezone

import numpy as np
import pynvml
import soundfile as sf
import torch
import transformers

import qwen_tts
from qwen_tts import Qwen3TTSModel

WARMUP = "Okay, let me pull that up for you right now."
# The same eight typical Lester sentences the IndexTTS2 run used (5 to 22 words).
SENTENCES = [
    "Sure, I can do that.",
    "The job finished about ten minutes ago, and it passed.",
    "That one is blocked on you, so here is the question.",
    "I checked the logs on patrick and nothing restarted overnight.",
    "Two of the three forex pairs came in, and the third one is still running on Mattie.",
    "Before we change anything, I want to measure how fast it is, because nobody has timed it yet.",
    "The short answer is yes, but the cost is about four hundred milliseconds before you hear the first word.",
    "If that sounds right to you, I will start the agents now and come back on the call when the numbers land.",
]
# Emotion off is no instruction at all; the two on conditions are instructions.
CONDITIONS = {
    "neutral": "",
    "warm": "Speak in a warm, friendly and reassuring tone.",
    "amused": "Speak with dry amusement, wry and lightly amused, as if holding back a smile.",
}
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
SEED = 1234


class BenchError(RuntimeError):
    pass


class VramSampler:
    """Samples the device's used memory (NVML) every 100 ms."""

    def __init__(self, index: int):
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        self.peak_mib = 0.0
        self.samples = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            used = pynvml.nvmlDeviceGetMemoryInfo(self.handle).used / 2**20
            self.peak_mib = max(self.peak_mib, used)
            self.samples += 1
            time.sleep(0.1)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join()


class Streamer:
    """Collects codec frames from the talker's forward and decodes chunks inline."""

    def __init__(self, tts: Qwen3TTSModel, first_chunk: int, chunk: int, left_context: int):
        self.tts = tts
        self.talker = tts.model.talker
        self.tokenizer = tts.model.speech_tokenizer
        self.eos = tts.model.config.talker_config.codec_eos_token_id
        self.upsample = self.tokenizer.get_decode_upsample_rate()
        self.first_chunk = first_chunk
        self.chunk = chunk
        self.left_context = left_context
        self._orig_forward = self.talker.forward
        # functools.wraps keeps the original signature visible: transformers' generate
        # validates its model kwargs against inspect.signature(forward).
        @functools.wraps(self._orig_forward)
        def forward(*args, **kwargs):
            return self._forward(*args, **kwargs)

        self.talker.forward = forward
        self.reset(None)

    def reset(self, t0):
        self.t0 = t0
        self.frames: list[torch.Tensor] = []
        self.emitted = 0
        self.done = False
        self.chunks: list[np.ndarray] = []
        self.chunk_times: list[float] = []  # seconds since t0 when each chunk was on the CPU

    def _decode(self, end: int):
        start = self.emitted
        ctx = min(self.left_context, start)
        codes = torch.stack(self.frames[start - ctx:end], dim=0)  # (T, 16)
        wavs, _ = self.tokenizer.decode([{"audio_codes": codes}])
        wav = wavs[0][ctx * self.upsample:]
        self.chunks.append(wav)
        self.chunk_times.append(time.perf_counter() - self.t0)
        self.emitted = end

    def _forward(self, *args, **kwargs):
        out = self._orig_forward(*args, **kwargs)
        codec_ids = out.hidden_states[1]
        if codec_ids is not None and not self.done:
            frame = codec_ids[0]
            if int(frame[0]) == self.eos:
                self.done = True
            else:
                self.frames.append(frame)
                pending = len(self.frames) - self.emitted
                need = self.first_chunk if self.emitted == 0 else self.chunk
                if pending >= need:
                    self._decode(len(self.frames))
        return out

    def flush(self):
        if len(self.frames) > self.emitted:
            self._decode(len(self.frames))


def synthesize(tts: Qwen3TTSModel, streamer: Streamer, text: str, speaker: str,
               instruct: str, seed: int) -> dict:
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    streamer.reset(t0)
    input_ids = tts._tokenize_texts([tts._build_assistant_text(text)])
    instruct_ids = [tts._tokenize_texts([tts._build_instruct_text(instruct)])[0]] if instruct else [None]
    gen_kwargs = tts._merge_generate_kwargs()
    codes_list, _ = tts.model.generate(
        input_ids=input_ids,
        instruct_ids=instruct_ids,
        languages=["English"],
        speakers=[speaker],
        non_streaming_mode=True,
        **gen_kwargs,
    )
    streamer.flush()
    full_s = time.perf_counter() - t0
    if not streamer.chunks:
        raise BenchError(f"no audio for {text!r}")
    codes = codes_list[0]
    if codes.shape[0] != len(streamer.frames):
        raise BenchError(f"streamed {len(streamer.frames)} frames, generate returned {codes.shape[0]}")
    wav = np.concatenate(streamer.chunks)
    sr = tts.model.speech_tokenizer.get_output_sample_rate()
    audio_s = len(wav) / sr

    # Playback starts when the first chunk lands; chunk i is due once the audio before
    # it has played.
    first_s = streamer.chunk_times[0]
    played = 0.0
    max_stall = 0.0
    for wav_i, t_i in zip(streamer.chunks, streamer.chunk_times):
        due = first_s + played
        max_stall = max(max_stall, t_i - due)
        played += len(wav_i) / sr

    full_wav = tts.model.speech_tokenizer.decode([{"audio_codes": codes}])[0][0]
    n = min(len(full_wav), len(wav))
    err = float(np.sum((full_wav[:n] - wav[:n]) ** 2))
    sig = float(np.sum(full_wav[:n] ** 2))
    snr = math.inf if err == 0 else 10 * math.log10(sig / err)

    return {
        "text": text,
        "words": len(text.split()),
        "instruct": instruct,
        "seed": seed,
        "frames": len(streamer.frames),
        "chunks": len(streamer.chunks),
        "first_audio_ms": round(first_s * 1000, 1),
        "full_ms": round(full_s * 1000, 1),
        "audio_s": round(audio_s, 3),
        "rtf": round(full_s / audio_s, 3),
        "max_stall_ms": round(max(0.0, max_stall) * 1000, 1),
        "stream_vs_full_snr_db": None if math.isinf(snr) else round(snr, 1),
        "wav": wav,
        "sr": sr,
    }


def summarize(rows: list[dict]) -> dict:
    def stats(key):
        vals = sorted(r[key] for r in rows)
        # p95 of 8 by nearest rank is the maximum.
        p95 = vals[min(len(vals) - 1, math.ceil(0.95 * len(vals)) - 1)]
        return {"min": vals[0], "median": statistics.median(vals), "p95": p95, "max": vals[-1]}

    return {k: stats(k) for k in ("first_audio_ms", "full_ms", "rtf", "max_stall_ms")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", required=True, choices=sorted(DTYPES))
    ap.add_argument("--speaker", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--attn", required=True, choices=["sdpa", "eager"])
    ap.add_argument("--first-chunk-frames", type=int, required=True)
    ap.add_argument("--chunk-frames", type=int, required=True)
    ap.add_argument("--left-context", type=int, required=True)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise BenchError("CUDA is not available")
    os.makedirs(args.out, exist_ok=True)
    dev = torch.cuda.current_device()
    gpu = torch.cuda.get_device_name(dev)
    sampler = VramSampler(dev)
    sampler.start()

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    tts = Qwen3TTSModel.from_pretrained(
        args.model, device_map="cuda:0", dtype=DTYPES[args.dtype], attn_implementation=args.attn,
        local_files_only=True,
    )
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    speakers = tts.get_supported_speakers()
    if args.speaker.lower() not in speakers:
        raise BenchError(f"speaker {args.speaker} not in {speakers}")
    streamer = Streamer(tts, args.first_chunk_frames, args.chunk_frames, args.left_context)
    print(f"loaded in {load_s:.1f} s on {gpu}, {args.dtype}", flush=True)

    cold = synthesize(tts, streamer, WARMUP, args.speaker, "", SEED)
    print(f"cold first sentence: first audio {cold['first_audio_ms']} ms, full {cold['full_ms']} ms", flush=True)

    results = {}
    for cond, instruct in CONDITIONS.items():
        rows = []
        for i, text in enumerate(SENTENCES):
            r = synthesize(tts, streamer, text, args.speaker, instruct, SEED + i)
            sf.write(os.path.join(args.out, f"{cond}_{i + 1:02d}.wav"), r.pop("wav"), r.pop("sr"))
            rows.append(r)
            print(f"{cond} {i + 1}: first {r['first_audio_ms']} ms, full {r['full_ms']} ms, "
                  f"audio {r['audio_s']} s, rtf {r['rtf']}, stall {r['max_stall_ms']} ms, "
                  f"snr {r['stream_vs_full_snr_db']}", flush=True)
        results[cond] = {"instruct": instruct, "summary": summarize(rows), "sentences": rows}

    sampler.stop()
    cold.pop("wav")
    cold.pop("sr")
    out = {
        "run_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "job": os.environ.get("GPUQ_JOB_NAME"),
        "gpu": gpu,
        "precision": args.dtype,
        "talker_dtype": str(tts.model.talker.dtype),
        "speech_tokenizer_dtype": str(tts.model.speech_tokenizer.model.dtype),
        "attn_implementation": args.attn,
        "model": os.path.basename(args.model.rstrip("/")),
        "speaker": args.speaker,
        "language": "English",
        "generation": tts._merge_generate_kwargs(),
        "streaming": {"first_chunk_frames": args.first_chunk_frames, "chunk_frames": args.chunk_frames,
                      "left_context_frames": args.left_context, "frame_ms": 80},
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "cuda": torch.version.cuda, "transformers": transformers.__version__,
                     "qwen_tts": getattr(qwen_tts, "__version__", "0.1.1 (pinned in the image)")},
        "load_s": round(load_s, 2),
        "cold_first_sentence": cold,
        "peak_vram_mib": {
            "torch_max_allocated": round(torch.cuda.max_memory_allocated() / 2**20),
            "torch_max_reserved": round(torch.cuda.max_memory_reserved() / 2**20),
            "device_used_nvml": round(sampler.peak_mib),
            "nvml_samples": sampler.samples,
        },
        "conditions": results,
    }
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ("gpu", "precision", "load_s", "peak_vram_mib")}), flush=True)
    for cond, res in results.items():
        print(cond, json.dumps(res["summary"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
