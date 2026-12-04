"""A Kokoro reference clip for comparing another TTS against the voice on calls (bench only).

Runs locally on the CPU, never in the speak container. It makes the audio the way the
daemon does (speak_engines.Engines): kokoro's KPipeline(lang_code="a") on
hexgrad/Kokoro-82M at fp32, the persona's voice blend as the weighted sum of the voice
packs (Engines.voice_pack), the persona's speed, split_pattern SENTENCE_SPLIT. The daemon
runs the same call on CUDA; nothing is applied to Kokoro's output afterwards (no gain,
no normalisation), so this file is the signal speak_telegram.to_call_pcm receives.

    .venv/bin/python bench/kokoro_reference_clip.py --voice bm_fable=0.6,bm_lewis=0.4 \
        --speed 1.15 --text "..." --out <file.wav>

Writes 24 kHz 16-bit mono, the format the Qwen3-TTS call clips use.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
from huggingface_hub import snapshot_download
from kokoro import KPipeline
from scipy.io import wavfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from speak_engines import SENTENCE_SPLIT, TTS_RATE  # noqa: E402

MODEL = "hexgrad/Kokoro-82M"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", required=True, help="id=weight,id=weight (weights sum to 1)")
    ap.add_argument("--speed", type=float, required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    blend = [(v.split("=")[0], float(v.split("=")[1])) for v in args.voice.split(",")]
    if abs(sum(w for _, w in blend) - 1.0) > 1e-6:
        raise ValueError(f"voice weights sum to {sum(w for _, w in blend)}, not 1")
    root = snapshot_download(MODEL, allow_patterns=[f"voices/{vid}.pt" for vid, _ in blend])
    packs = {vid: torch.load(os.path.join(root, "voices", f"{vid}.pt"), weights_only=True,
                             map_location="cpu").float() for vid, _ in blend}
    pack = packs[blend[0][0]] if len(blend) == 1 else sum(w * packs[vid] for vid, w in blend).float()

    pipeline = KPipeline(lang_code="a", repo_id=MODEL, device="cpu")
    pieces = [r.audio.detach().cpu().numpy().astype(np.float32).reshape(-1)
              for r in pipeline(args.text, voice=pack, speed=args.speed, split_pattern=SENTENCE_SPLIT)]
    if not pieces:
        raise RuntimeError(f"Kokoro produced no audio for {args.text!r}")
    audio = np.concatenate(pieces)
    peak = float(np.abs(audio).max())
    wavfile.write(args.out, TTS_RATE, (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16))
    print(f"{args.out}: {len(audio) / TTS_RATE:.2f} s, float peak {peak:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
