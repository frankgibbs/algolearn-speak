"""Assemble the 2026-12-04 emotion-palette call clips from bench/qwen3tts_palette.py's WAVs
(bench only; runs locally on the Mac).

Inputs: the job's custom/ and design/ folders (results.json + WAVs) and their metrics files
from bench/qwen3tts_probe_analyze.py, and the Kokoro reference clip of Lester's voice.

For each condition it takes the seed whose arousal is closest to the condition's mean over
its seeds (the typical take, as bench/qwen3tts_fix_clips.py does). Each voice then gets ONE
fixed filter and ONE gain (bench/tts_clip_match.py's eq_filter, Kokoro's long-term spectrum),
both derived from that voice's calm control clip, and the same filter and gain are applied to
every clip of the voice. So the voice is brought to Kokoro's brightness and the calm clip to
TARGET_LUFS, while an emotion that comes out louder or quieter than calm stays louder or
quieter. A clip that would peak above -1 dBFS raises.

    .venv/bin/python bench/qwen3tts_palette_clips.py --custom DIR --custom-metrics FILE \
        --design DIR --design-metrics FILE --kokoro K.wav --out DIR
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile

import numpy as np
from scipy.io import wavfile
from scipy.signal import fftconvolve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tts_clip_match import eq_filter  # noqa: E402
from tts_clip_measure import lufs, read  # noqa: E402

TARGET_LUFS = -23.0
MAX_PEAK_DB = -1.0
# (file name, voice, condition, one-line description), in play order.
PLAN = [
    ("01-ryan-calm-control", "custom", "calm_none", "Ryan, calm status line, no instruction: the reference"),
    ("02-ryan-sarcastic-none", "custom", "sarcastic_none", "Ryan, sarcastic words, no instruction: what the words alone do"),
    ("03-ryan-sarcastic-a", "custom", "sarcastic_card", "Ryan, sarcastic words + 'Very sarcastic.'"),
    ("04-ryan-sarcastic-b", "custom", "sarcastic_strong", "Ryan, sarcastic words + long mocking/deadpan instruction"),
    ("05-voicedesign-sarcastic", "design", "sarcastic", "VoiceDesign British voice described as heavily, dryly sarcastic"),
    ("06-ryan-annoyed-none", "custom", "annoyed_none", "Ryan, annoyed words, no instruction"),
    ("07-ryan-annoyed-a", "custom", "annoyed_card", "Ryan, annoyed words + 'Very annoyed.'"),
    ("08-ryan-annoyed-b", "custom", "annoyed_strong", "Ryan, annoyed words + irritated/exasperated/clipped instruction"),
    ("09-voicedesign-annoyed", "design", "annoyed", "VoiceDesign voice described as very annoyed, clipped"),
    ("10-ryan-amused-none", "custom", "amused_none", "Ryan, amused words, no instruction"),
    ("11-ryan-amused", "custom", "amused_strong", "Ryan, amused words + 'Very amused, chuckling as you talk.'"),
    ("12-voicedesign-amused", "design", "amused", "VoiceDesign voice described as very amused, chuckling"),
    ("13-ryan-happy", "custom", "happy_card", "Ryan, happy words + 'Very happy.'"),
    ("14-voicedesign-calm-control", "design", "calm_none", "VoiceDesign voice, calm status line, no emotion: its reference"),
]
CONTROL = {"custom": "calm_none", "design": "calm_none"}


def typical(metrics: dict, cond: str) -> dict:
    rows = [c for c in metrics["cases"] if c["condition"] == cond]
    if not rows:
        raise ValueError(f"no cases for condition {cond}")
    mean = statistics.mean(c["metrics"]["arousal"] for c in rows)
    return min(rows, key=lambda c: abs(c["metrics"]["arousal"] - mean))


def lufs_of(x: np.ndarray, rate: int) -> float:
    with tempfile.TemporaryDirectory() as tmp:
        probe = os.path.join(tmp, "probe.wav")
        scale = 0.5 / float(np.abs(x).max())
        wavfile.write(probe, rate, np.round(x * scale * 32767).astype(np.int16))
        return lufs(probe) - 20 * np.log10(scale)


def main() -> int:
    ap = argparse.ArgumentParser()
    for name in ("custom", "custom-metrics", "design", "design-metrics", "kokoro", "out"):
        ap.add_argument(f"--{name}", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    folders = {"custom": args.custom, "design": args.design}
    metrics, results = {}, {}
    for voice, mfile in (("custom", args.custom_metrics), ("design", args.design_metrics)):
        with open(mfile) as f:
            metrics[voice] = json.load(f)
        with open(os.path.join(folders[voice], "results.json")) as f:
            results[voice] = json.load(f)
    ref, ref_rate = read(args.kokoro)

    # One filter and one gain per voice, from its calm control clip.
    chain = {}
    for voice, cond in CONTROL.items():
        case = typical(metrics[voice], cond)
        x, rate = read(os.path.join(folders[voice], case["wav"]))
        if rate != ref_rate:
            raise ValueError(f"{case['wav']} is {rate} Hz, the Kokoro reference is {ref_rate} Hz")
        taps, points = eq_filter(x, ref, rate)
        gain_db = TARGET_LUFS - lufs_of(fftconvolve(x, taps, mode="same"), rate)
        chain[voice] = (taps, gain_db)
        print(f"{voice}: filter from {case['wav']} {points}, gain {gain_db:+.1f} dB")

    listing = []
    for fname, voice, cond, desc in PLAN:
        case = typical(metrics[voice], cond)
        row = next(c for c in results[voice]["cases"] if c["wav"] == case["wav"])
        x, rate = read(os.path.join(folders[voice], case["wav"]))
        taps, gain_db = chain[voice]
        y = fftconvolve(x, taps, mode="same") * 10 ** (gain_db / 20)
        peak_db = 20 * np.log10(float(np.abs(y).max()))
        if peak_db > MAX_PEAK_DB:
            raise ValueError(f"{fname}: peaks at {peak_db:.1f} dBFS after the voice's gain {gain_db:+.1f} dB")
        out = os.path.join(args.out, f"{fname}.wav")
        wavfile.write(out, rate, np.round(y * 32767).astype(np.int16))
        m = case["metrics"]
        listing.append({"file": f"{fname}.wav", "voice": "ryan" if voice == "custom" else "voicedesign",
                        "instruction": row["instruct"], "text": row["text"], "description": desc,
                        "source": case["wav"], "seed": case["seed"], "seconds": round(len(y) / rate, 2),
                        "lufs_after": round(lufs(out), 1), "peak_dbfs": round(peak_db, 1),
                        **{k: m[k] for k in ("arousal", "valence", "f0_median_hz", "speech_s")}})
        print(json.dumps(listing[-1], ensure_ascii=False))
    with open(os.path.join(args.out, "clips.json"), "w") as f:
        json.dump(listing, f, indent=1, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
