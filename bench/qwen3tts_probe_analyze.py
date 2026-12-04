"""Measure the WAVs of bench/qwen3tts_voice_probe.py (runs locally on the Mac's CPU).

Per WAV: level and brightness (bench/tts_clip_measure.py), pitch (median and spread of
f0 over voiced frames, autocorrelation), harmonics-to-noise ratio over voiced frames (a
breathy voice has a low one), speaking time, and the daemon's own models on the CPU:
- speak_mood.MoodModel: raw arousal, valence and dominance (about 0 to 1), the model the
  input mood tag uses on Frank's voice;
- speak_engines.SpeakerEmbedder: the speaker embedding, to see whether the voice stays
  the same voice from one call to the next.

    .venv/bin/python bench/qwen3tts_probe_analyze.py --dir <folder with results.json and WAVs> \
        [--also name=file.wav ...] --out <metrics.json>

It prints one table per group, each condition averaged over its seeds with the spread
(standard deviation) across seeds, so a difference between two conditions can be read
against the difference between two runs of the same condition.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
from collections import defaultdict

import numpy as np
from scipy.signal import resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import speak_mood  # noqa: E402
from speak_engines import STT_RATE, SpeakerEmbedder  # noqa: E402
from tts_clip_measure import measure, read  # noqa: E402

FRAME_S, HOP_S = 0.040, 0.010
F0_MIN, F0_MAX = 60.0, 400.0
VOICED_PEAK = 0.5        # normalized autocorrelation peak at or above this: a voiced frame


def pitch(x: np.ndarray, rate: int) -> dict:
    """Median f0, its spread in semitones, and the mean harmonics-to-noise ratio over voiced frames."""
    n, hop = int(FRAME_S * rate), int(HOP_S * rate)
    lo, hi = int(rate / F0_MAX), int(rate / F0_MIN)
    window = np.hanning(n)
    wac = np.correlate(window, window, "full")[n - 1:]
    gate = 10 ** (-40 / 20) * np.abs(x).max()
    f0, hnr = [], []
    for start in range(0, len(x) - n, hop):
        frame = x[start:start + n]
        if np.sqrt(np.mean(frame ** 2)) < gate:
            continue
        frame = (frame - frame.mean()) * window
        ac = np.correlate(frame, frame, "full")[n - 1:]
        if ac[0] <= 0:
            continue
        r = (ac / ac[0]) / (wac / wac[0])     # Boersma's window correction
        seg = r[lo:hi]
        # The shortest lag within 10 % of the best peak: a peak at twice the period is as
        # high as the true one, and taking it would halve f0.
        peaks = np.nonzero((seg[1:-1] >= seg[:-2]) & (seg[1:-1] >= seg[2:]) & (seg[1:-1] >= 0.9 * seg.max()))[0]
        lag = lo + (int(peaks[0]) + 1 if len(peaks) else int(np.argmax(seg)))
        peak = float(min(r[lag], 0.999))
        if peak >= VOICED_PEAK:
            f0.append(rate / lag)
            hnr.append(10 * np.log10(peak / (1 - peak)))
    if len(f0) < 10:
        raise RuntimeError(f"only {len(f0)} voiced frames")
    f0 = np.array(f0)
    med = float(np.median(f0))
    semis = 12 * np.log2(f0 / med)
    return {"f0_median_hz": round(med, 1),
            "f0_spread_st": round(float(np.percentile(semis, 90) - np.percentile(semis, 10)), 2),
            "hnr_db": round(float(np.mean(hnr)), 1), "voiced_s": round(len(f0) * HOP_S, 2)}


def speech_seconds(x: np.ndarray, rate: int) -> float:
    """From the first to the last 20 ms frame within 40 dB of the peak."""
    n = int(0.02 * rate)
    rms = np.array([np.sqrt(np.mean(x[i:i + n] ** 2)) for i in range(0, len(x) - n, n)])
    on = np.nonzero(rms > 10 ** (-40 / 20) * np.abs(x).max())[0]
    return round(float((on[-1] - on[0] + 1) * 0.02), 2)


def analyze(path: str, mood, embedder) -> tuple[dict, np.ndarray]:
    x, rate = read(path)
    row = measure(path)
    row.update(pitch(x, rate))
    row["speech_s"] = speech_seconds(x, rate)
    x16 = resample_poly(x, STT_RATE, rate).astype(np.float32)
    scores = mood.score(x16)
    row.update({k: round(scores[k], 3) for k in speak_mood.DIMENSIONS})
    return row, embedder.embed(x16)


COLUMNS = ["lufs", "hf_lf_db", "centroid_hz", "hnr_db", "f0_median_hz", "f0_spread_st", "speech_s",
           "arousal", "valence", "dominance"]


def table(title: str, groups: dict[str, list[dict]]) -> None:
    width = max(len(k) for k in groups)
    print(f"\n{title}")
    print(" " * width, " n", *[f"{c:>16}" for c in COLUMNS])
    for name, rows in groups.items():
        cells = []
        for c in COLUMNS:
            vals = [r[c] for r in rows]
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            cells.append(f"{statistics.mean(vals):>9.2f} ±{sd:<5.2f}")
        print(f"{name:<{width}} {len(rows):>2}", *cells)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--also", action="append", default=[], help="name=file.wav, measured and listed first")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    mood = speak_mood.MoodModel("cpu")
    embedder = SpeakerEmbedder("cpu")
    with open(os.path.join(args.dir, "results.json")) as f:
        results = json.load(f)

    extra = {}
    for item in args.also:
        name, path = item.split("=", 1)
        extra[name], _ = analyze(path, mood, embedder)
    if extra:
        table("reference clips", {k: [v] for k, v in extra.items()})

    by_group: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    embeds: dict[str, dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    cases = []
    for case in results["cases"]:
        row, emb = analyze(os.path.join(args.dir, case["wav"]), mood, embedder)
        cond = re.sub(r"_s\d+$", "", case["name"])
        cases.append({**case, "condition": cond, "metrics": row})
        by_group[case["group"]][cond].append({**row, "frames": case["frames"]})
        embeds[case["group"]][cond].append(emb)
    for group, conds in by_group.items():
        table(group, conds)

    # Is it the same voice from run to run? Mean cosine between the speaker embeddings of
    # different seeds of one condition, and between each condition and the group's first.
    voice = {}
    for group, conds in embeds.items():
        first = next(iter(conds.values()))
        for cond, es in conds.items():
            within = [float(a @ b) for i, a in enumerate(es) for b in es[i + 1:]]
            across = [float(a @ b) for a in es for b in first] if es is not first else []
            voice[f"{group}/{cond}"] = {
                "same_condition_cosine": round(statistics.mean(within), 3) if within else None,
                "to_first_condition_cosine": round(statistics.mean(across), 3) if across else None}
    print("\nspeaker-embedding cosine (same condition across seeds | to the group's first condition)")
    for k, v in voice.items():
        print(f"{k:<40} {v['same_condition_cosine']} | {v['to_first_condition_cosine']}")

    with open(args.out, "w") as f:
        json.dump({"reference": extra, "cases": cases, "voice": voice,
                   "parity": results.get("parity")}, f, indent=1, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
