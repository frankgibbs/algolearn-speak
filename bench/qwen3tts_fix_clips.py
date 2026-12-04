"""Assemble the 2026-12-04 call clips from the voice-probe WAVs (bench only; runs locally).

Inputs: the two probe folders (results.json + WAVs, as collected from the gpuq jobs
speak-tts-probe-qwen3tts-20261204a-tensor and ...b-tensor), their metrics files from
bench/qwen3tts_probe_analyze.py, the Kokoro reference clip and the clip Frank heard.

For each condition it takes the seed whose arousal score is closest to the condition's
mean over its seeds (the typical take, not the best one). The P2 clips are the model's
output untouched (no gain, no filter), so a louder or quieter emotion stays louder or
quieter. Only the clips named "eq" are filtered and set to TARGET_LUFS
(bench/tts_clip_match.py, the Kokoro reference's long-term spectrum).

    .venv/bin/python bench/qwen3tts_fix_clips.py --custom DIR --custom-metrics FILE \
        --design DIR --design-metrics FILE --kokoro K.wav --heard F-neutral_07.wav --out DIR
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

TARGET_LUFS = -23.0
# (clip name, group, condition)
PLAN = [
    ("P2-ryan-1-neutral", "instruct_ryan", "none"),
    ("P2-ryan-2-bench-warm", "instruct_ryan", "bench_warm"),
    ("P2-ryan-3-very-happy", "instruct_ryan", "card_happy"),
    ("P2-ryan-4-very-angry", "instruct_ryan", "card_angry"),
    ("P2-ryan-5-very-sad", "instruct_ryan", "card_sad"),
    ("P2-ryan-6-strong-amused", "instruct_ryan", "strong_amused"),
    ("P2-ryan-7-strong-serious", "instruct_ryan", "strong_serious"),
    ("P2-aiden-1-neutral", "instruct_aiden", "none"),
    ("P2-aiden-2-strong-excited", "instruct_aiden", "strong_excited"),
    ("P2-aiden-3-very-sad", "instruct_aiden", "card_sad"),
    ("P2-design-1-neutral", "design", "none"),
    ("P2-design-2-angry", "design", "angry"),
    ("P2-design-3-serious", "design", "serious"),
]


def typical(metrics: dict, group: str, cond: str) -> dict:
    rows = [c for c in metrics["cases"] if c["group"] == group and c["condition"] == cond]
    mean = statistics.mean(c["metrics"]["arousal"] for c in rows)
    return min(rows, key=lambda c: abs(c["metrics"]["arousal"] - mean))


def main() -> int:
    ap = argparse.ArgumentParser()
    for name in ("custom", "custom-metrics", "design", "design-metrics", "kokoro", "heard", "out"):
        ap.add_argument(f"--{name}", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sources = {}
    for folder, mfile in ((args.custom, args.custom_metrics), (args.design, args.design_metrics)):
        with open(mfile) as f:
            m = json.load(f)
        for group in {c["group"] for c in m["cases"]}:
            sources[group] = (folder, m)

    def out(name):
        return os.path.join(args.out, f"{name}_07.wav")

    match = [sys.executable, os.path.join(HERE, "tts_clip_match.py")]
    shutil.copyfile(args.heard, out("P1-1-aiden-as-heard"))
    subprocess.run(match + ["--lufs", str(TARGET_LUFS), "--ref", args.kokoro, "--out", out("P1-2-aiden-eq"), args.heard],
                   check=True)

    picked = {}
    for name, group, cond in PLAN:
        folder, m = sources[group]
        case = typical(m, group, cond)
        shutil.copyfile(os.path.join(folder, case["wav"]), out(name))
        picked[name] = {"source": case["wav"], "instruct": case["instruct"], "seed": case["seed"],
                        **{k: case["metrics"][k] for k in ("lufs", "hf_lf_db", "f0_median_hz", "speech_s",
                                                         "arousal", "valence")}}
        print(name, json.dumps(picked[name], ensure_ascii=False))
    subprocess.run(match + ["--lufs", str(TARGET_LUFS), "--ref", args.kokoro, "--out", out("P1-3-ryan-eq"),
                            os.path.join(args.custom, picked["P2-ryan-1-neutral"]["source"])], check=True)
    with open(os.path.join(args.out, "clips.json"), "w") as f:
        json.dump(picked, f, indent=1, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
