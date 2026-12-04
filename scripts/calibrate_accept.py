"""Calibrate speak_speakers.ACCEPT against a voiceprint file's prints (docs/DESIGN_REMOTE_DAEMON.md 12.9, 12.11).

DECISION (Frank, 2026-12-02; 12.9): ACCEPT is set above the highest stranger chunk at each
length, so that no stranger chunk passes. DECISION (Frank, 2026-12-03; 12.11): a chunk is scored
against every print of the installed set and takes the best score, so the stranger max is taken
over every print. The point is that max plus GPU_MARGIN, rounded up to the thousandth (12.10: the
daemon scores on CUDA, this script on the CPU, up to 0.0041 apart). Strangers are
LibriSpeech dev-clean (40 speakers), every file through the Telegram-like Opus round trip of
scripts/calibrate_speaker.py. From each speaker's first SECONDS_PER_SPEAKER of audio,
non-overlapping chunks of each length in LENGTHS are cut and scored with the production code
(SpeakerEmbedder on the CPU, speak_speakers.cosine).

Prints per length: chunks scored, p99, max, which speaker and print, and the ACCEPT point.

    .venv/bin/python scripts/calibrate_accept.py /path/to/LibriSpeech/dev-clean voiceprint.json \\
        [--cache audio.npz]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import speak_speakers as spk  # noqa: E402
from calibrate_speaker import opus_round_trip, speaker_files  # noqa: E402
from speak_engines import SPEAKER_MODEL, SPEAKER_REVISION, STT_RATE, SpeakerEmbedder  # noqa: E402

LENGTHS = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0)
SECONDS_PER_SPEAKER = 240.0


def voiceprint_file(path: str) -> dict:
    """A voiceprint file read as the daemon reads it (spk.read_voiceprint: version 1 and 2 as one
    print), as version 3. Raises ValueError on a body the daemon refuses, a file not made with
    SPEAKER_MODEL@SPEAKER_REVISION (the daemon would set it aside), or one with no print."""
    with open(path, encoding="utf-8") as f:
        data, _ = spk.read_voiceprint(json.load(f))
    if (data["model"], data["revision"]) != (SPEAKER_MODEL, SPEAKER_REVISION):
        raise ValueError(f"{path} was made with {data['model']}@{data['revision']}, not "
                         f"{SPEAKER_MODEL}@{SPEAKER_REVISION}")
    if not data["prints"]:
        raise ValueError(f"{path} has no print")
    return data


def prints_of(path: str) -> dict[str, np.ndarray]:
    """{name: embedding} of a voiceprint file's prints (voiceprint_file)."""
    return {p["name"]: np.asarray(p["embedding"], dtype=np.float32) for p in voiceprint_file(path)["prints"]}


def speaker_audio(root: str, speaker: str) -> np.ndarray:
    files, audio = speaker_files(root, speaker), []
    while files and sum(len(a) for a in audio) < SECONDS_PER_SPEAKER * STT_RATE:
        audio.append(opus_round_trip(files.pop(0)))
    return np.concatenate(audio)[:int(SECONDS_PER_SPEAKER * STT_RATE)]


GPU_MARGIN = 0.005      # 12.10: CUDA against CPU, max |d| 0.0041 over 131 checks


def accept_point(max_score: float) -> float:
    """`max_score` + GPU_MARGIN, rounded up to the thousandth."""
    return math.ceil(round((max_score + GPU_MARGIN) * 1000, 6)) / 1000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", help="LibriSpeech/dev-clean")
    parser.add_argument("voiceprint", help="a voiceprint file (SPEAK_VOICEPRINT_FILE format): every print is used")
    parser.add_argument("--cache", help="an .npz of the speakers' Opus audio: read when it exists, else written")
    args = parser.parse_args()
    prints = prints_of(args.voiceprint)
    print(f"prints: {', '.join(prints)}")
    speakers = sorted(os.listdir(args.root))
    if args.cache and os.path.exists(args.cache):
        audio = dict(np.load(args.cache))
    else:
        audio = {s: speaker_audio(args.root, s) for s in speakers}
        if args.cache:
            np.savez(args.cache, **audio)
    embedder = SpeakerEmbedder("cpu")
    points = []
    for length in LENGTHS:
        n = int(length * STT_RATE)
        scores = []
        for s in speakers:
            a = audio[s]
            for i in range(0, len(a) - n + 1, n):
                vector = embedder.embed(a[i:i + n])
                scores += [max((spk.cosine(vector, v), s, name) for name, v in prints.items())]
        values = np.array([v for v, _, _ in scores])
        top, who, by = max(scores)
        points.append((length, accept_point(top)))
        print(f"{length:4.0f}s  chunks {len(values):5d}  p99 {np.percentile(values, 99):.4f}  max {top:.4f} "
              f"(speaker {who}, print {by})  ACCEPT {accept_point(top):.3f}", flush=True)
    print("ACCEPT = (" + ", ".join(f"({s}, {t:.3f})" for s, t in points) + ")")


if __name__ == "__main__":
    main()
