"""Calibrate speak_speakers.ACCEPT against one voiceprint (docs/DESIGN_REMOTE_DAEMON.md 12.9).

DECISION (Frank, 2026-12-02): ACCEPT is set just above the highest stranger chunk at each
length, scored against the installed voiceprint, so that no stranger chunk passes. Strangers are
LibriSpeech dev-clean (40 speakers), every file through the Telegram-like Opus round trip of
scripts/calibrate_speaker.py. From each speaker's first SECONDS_PER_SPEAKER of audio,
non-overlapping chunks of each length in LENGTHS are cut and scored with the production code
(SpeakerEmbedder on the CPU, speak_speakers.cosine).

Prints per length: chunks scored, p99, max, which speaker, and the ACCEPT point (the next
thousandth above the max).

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
from speak_engines import STT_RATE, SpeakerEmbedder  # noqa: E402

LENGTHS = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0)
SECONDS_PER_SPEAKER = 240.0


def voiceprint_of(path: str) -> np.ndarray:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if data.get("version") == spk.VOICEPRINT_FILE_VERSION:
        return np.asarray(data["enrolled"]["embedding"], dtype=np.float32)
    if data.get("version") == 1:
        return np.asarray(data["embedding"], dtype=np.float32)
    raise ValueError(f"{path} is not a voiceprint file (version 1 or {spk.VOICEPRINT_FILE_VERSION})")


def speaker_audio(root: str, speaker: str) -> np.ndarray:
    files, audio = speaker_files(root, speaker), []
    while files and sum(len(a) for a in audio) < SECONDS_PER_SPEAKER * STT_RATE:
        audio.append(opus_round_trip(files.pop(0)))
    return np.concatenate(audio)[:int(SECONDS_PER_SPEAKER * STT_RATE)]


def accept_point(max_score: float) -> float:
    """The next thousandth strictly above `max_score`."""
    return (math.floor(max_score * 1000) + 1) / 1000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", help="LibriSpeech/dev-clean")
    parser.add_argument("voiceprint", help="a voiceprint file (SPEAK_VOICEPRINT_FILE format)")
    parser.add_argument("--cache", help="an .npz of the speakers' Opus audio: read when it exists, else written")
    args = parser.parse_args()
    voiceprint = voiceprint_of(args.voiceprint)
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
            scores += [(spk.cosine(embedder.embed(a[i:i + n]), voiceprint), s) for i in range(0, len(a) - n + 1, n)]
        values = np.array([v for v, _ in scores])
        top, who = max(scores)
        points.append((length, accept_point(top)))
        print(f"{length:4.0f}s  chunks {len(values):5d}  p99 {np.percentile(values, 99):.3f}  max {top:.3f} "
              f"(speaker {who})  ACCEPT {accept_point(top):.3f}", flush=True)
    print("ACCEPT = (" + ", ".join(f"({s}, {t:.3f})" for s, t in points) + ")")


if __name__ == "__main__":
    main()
