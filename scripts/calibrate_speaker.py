"""Calibrate speak_speakers.ACCEPT and ENROL_WINDOW_MIN_SCORE for speak_engines.SPEAKER_MODEL (docs/DESIGN_REMOTE_DAEMON.md 12.4).

Runs the production code (speak_speakers.enrol, speak_engines.SpeakerEmbedder on the CPU) over
LibriSpeech dev-clean (40 speakers, https://www.openslr.org/12), every file passed through a
Telegram-like Opus round trip (48 kHz, libopus 24 kbit/s, application voip) and back to 16 kHz:

- each speaker is enrolled from the first ~40 s of their utterances (one capture, as enrol_voice);
- test chunks of 1, 2, 3 and 5 s are cut from their *other* utterances;
- every chunk is scored against every speaker's voiceprint: its own is a target trial, the other
  39 are impostor trials.

Prints, per chunk length, the equal error rate and its threshold, and the false-reject and
false-accept rates at the candidate thresholds. Needs ffmpeg with libopus on PATH.

    .venv/bin/python scripts/calibrate_speaker.py /path/to/LibriSpeech/dev-clean
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import speak_speakers as spk  # noqa: E402
from speak_engines import STT_RATE, SpeakerEmbedder  # noqa: E402

ENROL_SECONDS = 40.0
DURATIONS = (1.0, 1.5, 2.0, 3.0, 5.0)
CHUNKS_PER_DURATION = 10


def opus_round_trip(path: str) -> np.ndarray:
    encode = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ar", "48000", "-ac", "1", "-c:a", "libopus",
                             "-b:a", "24k", "-application", "voip", "-f", "ogg", "-"],
                            check=True, capture_output=True).stdout
    decoded = subprocess.run(["ffmpeg", "-v", "error", "-i", "-", "-ar", str(STT_RATE), "-ac", "1", "-f", "f32le", "-"],
                             input=encode, check=True, capture_output=True).stdout
    return np.frombuffer(decoded, dtype=np.float32).copy()


def speaker_files(root: str, speaker: str) -> list[str]:
    files = []
    for chapter in sorted(os.listdir(os.path.join(root, speaker))):
        directory = os.path.join(root, speaker, chapter)
        files += [os.path.join(directory, f) for f in sorted(os.listdir(directory)) if f.endswith(".flac")]
    return files


def eer(targets: np.ndarray, impostors: np.ndarray) -> tuple[float, float]:
    """(equal error rate, its threshold): the threshold where false rejects and false accepts cross."""
    thresholds = np.unique(np.concatenate([targets, impostors]))
    frr = np.array([np.mean(targets < t) for t in thresholds])
    far = np.array([np.mean(impostors >= t) for t in thresholds])
    i = int(np.argmin(np.abs(frr - far)))
    return float((frr[i] + far[i]) / 2), float(thresholds[i])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", help="LibriSpeech/dev-clean")
    parser.add_argument("--candidates", default="0.80,0.82,0.84,0.86,0.88,0.90,0.92")
    args = parser.parse_args()
    embedder = SpeakerEmbedder("cpu")
    # Measure the enrolment drop rule rather than apply it: every speaker is enrolled, and the
    # windows dropped are reported for clean audio and for audio with 20% of another speaker.
    spk.ENROL_MAX_DROPPED, spk.ENROL_MIN_WINDOWS = 1.0, 0
    contaminated = []
    previous = None
    rng = np.random.default_rng(20261202)
    speakers = sorted(os.listdir(args.root))
    voiceprints: dict[str, np.ndarray] = {}
    tests: dict[float, list[tuple[str, np.ndarray]]] = {d: [] for d in DURATIONS}
    enrol_stats = []
    t0 = time.time()
    for speaker in speakers:
        files = speaker_files(args.root, speaker)
        enrol_audio, used = [], 0
        while used < len(files) and sum(len(a) for a in enrol_audio) < ENROL_SECONDS * STT_RATE:
            enrol_audio.append(opus_round_trip(files[used]))
            used += 1
        audio = np.concatenate(enrol_audio)[:int(ENROL_SECONDS * STT_RATE)]
        e = spk.enrol(audio, [spk.Segment(0.0, len(audio) / STT_RATE, "speech")], embedder.embed)
        voiceprints[speaker] = e.embedding
        if previous is not None:
            mixed = np.concatenate([audio[:int(0.8 * len(audio))], previous[:len(audio) - int(0.8 * len(audio))]])
            c = spk.enrol(mixed, [spk.Segment(0.0, len(mixed) / STT_RATE, "speech")], embedder.embed)
            contaminated.append(c.self_scores["dropped"] / (c.windows + c.self_scores["dropped"]))
        previous = audio
        enrol_stats.append((e.self_scores["median"], e.self_scores["dropped"] / (e.windows + e.self_scores["dropped"])))
        rest = np.concatenate([opus_round_trip(f) for f in files[used:used + 12]])
        for d in DURATIONS:
            n = int(d * STT_RATE)
            for start in rng.integers(0, len(rest) - n, CHUNKS_PER_DURATION):
                tests[d].append((speaker, rest[start:start + n]))
        print(f"{speaker}: enrolled ({e.windows} windows kept, self scores {e.self_scores}), "
              f"{time.time() - t0:.0f}s", flush=True)
    candidates = [float(c) for c in args.candidates.split(",")]
    medians, dropped = [m for m, _ in enrol_stats], [f for _, f in enrol_stats]
    print(f"\nenrolment self-consistency median over speakers: min {min(medians):.3f}, "
          f"median {float(np.median(medians)):.3f}; windows dropped per speaker: max {max(dropped):.0%}, "
          f"median {float(np.median(dropped)):.0%}, p90 {float(np.percentile(dropped, 90)):.0%}")
    print(f"with 20% of another speaker: windows dropped per speaker: min {min(contaminated):.0%}, "
          f"p10 {float(np.percentile(contaminated, 10)):.0%}, median {float(np.median(contaminated)):.0%}")
    print("clean dropped fractions:", sorted(round(x, 2) for x in dropped))
    print("contaminated dropped fractions:", sorted(round(x, 2) for x in contaminated))
    print(f"{len(speakers)} speakers, {CHUNKS_PER_DURATION} chunks per speaker per length; "
          f"{len(speakers) - 1} impostor trials per chunk\n")
    header = "len   EER    at thr | " + " | ".join(f"{c:.3f} FRR/FAR" for c in candidates)
    print(header)
    for d in DURATIONS:
        targets, impostors = [], []
        for speaker, chunk in tests[d]:
            v = embedder.embed(chunk)
            for other, print_ in voiceprints.items():
                (targets if other == speaker else impostors).append(spk.cosine(v, print_))
        targets_a, impostors_a = np.array(targets), np.array(impostors)
        rate, threshold = eer(targets_a, impostors_a)
        cells = " | ".join(f"{np.mean(targets_a < c):5.1%}/{np.mean(impostors_a >= c):5.1%}" for c in candidates)
        print(f"{d:3.1f}s  {rate:5.1%}  {threshold:.3f} | {cells}   "
              f"(target median {np.median(targets_a):.3f}, impostor p99 {np.percentile(impostors_a, 99):.3f}, "
              f"FRR at impostor p99 {np.mean(targets_a < np.percentile(impostors_a, 99)):.1%})",
              flush=True)


if __name__ == "__main__":
    main()
