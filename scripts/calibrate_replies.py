"""Check speak_speakers.ACCEPT against Frank's real reply clips (docs/DESIGN_REMOTE_DAEMON.md 12.10).

Runs on a workstation, never in the container, over reply clips copied off the speak_state volume
with `docker cp` (design 12.8) and the voiceprint file copied the same way. The embedder runs on
the CPU; scores are not rounded.

1. Daemon (CUDA) against CPU: each clip's chunks and sentences are cut as label_transcript cuts
   them and scored against the voiceprint as it stood when the reply was scored (the anchor plus
   the refinement windows stored before the reply; design 12.6). A logged check with the same
   kind and seconds covers the same audio (a check that took in the 0.5 s pre-roll is longer in
   the log than in the clip, and finds no match); the logged score (the daemon's on CUDA, rounded
   to 3 decimals) is compared with the CPU score. Only replies scored with this file's enrolment
   are used.
2. Frank's chunks: the chunks of the replies of the calls named by --frank-calls (Frank alone),
   scored against the voiceprint file's current embedding, are counted per length bucket against
   the current ACCEPT table and the --proposed one. Each call is also replayed in order to find
   the first reply that would authenticate it (every chunk at ACCEPT, no sentence of
   SEGMENT_MIN_SECONDS or more under REJECT).
3. Strangers: LibriSpeech dev-clean through the Opus round trip (the --cache of
   scripts/calibrate_accept.py), non-overlapping chunks of each length in LENGTHS, scored against
   the same embedding: max, p99.9 and p99 per length, and how many pass each table.

    .venv/bin/python scripts/calibrate_replies.py REPLIES_DIR voiceprint.json LIBRI_ROOT \\
        --cache libri_opus.npz --frank-calls 22f1918f:3,ecea8eca:1,08f8286c:1 \\
        --proposed 2:0.96,3:0.96,... [--scores-out scores.npz]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import speak_speakers as spk  # noqa: E402
from calibrate_accept import LENGTHS, speaker_audio  # noqa: E402
from speak_engines import STT_RATE, SpeakerEmbedder  # noqa: E402

BUCKETS = ((2.0, 3.0), (3.0, 4.0), (4.0, 5.0), (5.0, 6.0), (6.0, 8.0), (8.0, 10.0), (10.0, 15.0), (15.0, 1e9))
# Sentences scored alone from 2 s: the daemon's SEGMENT_MIN_SECONDS was 2.0 until 2026-12-02 20:23
# (design 16.2), so logged sentence checks of 2 to 3 s exist and are compared too.
COMPARE_SEGMENT_MIN_SECONDS = 2.0


def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def print_at(store: dict, at: str) -> np.ndarray:
    """The voiceprint as the daemon held it at `at`: the anchor weighted by its window count plus
    every refinement window stored at or before `at` (speak_speakers.VoiceprintStore._refine)."""
    e = store["enrolled"]
    when = datetime.fromisoformat(at)
    total = unit(e["anchor"]) * e["anchor_windows"]
    for w in store["windows"]:
        if datetime.fromisoformat(w["at"]) <= when:
            total = total + unit(w["embedding"])
    return unit(total)


def parse_table(text: str) -> tuple[tuple[float, float], ...]:
    points = tuple((float(s), float(t)) for s, t in (p.split(":") for p in text.split(",")))
    if [s for s, _ in points] != sorted(s for s, _ in points):
        raise ValueError(f"--proposed points must be in increasing seconds: {text}")
    return points


def accept(points, seconds: float) -> float:
    return spk._interpolate(points, seconds)


def cuts(audio: np.ndarray, segments, segment_min: float) -> list[tuple[str, float, list]]:
    """(kind, seconds, spans) of every check label_transcript would take, chunk then its sentences
    (a sentence is listed whatever its chunk scored; the caller decides)."""
    out = []
    for c in spk.chunks_of(segments, len(audio) / STT_RATE):
        out.append(("chunk", c.seconds, list(c.spans)))
        if len(c.segments) > 1:
            out += [("segment", s.end - s.start, [(s.start, s.end)]) for s in c.segments
                    if s.end - s.start >= segment_min]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("replies", help="a copy of SPEAK_REPLY_CLIPS_DIR")
    parser.add_argument("voiceprint", help="a copy of SPEAK_VOICEPRINT_FILE (version 2)")
    parser.add_argument("libri", help="LibriSpeech/dev-clean")
    parser.add_argument("--cache", required=True, help="the speakers' Opus audio (.npz): read when it exists, else written")
    parser.add_argument("--frank-calls", required=True, help="comma-separated call keys where only Frank spoke")
    parser.add_argument("--proposed", required=True, help="the proposed ACCEPT table, seconds:score,...")
    parser.add_argument("--scores-out", help="write the stranger and Frank scores here (.npz)")
    args = parser.parse_args()

    with open(args.voiceprint, encoding="utf-8") as f:
        store = json.load(f)
    if store.get("version") != spk.VOICEPRINT_FILE_VERSION:
        raise ValueError(f"{args.voiceprint} is not a version {spk.VOICEPRINT_FILE_VERSION} voiceprint file")
    live = unit(store["enrolled"]["embedding"])
    enrolled_at = datetime.fromisoformat(store["enrolled"]["enrolled_at"])
    current, proposed = spk.ACCEPT, parse_table(args.proposed)
    frank_calls = args.frank_calls.split(",")
    embedder = SpeakerEmbedder("cpu")

    def score(audio, spans, voiceprint) -> float:
        return spk.cosine(embedder.embed(spk.chunk_audio(audio, spans)), voiceprint)

    # 1 and 2: the reply clips
    diffs, frank, per_call = [], [], {c: [] for c in frank_calls}
    for wav in sorted(glob.glob(os.path.join(args.replies, "*.wav"))):
        audio, segments, side = spk.read_clip(wav)
        if datetime.fromisoformat(side["at"]) > enrolled_at and side["checks"]:
            then = print_at(store, side["at"])
            planned = cuts(audio, segments, COMPARE_SEGMENT_MIN_SECONDS)
            keys = [(k, round(s, 2)) for k, s, _ in planned]
            # a kind and length that occurs twice in one reply cannot be matched to its logged check
            mine = {key: spans for key, (_, _, spans) in zip(keys, planned) if keys.count(key) == 1}
            for logged in side["checks"]:
                spans = mine.get((logged["kind"], round(logged["seconds"], 2)))
                if spans is not None:
                    diffs.append(logged["score"] - score(audio, spans, then))
        if side["call"] in per_call:
            planned = cuts(audio, segments, spk.SEGMENT_MIN_SECONDS)
            speech = sum(s for k, s, _ in planned if k == "chunk")
            # label_transcript scores nothing in a reply under MIN_VERIFY_SECONDS of speech
            checks = [] if speech < spk.MIN_VERIFY_SECONDS else [
                {"kind": kind, "seconds": seconds, "score": score(audio, spans, live)} for kind, seconds, spans in planned]
            per_call[side["call"]].append((side["at"], speech, checks))
            frank += [(c["seconds"], c["score"]) for c in checks if c["kind"] == "chunk"]

    diffs = np.array(diffs)
    print(f"daemon (CUDA, logged to 3 decimals) minus CPU, same audio and print: {len(diffs)} checks; "
          f"mean {np.mean(diffs):+.4f}, mean |d| {np.mean(np.abs(diffs)):.4f}, p95 |d| "
          f"{np.percentile(np.abs(diffs), 95):.4f}, max |d| {np.max(np.abs(diffs)):.4f}", flush=True)

    # 3: strangers
    speakers = sorted(os.listdir(args.libri))
    if os.path.exists(args.cache):
        libri = dict(np.load(args.cache))
    else:
        libri = {s: speaker_audio(args.libri, s) for s in speakers}
        np.savez(args.cache, **libri)
    strangers: dict[float, np.ndarray] = {}
    for length in LENGTHS:
        n = int(length * STT_RATE)
        v = np.array([spk.cosine(embedder.embed(libri[s][i:i + n]), live)
                      for s in speakers for i in range(0, len(libri[s]) - n + 1, n)])
        strangers[length] = v
        print(f"strangers {length:4.0f}s: {len(v):5d} chunks  p99 {np.percentile(v, 99):.4f}  "
              f"p99.9 {np.percentile(v, 99.9):.4f}  max {v.max():.4f}  "
              f"current {accept(current, length):.3f} (margin {accept(current, length) - v.max():+.4f}, "
              f"{int((v >= accept(current, length)).sum())} pass)  "
              f"proposed {accept(proposed, length):.3f} (margin {accept(proposed, length) - v.max():+.4f}, "
              f"{int((v >= accept(proposed, length)).sum())} pass)", flush=True)

    print("\nFrank's chunks (calls " + ", ".join(frank_calls) + "), CPU, against the file's current print:")
    for lo, hi in BUCKETS:
        rows = [(s, v) for s, v in frank if lo <= s < hi]
        if not rows:
            continue
        sc = np.array([v for _, v in rows])
        cur = np.mean([v >= accept(current, s) for s, v in rows])
        new = np.mean([v >= accept(proposed, s) for s, v in rows])
        print(f"  [{lo:g}, {hi:g}) s: {len(rows):3d} chunks  median {np.median(sc):.3f}  min {sc.min():.3f}  "
              f"pass current {cur:6.1%}  proposed {new:6.1%}")
    print(f"  all: {len(frank)} chunks  pass current {np.mean([v >= accept(current, s) for s, v in frank]):.1%}  "
          f"proposed {np.mean([v >= accept(proposed, s) for s, v in frank]):.1%}")

    def authenticates(speech: float, checks: list[dict], points) -> bool:
        chunks = [c for c in checks if c["kind"] == "chunk"]
        return speech >= spk.MIN_VERIFY_SECONDS and all(c["score"] >= accept(points, c["seconds"]) for c in chunks) \
            and all(c["score"] >= spk.REJECT for c in checks if c["kind"] == "segment")

    print("\nReplies that would authenticate each call (label Frank by score), replies in order:")
    for call, replies in per_call.items():
        replies.sort()
        for name, points in (("current", current), ("proposed", proposed)):
            ok = [i + 1 for i, (_, speech, checks) in enumerate(replies) if authenticates(speech, checks, points)]
            scored = sum(1 for _, speech, _ in replies if speech >= spk.MIN_VERIFY_SECONDS)
            print(f"  {call}: {len(replies)} replies ({scored} with 2 s of speech); {name}: first at reply "
                  f"{ok[0] if ok else None}, {len(ok)} of {scored} would authenticate")

    if args.scores_out:
        np.savez(args.scores_out, frank=np.array(frank), diffs=diffs,
                 **{f"strangers_{length:g}": v for length, v in strangers.items()})


if __name__ == "__main__":
    main()
