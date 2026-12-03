"""Frank's mood baseline from his real turns (docs/DESIGN_REMOTE_DAEMON.md 13.3 and 13.6).

DECISION (Frank, 2026-12-02): no acted calibration session; mood is learnt from his real replies
and the thresholds are re-set over time from the distribution of his real turns. Runs on a
workstation, never in the daemon's container. Two steps:

  seed      Scores kept reply clips (a docker cp of SPEAK_REPLY_CLIPS_DIR) on the CPU with the
            production code (speak_mood.MoodModel, speak_mood.speech_span) and writes them as
            turn-log lines. This made data/mood/turns_seed.jsonl, the turns from before the
            daemon kept a turn log. --before is required: only clips from before it are scored,
            so a reply the turn log also holds (its first line's `at`) is never counted twice.
            A clip whose sidecar has no mood (release 1) is written with mood SEED_UNSCORED.

  baseline  Reads turn logs (the seed and a docker cp of SPEAK_MOOD_TURNS_FILE), keeps the turns
            labelled Frank, matches data/mood/corrections.json (his corrections, ground truth) to
            them by `at`, and writes speak_mood.recalibrate()'s baseline: the median, spread and
            thresholds. It prints the baseline, the threshold moves the corrections forced, and
            the share of his turns in each label.

    .venv/bin/python scripts/calibrate_mood.py seed --before 2026-12-02T20:30:00-08:00 --out turns.jsonl replies/
    .venv/bin/python scripts/calibrate_mood.py baseline --tz America/Los_Angeles --out mood_baseline.json \
        --corrections data/mood/corrections.json data/mood/turns_seed.jsonl mood_turns.jsonl

Installing the baseline: docker cp it to SPEAK_MOOD_BASELINE_FILE while no call is connected, then
restart the daemon (it reads the file at start). When the baseline version changes, the new file
goes in before the image is rebuilt: the new daemon refuses the old version and would not start.
Refuses an --out that exists (nothing is overwritten). A correction whose `at` matches no Frank
turn, or an `at` that appears twice in the turn logs, stops it.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import glob
import json
import os
import sys
import zoneinfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import speak_mood as mood  # noqa: E402
import speak_speakers as spk  # noqa: E402


SEED_UNSCORED = "unscored (release 1 sidecar)"   # the mood of a seed line whose clip showed none


def seed_turns(directory: str, score, before: datetime.datetime) -> tuple[list[dict], int]:
    """Turn-log lines for the clips in `directory` from before `before` with at least
    MIN_SPEECH_SECONDS of speech, any speaker, scored by `score` (MoodModel.score) on speech_span;
    and how many clips were left out for being at or after `before`."""
    turns, later = [], 0
    for wav in sorted(glob.glob(os.path.join(directory, "*.wav"))):
        audio, segments, sidecar = spk.read_clip(wav)
        if datetime.datetime.fromisoformat(sidecar["at"]) >= before:
            later += 1
            continue
        span, speech = mood.speech_span(audio, segments, 0.0)
        if speech < mood.MIN_SPEECH_SECONDS or len(span) < int(mood.MIN_SPEECH_SECONDS * mood.RATE):
            continue
        raw = score(span)
        turns.append({"at": sidecar["at"], "call": sidecar["call"], "speaker": sidecar["label"],
                      **{k: raw[k] for k in mood.DIMENSIONS},
                      "mood": SEED_UNSCORED if sidecar.get("mood") is None else sidecar["mood"],
                      "baseline": "seed: clip scored on the CPU"})
    return turns, later


def frank_turns(paths: list[str], corrections: list[mood.Correction]) -> tuple[list[dict], list[tuple]]:
    """The turns labelled Frank in the turn logs `paths`, and the (turn, correction) pairs."""
    turns, seen = [], {}
    for path in paths:
        for turn in mood.read_turns(path):
            if turn["at"] in seen:
                raise ValueError(f"turn at {turn['at']} is in {seen[turn['at']]} and again in {path}")
            seen[turn["at"]] = path
            if turn["speaker"] == spk.OWNER:
                turns.append(turn)
    by_at = {t["at"]: t for t in turns}
    missing = [c.at for c in corrections if c.at not in by_at]
    if missing:
        raise ValueError(f"corrections match no turn labelled {spk.OWNER}: {missing}")
    return turns, [(by_at[c.at], c) for c in corrections]


def shares(baseline: mood.Baseline, turns: list[dict]) -> dict[str, float]:
    counts = collections.Counter(baseline.mood(t).label for t in turns)
    return {label: round(counts.get(label, 0) / len(turns), 3) for label in mood.LABELS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="step", required=True)
    seed = sub.add_parser("seed", help="score kept reply clips into turn-log lines")
    seed.add_argument("clips", help="a copy of SPEAK_REPLY_CLIPS_DIR (.wav files with their .json sidecars)")
    seed.add_argument("--out", required=True, help="the turn log to write (must not exist)")
    seed.add_argument("--before", required=True, type=datetime.datetime.fromisoformat,
                      help="ISO time with offset; only clips from before it (the turn log's first `at`)")
    base = sub.add_parser("baseline", help="re-derive the baseline from turn logs and corrections")
    base.add_argument("turns", nargs="+", help="turn logs (the seed, a copy of SPEAK_MOOD_TURNS_FILE)")
    base.add_argument("--corrections", required=True, help="Frank's corrections (data/mood/corrections.json)")
    base.add_argument("--out", required=True, help="the baseline file to write (must not exist)")
    base.add_argument("--tz", required=True, help="the daemon's TZ, for made_at")
    args = parser.parse_args()
    if os.path.exists(args.out):
        raise FileExistsError(f"{args.out} exists; not overwritten")
    if args.step == "seed":
        if args.before.tzinfo is None:
            raise ValueError(f"--before {args.before} needs a UTC offset")
        turns, later = seed_turns(args.clips, mood.MoodModel("cpu").score, args.before)
        print(f"{later} clips at or after {args.before.isoformat()} left out", file=sys.stderr)
        with open(args.out, "x", encoding="utf-8") as f:
            for t in turns:
                f.write(json.dumps(t, allow_nan=False) + "\n")
        print(f"{len(turns)} turns written to {args.out}", file=sys.stderr)
        return
    turns, corrected = frank_turns(args.turns, mood.read_corrections(args.corrections))
    baseline, moves = mood.recalibrate(turns, corrected, mood.now_iso(zoneinfo.ZoneInfo(args.tz)))
    for t, c in corrected:
        print(f"corrected {c.at}  now {baseline.mood(t).label}", file=sys.stderr)
    print(json.dumps({"baseline": baseline.to_json(), "moves": moves, "shares": shares(baseline, turns)}, indent=1))
    baseline.save(args.out)


if __name__ == "__main__":
    main()
