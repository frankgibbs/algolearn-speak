"""Write Frank's mood baseline from his kept reply clips (docs/DESIGN_REMOTE_DAEMON.md 13.3).

Runs on a workstation, never in the daemon's container: the clips are copied out of
SPEAK_REPLY_CLIPS_DIR (docker cp), scored here on the CPU with the production code
(speak_mood.MoodModel at MOOD_REVISION, speak_mood.read_mood's span), and the file is written
in the daemon's format (speak_mood.Baseline). Only clips labelled "Frank" with at least
MIN_SPEECH_SECONDS of speech are used. It prints the baseline and the share of those clips in
each label; a label other than neutral or calm above MAX_LABEL_SHARE is reported and the script
exits 2 (the thresholds are retuned before release). Installing it: docker cp the file to
SPEAK_MOOD_BASELINE_FILE while no call is connected; the daemon reads it at start.

    .venv/bin/python scripts/calibrate_mood.py --tz America/Los_Angeles --out mood_baseline.json replies/

Refuses an --out that exists (nothing is overwritten).
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys
import zoneinfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import speak_mood as mood  # noqa: E402
import speak_speakers as spk  # noqa: E402


def frank_clips(directory: str) -> list[tuple]:
    """The clips in `directory` labelled Frank with at least MIN_SPEECH_SECONDS of speech."""
    kept = []
    for wav in sorted(glob.glob(os.path.join(directory, "*.wav"))):
        audio, segments, sidecar = spk.read_clip(wav)
        if sidecar.get("label") != spk.OWNER:
            continue
        _span, speech = mood.speech_span(audio, segments, 0.0)
        if speech >= mood.MIN_SPEECH_SECONDS:
            kept.append((wav, audio, segments))
    return kept


def calibrate(clips: list[tuple], score, made_at: str) -> tuple[mood.Baseline, list[dict], dict[str, float]]:
    """The baseline of `clips`, each clip's raw scores, and the share of the clips in each label."""
    scores = [score(mood.speech_span(audio, segments, 0.0)[0]) for _wav, audio, segments in clips]
    baseline = mood.Baseline.from_scores(scores, made_at)
    counts = collections.Counter(baseline.mood(s).label for s in scores)
    shares = {label: counts.get(label, 0) / len(scores) for label in mood.LABELS}
    return baseline, scores, shares


def over_share(shares: dict[str, float]) -> list[str]:
    return [label for label, share in shares.items()
            if label not in (mood.NEUTRAL, "calm") and share > mood.MAX_LABEL_SHARE]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clips", help="a copy of SPEAK_REPLY_CLIPS_DIR (.wav files with their .json sidecars)")
    parser.add_argument("--out", required=True, help="the baseline file to write (must not exist)")
    parser.add_argument("--tz", required=True, help="the daemon's TZ, for made_at")
    args = parser.parse_args()
    if os.path.exists(args.out):
        raise FileExistsError(f"{args.out} exists; not overwritten")
    clips = frank_clips(args.clips)
    baseline, scores, shares = calibrate(clips, mood.MoodModel("cpu").score, mood.now_iso(zoneinfo.ZoneInfo(args.tz)))
    for (wav, _a, _s), raw in zip(clips, scores):
        m = baseline.mood(raw)
        print(f"{os.path.basename(wav)}  {m.label:<10} " + "  ".join(f"{k} {m.z[k]:+.2f}" for k in mood.DIMENSIONS),
              file=sys.stderr)
    print(json.dumps({"baseline": baseline.to_json(), "shares": {k: round(v, 3) for k, v in shares.items()}}, indent=1))
    over = over_share(shares)
    if over:
        print(f"labels over {mood.MAX_LABEL_SHARE:.0%} of the clips: {', '.join(over)}; retune the rules, "
              f"nothing was written", file=sys.stderr)
        sys.exit(2)
    baseline.save(args.out)


if __name__ == "__main__":
    main()
