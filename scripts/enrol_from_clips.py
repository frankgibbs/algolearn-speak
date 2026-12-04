"""Write a voiceprint file enrolled from saved reply clips (docs/DESIGN_REMOTE_DAEMON.md 12.9, 12.11).

Runs on a workstation, never in the daemon's container: the clips are copied out of
SPEAK_REPLY_CLIPS_DIR (docker cp), enrolled here on the CPU with the production code
(speak_speakers.read_clip, enrol_clips; speak_engines.SpeakerEmbedder at SPEAKER_REVISION), and
the file is written in the store's format (version 3, source "reply_clips"):

- without --add: a new file holding this one print (VoiceprintStore.save);
- with --add FILE: a copy of the voiceprint file FILE (version 1, 2 or 3, read as the daemon
  reads it) with this print added to its set (VoiceprintStore.add_print; DECISION (Frank,
  2026-12-03), design 12.11). FILE itself is not changed.

Installing it: back up the live SPEAK_VOICEPRINT_FILE, docker cp this file over it while no call
is connected, and restart the daemon (the store is read at start). A changed set needs ACCEPT
recalibrated on it first (scripts/calibrate_accept.py, design 12.11).

    .venv/bin/python scripts/enrol_from_clips.py --tz America/Los_Angeles --name cold \\
        --add voiceprint.live.json --out voiceprint.json \\
        clips/20261203T154502123456Z-0101.wav [more.wav ...]

Refuses an --out that exists (nothing is overwritten) and stores nothing when enrolment refuses.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import zoneinfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import speak_speakers as spk  # noqa: E402
from speak_engines import SPEAKER_MODEL, SPEAKER_REVISION  # noqa: E402


def write_voiceprint(wavs: list[str], out: str, tz: zoneinfo.ZoneInfo, embed, name: str,
                     add_to: str | None = None) -> dict:
    """Enrol `wavs` as the print `name` and write the voiceprint file `out`: that print alone, or
    with `add_to` a copy of that file with the print added. The print's fields but the embedding."""
    if os.path.exists(out):
        raise FileExistsError(f"{out} exists; not overwritten")
    if add_to is not None:      # checked before the slow enrolment
        with open(add_to, encoding="utf-8") as f:
            data, _ = spk.read_voiceprint(json.load(f))
        if (data["model"], data["revision"]) != (SPEAKER_MODEL, SPEAKER_REVISION):
            raise ValueError(f"{add_to} was not made with {SPEAKER_MODEL}@{SPEAKER_REVISION}; nothing to add to")
        names = [p["name"] for p in data["prints"]]
        if not names:
            raise ValueError(f"{add_to} has no print to add to")
        if name in names:
            raise ValueError(f"{add_to} already has a print named {name!r}")
    e = spk.enrol_clips([spk.read_clip(w) for w in wavs], embed)
    if add_to is None:
        return spk.VoiceprintStore.open(out, tz, SPEAKER_MODEL, SPEAKER_REVISION).save(e, name)
    shutil.copyfile(add_to, out)
    try:
        return spk.VoiceprintStore.open(out, tz, SPEAKER_MODEL, SPEAKER_REVISION).add_print(e, name)
    except BaseException:
        if os.path.exists(out):
            os.unlink(out)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("wavs", nargs="+", help="reply clip .wav files (each with its .json sidecar beside it)")
    parser.add_argument("--out", required=True, help="the voiceprint file to write (must not exist)")
    parser.add_argument("--name", required=True, help="the print's name (e.g. healthy, cold)")
    parser.add_argument("--add", help="a voiceprint file whose prints are kept, this one added")
    parser.add_argument("--tz", required=True, help="the daemon's TZ, for enrolled_at")
    args = parser.parse_args()
    from speak_engines import SpeakerEmbedder
    stored = write_voiceprint(args.wavs, args.out, zoneinfo.ZoneInfo(args.tz), SpeakerEmbedder("cpu").embed,
                              args.name, args.add)
    print(json.dumps(stored, indent=1))


if __name__ == "__main__":
    main()
