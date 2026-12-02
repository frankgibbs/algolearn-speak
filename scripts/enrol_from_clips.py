"""Write a voiceprint file enrolled from saved reply clips (docs/DESIGN_REMOTE_DAEMON.md 12.9).

Runs on a workstation, never in the daemon's container: the clips are copied out of
SPEAK_REPLY_CLIPS_DIR (docker cp), enrolled here on the CPU with the production code
(speak_speakers.read_clip, enrol_clips; speak_engines.SpeakerEmbedder at SPEAKER_REVISION), and
the file is written in the store's format (VoiceprintStore.save, version 2, source
"reply_clips"). Installing it: back up the live SPEAK_VOICEPRINT_FILE, docker cp this file over
it while no call is connected, and restart the daemon (the store is read at start).

    .venv/bin/python scripts/enrol_from_clips.py --tz America/Los_Angeles --out voiceprint.json \\
        clips/20261202T203210032361Z-0035.wav [more.wav ...]

Refuses an --out that exists (nothing is overwritten) and stores nothing when enrolment refuses.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import zoneinfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import speak_speakers as spk  # noqa: E402
from speak_engines import SPEAKER_MODEL, SPEAKER_REVISION  # noqa: E402


def write_voiceprint(wavs: list[str], out: str, tz: zoneinfo.ZoneInfo, embed) -> dict:
    """Enrol `wavs` and write the voiceprint file `out`; the stored fields but the embeddings."""
    if os.path.exists(out):
        raise FileExistsError(f"{out} exists; not overwritten")
    e = spk.enrol_clips([spk.read_clip(w) for w in wavs], embed)
    store = spk.VoiceprintStore.open(out, tz, SPEAKER_MODEL, SPEAKER_REVISION)
    return store.save(e)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("wavs", nargs="+", help="reply clip .wav files (each with its .json sidecar beside it)")
    parser.add_argument("--out", required=True, help="the voiceprint file to write (must not exist)")
    parser.add_argument("--tz", required=True, help="the daemon's TZ, for enrolled_at")
    args = parser.parse_args()
    from speak_engines import SpeakerEmbedder
    stored = write_voiceprint(args.wavs, args.out, zoneinfo.ZoneInfo(args.tz), SpeakerEmbedder("cpu").embed)
    print(json.dumps(stored, indent=1))


if __name__ == "__main__":
    main()
