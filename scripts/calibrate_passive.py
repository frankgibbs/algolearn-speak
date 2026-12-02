"""Check passive enrolment (speak_speakers.bootstrap, learn's refinement; docs/DESIGN_REMOTE_DAEMON.md 12.6)
against other voices mixed into the pool.

Same corpus and channel as scripts/calibrate_speaker.py: LibriSpeech dev-clean (40 speakers), every
file through a Telegram-like Opus round trip. Each speaker's audio is cut into the production's 3 s
windows (speak_speakers.reply_windows) and embedded once on the CPU; the first POOL_WINDOWS
are the pool's, the rest are held out as test windows.

For every speaker as the owner, with another speaker as the intruder (fixed seed), pools of two
calls of 16 windows (48 s) each are built with a share of the intruder's windows, and bootstrap is
run on them. Printed per share: how often a voiceprint is promoted, and for those promoted the
false "Frank" rate of the intruder's and of every other speaker's held-out windows against it at
accept_for(3 s), the false "not Frank" rate of the owner's, and the share of the intruder's
windows inside the voiceprint. Also: a call that is wholly the intruder's, and the refinement
gate (impostor windows against an anchor at accept_for(3 s)).

    .venv/bin/python scripts/calibrate_passive.py /path/to/LibriSpeech/dev-clean
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import speak_speakers as spk  # noqa: E402
from calibrate_speaker import opus_round_trip, speaker_files  # noqa: E402
from speak_engines import STT_RATE, SpeakerEmbedder  # noqa: E402

CALL_WINDOWS = 16
POOL_WINDOWS = 2 * CALL_WINDOWS
TEST_WINDOWS = 15
SHARES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)


def windows_of(root: str, speaker: str, embedder: SpeakerEmbedder) -> np.ndarray:
    files = speaker_files(root, speaker)
    need = (POOL_WINDOWS + TEST_WINDOWS) * spk.ENROL_WINDOW_SECONDS * STT_RATE
    audio, used = [], 0
    while used < len(files) and sum(len(a) for a in audio) < need:
        audio.append(opus_round_trip(files[used]))
        used += 1
    a = np.concatenate(audio)
    return spk.reply_windows(a, [spk.Segment(0.0, len(a) / STT_RATE, "speech")], embedder.embed)


def pool(owner: np.ndarray, intruder: np.ndarray, share: float, rng) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Two calls of CALL_WINDOWS; `share` of each call's windows are the intruder's, placed at random."""
    calls, vectors, is_intruder = [], [], []
    k = int(round(share * CALL_WINDOWS))
    for c in range(2):
        mine = owner[c * CALL_WINDOWS:(c + 1) * CALL_WINDOWS]
        theirs = intruder[c * CALL_WINDOWS:(c + 1) * CALL_WINDOWS]
        slots = set(rng.choice(CALL_WINDOWS, k, replace=False).tolist())
        for i in range(CALL_WINDOWS):
            vectors.append(theirs[i] if i in slots else mine[i])
            is_intruder.append(i in slots)
            calls.append(f"call{c}")
    return calls, np.stack(vectors), np.array(is_intruder)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", help="LibriSpeech/dev-clean")
    parser.add_argument("--cache", help="an .npz of the speakers' windows: read when it exists, else written")
    args = parser.parse_args()
    rng = np.random.default_rng(20261202)
    speakers = sorted(os.listdir(args.root))
    t0 = time.time()
    data = {}
    cached = dict(np.load(args.cache)) if args.cache and os.path.exists(args.cache) else None
    embedder = None if cached is not None else SpeakerEmbedder("cpu")
    for s in speakers:
        w = cached[s] if cached is not None else windows_of(args.root, s, embedder)
        if len(w) < POOL_WINDOWS + TEST_WINDOWS:
            print(f"{s}: only {len(w)} windows, skipped", flush=True)
            continue
        data[s] = (w[:POOL_WINDOWS], w[POOL_WINDOWS:POOL_WINDOWS + TEST_WINDOWS])
        print(f"{s}: {len(w)} windows, {time.time() - t0:.0f}s", flush=True)
    if args.cache and cached is None:
        np.savez(args.cache, **{s: np.concatenate(v) for s, v in data.items()})
    names = sorted(data)
    accept3 = spk.accept_for(3.0)
    print(f"\n{len(names)} speakers; two calls of {CALL_WINDOWS} windows (3 s); tests at accept_for(3s) = {accept3:.3f}")
    print("share | promoted | intruder FAR | others FAR | owner FRR | intruder share in print | majority taken")
    for share in SHARES:
        promoted, far_i, far_o, frr, inside, flipped = 0, [], [], [], [], 0
        for owner in names:
            intruder = names[(names.index(owner) + 1 + int(rng.integers(len(names) - 1))) % len(names)]
            calls, vectors, is_intruder = pool(data[owner][0], data[intruder][0], share, rng)
            e, _ = spk.bootstrap(calls, vectors)
            if e is None:
                continue
            promoted += 1
            v = e.embedding.astype(np.float64)
            far_i.append(np.mean(data[intruder][1] @ v >= accept3))
            others = np.concatenate([data[o][1] for o in names if o not in (owner, intruder)])
            far_o.append(np.mean(others @ v >= accept3))
            frr.append(np.mean(data[owner][1] @ v < accept3))
            keep = spk.cluster(vectors)     # settled: bootstrap promoted it
            inside.append(float(np.mean(is_intruder[keep])) if keep.any() else 0.0)
            flipped += int(np.mean(data[intruder][1] @ v) > np.mean(data[owner][1] @ v))
        if promoted:
            print(f"{share:4.0%} | {promoted:2d}/{len(names)}   | {np.mean(far_i):11.1%} | {np.mean(far_o):9.2%} | "
                  f"{np.mean(frr):8.1%} | {np.mean(inside):6.1%} (max {np.max(inside):.0%}) | {flipped}", flush=True)
        else:
            print(f"{share:4.0%} |  0/{len(names)}   | -", flush=True)
    # A whole call of the intruder's: call0 the owner's, call1 the intruder's.
    blocked = 0
    for owner in names:
        intruder = names[(names.index(owner) + 1) % len(names)]
        vectors = np.concatenate([data[owner][0][:CALL_WINDOWS], data[intruder][0][:CALL_WINDOWS]])
        e, _ = spk.bootstrap(["call0"] * CALL_WINDOWS + ["call1"] * CALL_WINDOWS, vectors)
        blocked += e is None
    print(f"\na whole call of another voice: promotion blocked for {blocked}/{len(names)}")
    # Refinement gate: each speaker's clean print as the anchor; every other speaker's test windows.
    anchors = {}
    for s in names:
        e, _ = spk.bootstrap(["call0"] * CALL_WINDOWS + ["call1"] * CALL_WINDOWS, data[s][0])
        if e is not None:
            anchors[s] = e.embedding.astype(np.float64)
    imp, tgt = [], []
    for s, a in anchors.items():
        tgt.append(np.mean(data[s][1] @ a >= accept3))
        imp.append(np.mean(np.concatenate([data[o][1] for o in names if o != s]) @ a >= accept3))
    print(f"clean pools promoted: {len(anchors)}/{len(names)}; refinement gate at {accept3:.3f}: owner windows pass "
          f"{np.mean(tgt):.1%}, other speakers' windows pass {np.mean(imp):.2%}")


if __name__ == "__main__":
    main()
