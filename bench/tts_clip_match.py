"""Give a TTS clip the long-term spectrum of a reference clip, and a set loudness (bench only).

The Qwen3-TTS preset voices put about 8 dB more energy below 1 kHz than the Kokoro voice
on calls and the same energy above 3 kHz, so they sound dull beside it. This applies one
fixed linear-phase filter (the difference between the two long-term average spectra,
smoothed over a third of an octave, limited to +-MAX_EQ_DB) and then one gain to reach
--lufs. It is the same filter for every sentence of a voice, so a daemon could apply it
to a stream; nothing here is wired into the daemon.

    .venv/bin/python bench/tts_clip_match.py --ref kokoro.wav --lufs -20 --out out.wav in.wav
    .venv/bin/python bench/tts_clip_match.py --lufs -20 --out out.wav in.wav        # gain only

Writes 16-bit mono at the input's rate. A result that would peak above -1 dBFS raises.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile

import numpy as np
from scipy.io import wavfile
from scipy.signal import fftconvolve, firwin2, welch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tts_clip_measure import lufs, read  # noqa: E402

MAX_EQ_DB = 12.0
TAPS = 1025
EQ_FROM_HZ, EQ_TO_HZ = 80.0, 10000.0   # outside this the filter holds its edge value


def smoothed_db(x: np.ndarray, rate: int) -> tuple[np.ndarray, np.ndarray]:
    f, p = welch(x, fs=rate, nperseg=4096, window="hann")
    out = np.empty_like(p)
    for i, fc in enumerate(f):
        lo, hi = fc / 2 ** (1 / 6), fc * 2 ** (1 / 6)
        sel = (f >= lo) & (f <= hi)
        out[i] = p[sel].mean() if sel.any() else p[i]
    return f, 10 * np.log10(out)


def eq_filter(src: np.ndarray, ref: np.ndarray, rate: int) -> tuple[np.ndarray, dict]:
    f, s_db = smoothed_db(src, rate)
    _, r_db = smoothed_db(ref, rate)
    band = (f >= EQ_FROM_HZ) & (f <= EQ_TO_HZ)
    gain = r_db - s_db
    gain -= gain[band].max()            # cut only: the filter never raises a band, the gain after it sets the level
    gain = np.clip(gain, -MAX_EQ_DB, 0.0)
    gain[f < EQ_FROM_HZ] = gain[band][0]
    gain[f > EQ_TO_HZ] = gain[band][-1]
    taps = firwin2(TAPS, f / (rate / 2), 10 ** (gain / 20))
    points = {hz: round(float(np.interp(hz, f, gain)), 1) for hz in (100, 200, 400, 800, 1500, 3000, 5000, 8000)}
    return taps, points


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--ref", help="match this clip's long-term spectrum; without it, gain only")
    ap.add_argument("--lufs", type=float, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    x, rate = read(args.wav)
    if args.ref:
        ref, ref_rate = read(args.ref)
        if ref_rate != rate:
            raise ValueError(f"{args.ref} is {ref_rate} Hz, {args.wav} is {rate} Hz")
        taps, points = eq_filter(x, ref, rate)
        x = fftconvolve(x, taps, mode="same")
        print(f"filter gain (dB) at Hz: {points}")
    with tempfile.TemporaryDirectory() as tmp:
        probe = os.path.join(tmp, "probe.wav")
        scale = 0.5 / float(np.abs(x).max())
        wavfile.write(probe, rate, np.round(x * scale * 32767).astype(np.int16))
        gain_db = args.lufs - lufs(probe) + 20 * np.log10(scale)
    y = x * 10 ** (gain_db / 20)
    peak_db = 20 * np.log10(float(np.abs(y).max()))
    if peak_db > -1.0:
        raise ValueError(f"{args.wav}: {args.lufs} LUFS needs {gain_db:+.1f} dB and peaks at {peak_db:.1f} dBFS")
    wavfile.write(args.out, rate, np.round(y * 32767).astype(np.int16))
    print(f"{args.out}: gain {gain_db:+.1f} dB after the filter, peak {peak_db:.1f} dBFS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
