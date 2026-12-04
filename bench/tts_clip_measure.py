"""Level and brightness of TTS clips, side by side (bench only; runs locally).

Per WAV (mono, any rate) it prints:
- integrated loudness (LUFS, ITU-R BS.1770 via ffmpeg's ebur128 filter), sample peak
  and RMS in dBFS, crest factor;
- the share of energy in five bands, the level above 4 kHz relative to the level
  below 1 kHz ("hf_lf_db": higher = brighter/crisper), the spectral centroid and the
  85 % roll-off, all from a long-term average spectrum (Welch, 2048-point Hann);
- the same hf_lf_db after a 300-3400 Hz band-pass ("tel_*": what a narrowband
  telephone path would leave; Telegram calls are wideband Opus, so this is a bound).

    .venv/bin/python bench/tts_clip_measure.py a.wav b.wav ... [--json out.json]

With --match-lufs TARGET --out-dir DIR it also writes each clip gained to TARGET LUFS
(peak checked: a clip that would pass -1 dBFS raises) as 16-bit WAV at its own rate.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt, welch

BANDS = [(0, 300), (300, 1000), (1000, 4000), (4000, 8000), (8000, 12000)]


def read(path: str) -> tuple[np.ndarray, int]:
    rate, x = wavfile.read(path)
    if x.ndim != 1:
        raise ValueError(f"{path} is not mono")
    if x.dtype == np.int16:
        x = x.astype(np.float64) / 32768.0
    elif x.dtype in (np.float32, np.float64):
        x = x.astype(np.float64)
    else:
        raise ValueError(f"{path}: sample type {x.dtype} not handled")
    return x, int(rate)


def lufs(path: str) -> float:
    out = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", path, "-af", "ebur128", "-f", "null", "-"],
                         capture_output=True, text=True, check=True).stderr
    m = re.findall(r"I:\s+(-?[\d.]+) LUFS", out)
    if not m:
        raise RuntimeError(f"ffmpeg ebur128 gave no integrated loudness for {path}")
    return float(m[-1])


def db(v: float) -> float:
    return 10 * np.log10(v)


def spectrum(x: np.ndarray, rate: int) -> dict:
    f, p = welch(x, fs=rate, nperseg=2048, window="hann")
    total = p.sum()

    def band(lo, hi):
        return p[(f >= lo) & (f < hi)].sum()

    cum = np.cumsum(p) / total
    out = {f"band_{lo}_{hi}_pct": round(100 * band(lo, hi) / total, 2) for lo, hi in BANDS if lo < rate / 2}
    out["hf_lf_db"] = round(db(band(4000, rate / 2) / band(0, 1000)), 1)
    out["presence_db"] = round(db(band(2000, 5000) / band(0, 1000)), 1)
    out["centroid_hz"] = round(float((f * p).sum() / total))
    out["rolloff85_hz"] = round(float(f[np.searchsorted(cum, 0.85)]))
    return out


def measure(path: str) -> dict:
    x, rate = read(path)
    rms = float(np.sqrt(np.mean(x ** 2)))
    peak = float(np.abs(x).max())
    row = {"file": os.path.basename(path), "rate": rate, "seconds": round(len(x) / rate, 2),
           "lufs": lufs(path), "peak_dbfs": round(20 * np.log10(peak), 1),
           "rms_dbfs": round(20 * np.log10(rms), 1), "crest_db": round(20 * np.log10(peak / rms), 1)}
    row.update(spectrum(x, rate))
    tel = sosfilt(butter(4, [300, 3400], btype="band", fs=rate, output="sos"), x)
    row["tel_loss_db"] = round(20 * np.log10(float(np.sqrt(np.mean(tel ** 2))) / rms), 1)
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("wavs", nargs="+")
    ap.add_argument("--json")
    ap.add_argument("--match-lufs", type=float)
    ap.add_argument("--out-dir")
    ap.add_argument("--suffix", default="-matched")
    args = ap.parse_args()
    if (args.match_lufs is None) != (args.out_dir is None):
        raise ValueError("--match-lufs and --out-dir go together")

    rows = [measure(p) for p in args.wavs]
    keys = [k for k in rows[0] if k != "file"]
    width = max(len(r["file"]) for r in rows)
    print(" " * width, *[f"{k:>18}" for k in keys])
    for r in rows:
        print(f"{r['file']:<{width}}", *[f"{r[k]:>18}" for k in keys])
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f, indent=1)

    if args.match_lufs is not None:
        os.makedirs(args.out_dir, exist_ok=True)
        for path, r in zip(args.wavs, rows):
            x, rate = read(path)
            gain_db = args.match_lufs - r["lufs"]
            y = x * 10 ** (gain_db / 20)
            peak_db = 20 * np.log10(float(np.abs(y).max()))
            if peak_db > -1.0:
                raise ValueError(f"{path}: {gain_db:+.1f} dB to reach {args.match_lufs} LUFS peaks at {peak_db:.1f} dBFS")
            out = os.path.join(args.out_dir, os.path.basename(path).replace(".wav", f"{args.suffix}.wav"))
            wavfile.write(out, rate, np.round(y * 32767).astype(np.int16))
            print(f"{out}: gain {gain_db:+.1f} dB, peak {peak_db:.1f} dBFS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
