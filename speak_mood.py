"""The input mood tag (DECISION (Frank, 2026-12-02), docs/DESIGN_REMOTE_DAEMON.md 13.3, release 1):
how the owner sounds on a reply, read from the audio and not the words.

A dimensional speech-emotion model (MOOD_MODEL at MOOD_REVISION) gives arousal, dominance and
valence for the reply's speech. Each is turned into a z-score against Frank's own baseline, and
label_of() names the mood from the arousal and valence z-scores and the baseline's thresholds.
The baseline (SPEAK_MOOD_BASELINE_FILE) is learnt from his real replies, never an acted session
(DECISION (Frank, 2026-12-02)): the daemon appends every scored reply's raw scores to the turn log
(TurnLog, SPEAK_MOOD_TURNS_FILE), and scripts/calibrate_mood.py re-derives the median, spread and
thresholds from his logged turns and his corrections (recalibrate(), design 13.6). The transcript
gets one line right after the speaker line:

  [speaker: Frank]
  [mood: calm (arousal -1.9, valence -0.4)]
  <words>

Display only: the mood never gates an instruction, a persona change or a call action. A missing
or invalid baseline fails the daemon's start; a failure on one reply drops the line (the daemon
logs a warning and records MOOD_FAILED_EVENT); a failed turn-log write keeps the line (the daemon
logs it and records MOOD_TURN_FAILED_EVENT).

Stdlib and numpy only at import; MoodModel imports torch and transformers when built, so the
rules, the baseline and the span are tested without a model.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import math
import os
import threading
from collections.abc import Sequence

import numpy as np

RATE = 16_000                      # the capture's rate (speak_engines.STT_RATE); the model's input rate
# audeering's dimensional model, pruned to 12 layers and fine-tuned on MSP-Podcast. Licence
# CC-BY-NC-SA-4.0, accepted for this personal, non-commercial use (DECISION (Frank, 2026-12-02)).
# Pinned: the baseline is tied to this revision. A copy is in the NAS archive
# (comfyui-archive/audio_ser/wav2vec2-large-robust-12-ft-emotion-msp-dim).
MOOD_MODEL = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
MOOD_REVISION = "6eba34a2485ea31cb03600241787c3a5edab8626"
MODEL_OUTPUTS = ("arousal", "dominance", "valence")   # the model's output order (its config.json id2label)
DIMENSIONS = ("arousal", "valence", "dominance")      # the order shown and stored here
MIN_SPEECH_SECONDS = 1.0           # less speech than this: [mood: too short]
WINDOW_SECONDS = 10.0              # longer speech is scored as equal windows of at most this, averaged
# Windows per forward pass (DECISION (Frank, 2026-12-05), docs/gpu-memory-diagnosis-20261205.md):
# a reply is scored in blocks of at most 30 s of audio, one block after another, so the GPU
# memory of the pass is bounded by one block and not by the reply's length. 30 s because the
# daemon's startup timing (speak_engines.MOOD_TIMING_SECONDS, up to 30 s) already reserves that.
BLOCK_SECONDS = 30.0
BLOCK_WINDOWS = int(BLOCK_SECONDS // WINDOW_SECONDS)
TOO_SHORT = "too short"
MOOD_FAILED_EVENT = "mood_failed"  # call_debug: scoring one reply's mood failed; the line was dropped
MOOD_TURN_FAILED_EVENT = "mood_turn_failed"  # call_debug: logging one scored reply to the turn log failed
NEUTRAL = "neutral"

# The labels, first match wins (design 13.3). a and v are the arousal and valence z-scores against
# Frank's baseline; the thresholds are the baseline file's, re-derived from his real turns by
# recalibrate() (DECISION (Frank, 2026-12-02): no acted calibration, mood is learnt from his real
# replies). Dominance is scored and logged but in no rule: on his real turns it tracks arousal
# (correlation 0.95, 75 turns, 2026-12-02), so it adds nothing a rule could use.
# High arousal is never neutral: at or above a_hi a reply is excited, angry or frustrated by its valence.
LABELS = ("excited", "angry", "frustrated", "amused", "tired", "calm", "sad", NEUTRAL)
THRESHOLDS = ("a_hi", "a_lo", "a_tired", "v_hi", "v_lo")
# recalibrate(): the thresholds start at these quantiles of Frank's z-scores (a_hi and v_hi at
# 1 - TAIL, a_lo and v_lo at TAIL, a_tired at TIRED_TAIL), then a Frank correction that reads as a
# label he ruled out moves that label's edge (EDGES) just past it, by CORRECTION_MARGIN.
TAIL = 0.15
TIRED_TAIL = 0.075
CORRECTION_MARGIN = 0.05
# The threshold that bounds each label, and the way it moves to shrink the label (+1 up, -1 down).
EDGES = {"excited": ("a_hi", 1), "angry": ("a_hi", 1), "frustrated": ("a_hi", 1), "amused": ("v_hi", 1),
         "tired": ("a_tired", -1), "calm": ("a_lo", -1), "sad": ("v_lo", -1)}
# The high-arousal labels. Angry and excited border frustrated on valence: a correction that rules
# one out but allows frustrated moves that valence edge (VALENCE_EDGES), not a_hi, so the turn
# stays high-arousal and no other turn leaves the high-arousal labels.
AROUSED = ("excited", "angry", "frustrated")
VALENCE_EDGES = {"excited": ("v_hi", 1), "angry": ("v_lo", -1)}

BASELINE_VERSION = 2
BASELINE_MIN_TURNS = 20            # fewer of his turns than this: no baseline is written
# A spread is the median absolute deviation scaled by 1.4826 (the standard deviation for normal
# data, robust to a few odd turns). One under this is refused: a z-score against it would be noise.
MIN_SPREAD = 1e-3
MAD_SCALE = 1.4826


def label_of(a: float, v: float, t: dict[str, float]) -> str:
    """The label for arousal z `a` and valence z `v` under thresholds `t` (THRESHOLDS)."""
    if a >= t["a_hi"]:
        return "excited" if v >= t["v_hi"] else "angry" if v <= t["v_lo"] else "frustrated"
    if v >= t["v_hi"]:
        return "amused"
    if a <= t["a_tired"] and v <= t["v_lo"]:
        return "tired"
    if a <= t["a_lo"]:
        return "calm"
    if v <= t["v_lo"]:
        return "sad"
    return NEUTRAL


def check_thresholds(t: dict, where: str) -> dict[str, float]:
    """`t` as floats; raises unless it holds exactly THRESHOLDS, finite, with
    a_tired <= a_lo < 0 < a_hi and v_lo < 0 < v_hi."""
    if not isinstance(t, dict) or set(t) != set(THRESHOLDS):
        raise ValueError(f"{where}: thresholds must be exactly {THRESHOLDS}, got {t!r}")
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in t.values()):
        raise ValueError(f"{where}: a threshold is not a finite number: {t!r}")
    if not (t["a_tired"] <= t["a_lo"] < 0 < t["a_hi"] and t["v_lo"] < 0 < t["v_hi"]):
        raise ValueError(f"{where}: thresholds out of order (need a_tired <= a_lo < 0 < a_hi, v_lo < 0 < v_hi): {t!r}")
    return {k: float(t[k]) for k in THRESHOLDS}


@dataclasses.dataclass(frozen=True)
class Mood:
    """One reply's mood: the label and, when scored, the z-scores and the raw model outputs."""

    label: str
    z: dict[str, float] | None = None       # arousal, valence, dominance against the baseline
    raw: dict[str, float] | None = None     # the model's outputs

    def line(self) -> str:
        if self.z is None:
            return f"[mood: {self.label}]"
        return f"[mood: {self.label} (arousal {self.z['arousal']:+.1f}, valence {self.z['valence']:+.1f})]"

    def fields(self) -> dict:
        """For the LABEL_EVENT record and the clip sidecar: mood, arousal, valence, dominance (z-scores, or None)."""
        z = self.z or {}
        return {"mood": self.label, **{k: (round(z[k], 3) if k in z else None) for k in DIMENSIONS}}


def with_mood(text: str, mood: Mood) -> str:
    """The labelled transcript with the mood line right after its first line (the speaker line)."""
    head, sep, rest = text.partition("\n")
    if not head.startswith("[speaker: "):
        raise ValueError(f"the transcript does not start with a speaker line: {text[:80]!r}")
    return f"{head}\n{mood.line()}{sep}{rest}" if sep else f"{head}\n{mood.line()}"


def speech_span(audio: np.ndarray, segments: Sequence, skip_seconds: float) -> tuple[np.ndarray, float]:
    """The audio scored for mood and how many seconds of speech it holds. The span is the one a
    reply clip keeps (speak_speakers.ReplyClips.save): from the later of `skip_seconds` and the
    start of Whisper's first segment with words, to the end of its last. Speech is the sum of
    those segments, clipped."""
    seconds = len(audio) / RATE
    spans = [(max(skip_seconds, s.start), min(seconds, s.end)) for s in segments if s.text.strip()]
    spans = [(a, b) for a, b in spans if b > a]
    if not spans:
        return audio[:0], 0.0
    start, end = min(a for a, _b in spans), max(b for _a, b in spans)
    return audio[int(start * RATE):int(end * RATE)], sum(b - a for a, b in spans)


def windows(audio: np.ndarray) -> np.ndarray:
    """`audio` as a (k, n) batch of k equal windows of at most WINDOW_SECONDS (the few samples
    left over by the split are dropped), so attention is bounded by one window. MoodModel.score runs
    them BLOCK_WINDOWS at a time, so GPU memory is bounded by one block."""
    k = max(1, math.ceil(len(audio) / (WINDOW_SECONDS * RATE)))
    n = len(audio) // k
    return audio[:k * n].reshape(k, n)


def _raw(entry: dict, where: str) -> dict[str, float]:
    raw = {k: entry.get(k) for k in DIMENSIONS}
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in raw.values()):
        raise ValueError(f"{where}: arousal, valence and dominance must be finite numbers: {entry!r}")
    return {k: float(x) for k, x in raw.items()}


@dataclasses.dataclass(frozen=True)
class Baseline:
    """Frank's median and spread per dimension and the label thresholds, from his real turns
    (recalibrate())."""

    median: dict[str, float]
    spread: dict[str, float]
    thresholds: dict[str, float]
    turns: int                 # his turns it was derived from
    corrections: int           # of them, turns he corrected (ground truth)
    made_at: str

    def z(self, raw: dict[str, float]) -> dict[str, float]:
        return {k: (raw[k] - self.median[k]) / self.spread[k] for k in DIMENSIONS}

    def mood(self, raw: dict[str, float]) -> Mood:
        z = self.z(raw)
        return Mood(label_of(z["arousal"], z["valence"], self.thresholds), z, dict(raw))

    def to_json(self) -> dict:
        return {"version": BASELINE_VERSION, "model": MOOD_MODEL, "revision": MOOD_REVISION, "made_at": self.made_at,
                "turns": self.turns, "corrections": self.corrections,
                **{k: {"median": self.median[k], "spread": self.spread[k]} for k in DIMENSIONS},
                "thresholds": dict(self.thresholds)}

    @classmethod
    def load(cls, path: str) -> "Baseline":
        """The baseline file. Raises when it is missing, unreadable, of another version, made with
        another model or revision, or holds a non-finite value, a spread under MIN_SPREAD or
        thresholds out of order: there is no default baseline."""
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or data.get("version") != BASELINE_VERSION:
            raise ValueError(f"{path}: not a mood baseline of version {BASELINE_VERSION}")
        if (data.get("model"), data.get("revision")) != (MOOD_MODEL, MOOD_REVISION):
            raise ValueError(f"{path}: made with {data.get('model')}@{data.get('revision')}, "
                             f"not {MOOD_MODEL}@{MOOD_REVISION}; run scripts/calibrate_mood.py again")
        median, spread = {}, {}
        for k in DIMENSIONS:
            entry = data.get(k)
            if not isinstance(entry, dict):
                raise ValueError(f"{path}: no {k} entry")
            m, s = entry.get("median"), entry.get("spread")
            if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in (m, s)):
                raise ValueError(f"{path}: the {k} median or spread is not a finite number")
            if s < MIN_SPREAD:
                raise ValueError(f"{path}: the {k} spread {s} is under {MIN_SPREAD}")
            median[k], spread[k] = float(m), float(s)
        thresholds = check_thresholds(data.get("thresholds"), path)
        turns, corrections = data.get("turns"), data.get("corrections")
        if not isinstance(turns, int) or isinstance(turns, bool) or turns < BASELINE_MIN_TURNS:
            raise ValueError(f"{path}: turns is {turns!r}; at least {BASELINE_MIN_TURNS} are needed")
        if not isinstance(corrections, int) or isinstance(corrections, bool) or not 0 <= corrections <= turns:
            raise ValueError(f"{path}: corrections is {corrections!r}; a count from 0 to turns")
        if not isinstance(data.get("made_at"), str) or not data["made_at"]:
            raise ValueError(f"{path}: no made_at")
        return cls(median, spread, thresholds, turns, corrections, data["made_at"])

    def save(self, path: str) -> None:
        """Writes the file; refuses one that exists (nothing is overwritten)."""
        with open(path, "x", encoding="utf-8") as f:
            json.dump(self.to_json(), f, indent=1, allow_nan=False)
            f.write("\n")


@dataclasses.dataclass(frozen=True)
class Correction:
    """Frank's correction of one turn's mood (ground truth): the turn's `at`, the labels he allows
    for it, and what he said."""

    at: str
    allowed: frozenset[str]
    said: str


def read_corrections(path: str) -> list[Correction]:
    """The corrections file: a JSON list of {at, allowed, said}. Each `allowed` is a list of LABELS
    that holds neutral (recalibrate() can only shrink labels, so it can move a turn into neutral but
    never out of it); an `at` appears once."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path}: not a list of corrections")
    out, seen = [], set()
    for i, entry in enumerate(data):
        where = f"{path} entry {i}"
        if not isinstance(entry, dict) or set(entry) != {"at", "allowed", "said"}:
            raise ValueError(f"{where}: needs exactly at, allowed and said: {entry!r}")
        at, allowed, said = entry["at"], entry["allowed"], entry["said"]
        if not isinstance(at, str) or not at or at in seen:
            raise ValueError(f"{where}: at {at!r} is empty, not a string or repeated")
        if not isinstance(said, str) or not said:
            raise ValueError(f"{where}: no said")
        if not isinstance(allowed, list) or not set(allowed) <= set(LABELS) or NEUTRAL not in allowed:
            raise ValueError(f"{where}: allowed {allowed!r} must be labels of {LABELS} and hold {NEUTRAL!r}")
        seen.add(at)
        out.append(Correction(at, frozenset(allowed), said))
    return out


def recalibrate(turns: Sequence[dict[str, float]], corrected: Sequence[tuple[dict[str, float], Correction]],
                made_at: str) -> tuple[Baseline, list[dict]]:
    """Frank's baseline from his real turns (raw scores; `corrected` are some of them with his
    correction), and the threshold moves the corrections forced. The median and spread are each
    dimension's over `turns`; the thresholds start at the TAIL / TIRED_TAIL quantiles of the
    z-scores. Then, while a corrected turn reads as a label he did not allow, that label's EDGES
    threshold moves CORRECTION_MARGIN past the turn's z (VALENCE_EDGES for angry or excited when he
    allows frustrated). Each threshold moves one way only, to one of finitely many values, so this ends."""
    if len(turns) < BASELINE_MIN_TURNS:
        raise ValueError(f"{len(turns)} turns; a baseline needs at least {BASELINE_MIN_TURNS}")
    median, spread = {}, {}
    for k in DIMENSIONS:
        values = np.array([s[k] for s in turns], dtype=np.float64)
        median[k] = float(np.median(values))
        spread[k] = float(MAD_SCALE * np.median(np.abs(values - median[k])))
        if not spread[k] >= MIN_SPREAD:
            raise ValueError(f"the {k} spread of {len(turns)} turns is {spread[k]}; under {MIN_SPREAD}")
    za = np.array([(s["arousal"] - median["arousal"]) / spread["arousal"] for s in turns])
    zv = np.array([(s["valence"] - median["valence"]) / spread["valence"] for s in turns])
    t = {"a_hi": float(np.quantile(za, 1 - TAIL)), "a_lo": float(np.quantile(za, TAIL)),
         "a_tired": float(np.quantile(za, TIRED_TAIL)), "v_hi": float(np.quantile(zv, 1 - TAIL)),
         "v_lo": float(np.quantile(zv, TAIL))}
    t["a_tired"] = min(t["a_tired"], t["a_lo"])
    try:
        check_thresholds(t, "starting quantiles")
    except ValueError as e:
        raise ValueError(f"{len(turns)} turns give starting quantiles out of order (too many tied "
                         f"scores?): {e}") from None
    for _raw_c, c in corrected:
        if NEUTRAL not in c.allowed or not c.allowed <= set(LABELS):
            raise ValueError(f"correction {c.at}: allowed {sorted(c.allowed)} must be labels of {LABELS} "
                             f"and hold {NEUTRAL!r}")
    moves = []
    while True:
        wrong = None
        for raw, c in corrected:
            za_c = (raw["arousal"] - median["arousal"]) / spread["arousal"]
            zv_c = (raw["valence"] - median["valence"]) / spread["valence"]
            label = label_of(za_c, zv_c, t)
            if label not in c.allowed:
                wrong = (c, label, za_c, zv_c)
                break
        if wrong is None:
            break
        c, label, za_c, zv_c = wrong
        if label in VALENCE_EDGES and "frustrated" in c.allowed:
            edge, sign = VALENCE_EDGES[label]
        else:
            edge, sign = EDGES[label]
        z = za_c if edge.startswith("a") else zv_c
        t[edge] = z + sign * CORRECTION_MARGIN
        if edge == "a_lo":
            t["a_tired"] = min(t["a_tired"], t["a_lo"])
        moves.append({"at": c.at, "read": label, "moved": edge, "to": round(t[edge], 3)})
    t = check_thresholds(t, "recalibrated")
    return Baseline(median, spread, t, len(turns), len(corrected), made_at), moves


class TurnLog:
    """Every scored reply's raw mood scores, one JSON line each, appended to
    SPEAK_MOOD_TURNS_FILE (DECISION (Frank, 2026-12-02): mood is learnt from his real replies).
    The log is the input to recalibrate(): raw scores, so it outlives every baseline, and it is
    never pruned (unlike the reply clips). A line: at, call, speaker, arousal, valence, dominance
    (raw), mood (the label shown) and baseline (the made_at of the baseline it was read against)."""

    def __init__(self, path: str, tz: datetime.tzinfo) -> None:
        self.path = path
        self.tz = tz
        self._lock = threading.Lock()

    @classmethod
    def open(cls, path: str, tz: datetime.tzinfo) -> "TurnLog":
        """Checks the file can be appended to (creating it if missing); raises if not."""
        with open(path, "a", encoding="utf-8"):
            pass
        return cls(path, tz)

    def record(self, call: str, speaker: str, mood: Mood, baseline: Baseline) -> dict:
        if mood.raw is None:
            raise ValueError(f"mood {mood.label!r} has no scores to log")
        line = {"at": datetime.datetime.now(self.tz).isoformat(timespec="milliseconds"), "call": call,
                "speaker": speaker, **{k: mood.raw[k] for k in DIMENSIONS}, "mood": mood.label,
                "baseline": baseline.made_at}
        text = json.dumps(line, allow_nan=False) + "\n"
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        return line


def read_turns(path: str) -> list[dict]:
    """A turn log (TurnLog's lines). Raises on a line that is not a turn: no line is skipped."""
    out = []
    with open(path, encoding="utf-8") as f:
        for n, text in enumerate(f, 1):
            if not text.strip():
                continue
            where = f"{path}:{n}"
            if not text.endswith("\n"):
                raise ValueError(f"{where}: the last line has no newline, a write torn by a stop "
                                 f"mid-append; trim it from the file by hand: {text[:120]!r}")
            entry = json.loads(text)
            if not isinstance(entry, dict) or not isinstance(entry.get("at"), str) or not isinstance(entry.get("speaker"), str):
                raise ValueError(f"{where}: a turn needs at and speaker: {text[:120]!r}")
            out.append({**entry, **_raw(entry, where)})
    return out


@dataclasses.dataclass(frozen=True)
class Tagger:
    """What the daemon reads a reply's mood with: Frank's baseline and the turn log."""

    baseline: Baseline
    turns: TurnLog


def now_iso(tz: datetime.tzinfo) -> str:
    return datetime.datetime.now(tz).isoformat(timespec="seconds")


class MoodModel:
    """MOOD_MODEL at MOOD_REVISION, fp32 on `device` ("cuda" in the daemon, "cpu" in the
    calibration script; no fallback device). 16 kHz mono float32 -> {arousal, dominance,
    valence}, the raw outputs (about 0 to 1). The model card's EmotionModel: wav2vec2, the
    hidden states mean-pooled over time, then a tanh regression head."""

    def __init__(self, device: str) -> None:
        import torch
        from torch import nn
        from transformers import Wav2Vec2FeatureExtractor
        from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model, Wav2Vec2PreTrainedModel

        class RegressionHead(nn.Module):
            def __init__(self, config):
                super().__init__()
                self.dense = nn.Linear(config.hidden_size, config.hidden_size)
                self.dropout = nn.Dropout(config.final_dropout)
                self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

            def forward(self, x):
                return self.out_proj(self.dropout(torch.tanh(self.dense(self.dropout(x)))))

        class EmotionModel(Wav2Vec2PreTrainedModel):
            def __init__(self, config):
                super().__init__(config)
                self.wav2vec2 = Wav2Vec2Model(config)
                self.classifier = RegressionHead(config)
                self.post_init()

            def forward(self, input_values):
                return self.classifier(self.wav2vec2(input_values)[0].mean(dim=1))

        self.device = device
        self._torch = torch
        self._extractor = Wav2Vec2FeatureExtractor.from_pretrained(MOOD_MODEL, revision=MOOD_REVISION)
        if self._extractor.sampling_rate != RATE or not self._extractor.do_normalize:
            raise RuntimeError(f"{MOOD_MODEL} expects {self._extractor.sampling_rate} Hz (normalize "
                               f"{self._extractor.do_normalize}); the capture is {RATE} Hz and the model normalizes")
        model, info = EmotionModel.from_pretrained(MOOD_MODEL, revision=MOOD_REVISION, torch_dtype=torch.float32,
                                                   output_loading_info=True)
        missing = [k for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs") if info.get(k)]
        if missing:
            raise RuntimeError(f"{MOOD_MODEL} did not load cleanly: {({k: info[k] for k in missing})}")
        order = tuple(model.config.id2label[i] for i in range(model.config.num_labels))
        if order != MODEL_OUTPUTS:
            raise RuntimeError(f"{MOOD_MODEL} outputs {order}, not {MODEL_OUTPUTS}")
        self._model = model.to(device).eval()
        dtypes = {p.dtype for p in self._model.parameters()}
        if dtypes != {torch.float32}:
            raise RuntimeError(f"{MOOD_MODEL} loaded with parameter dtypes {dtypes}; fp32 is required")
        self._lock = threading.Lock()

    def score(self, audio: np.ndarray) -> dict[str, float]:
        """The raw outputs for `audio` (speech of at least MIN_SPEECH_SECONDS): longer audio is
        split by windows(), scored BLOCK_WINDOWS windows per pass, and the window outputs averaged."""
        if audio.ndim != 1 or len(audio) < int(MIN_SPEECH_SECONDS * RATE):
            raise ValueError(f"mood needs mono audio of at least {MIN_SPEECH_SECONDS}s, got shape {audio.shape}")
        batch = windows(audio.astype(np.float32))
        # cuDNN TF32 off for this forward pass only: the GPU then computes in true fp32, as the
        # CPU calibration did (the baseline spreads are ~0.05, so a TF32 offset would shift z).
        # cudnn.flags() resets every flag it is not given, so the others are passed as they stand.
        cudnn = self._torch.backends.cudnn
        with self._lock, self._torch.inference_mode(), cudnn.flags(
                enabled=cudnn.enabled, benchmark=cudnn.benchmark, benchmark_limit=cudnn.benchmark_limit,
                deterministic=cudnn.deterministic, allow_tf32=False):
            # One block of at most BLOCK_WINDOWS windows per pass, the blocks in turn (not one
            # batch of every window: that pass grew with the reply and OOMed Whisper, 2026-12-05).
            # The extractor normalizes each window on its own and the windows are equal, so the
            # per-window outputs are the batched pass's, and their mean is the same mean.
            per_window = []
            for i in range(0, len(batch), BLOCK_WINDOWS):
                inputs = self._extractor(list(batch[i:i + BLOCK_WINDOWS]), sampling_rate=RATE, return_tensors="pt")
                per_window.append(self._model(inputs["input_values"].to(self.device)))
            out = self._torch.cat(per_window).mean(dim=0)
        values = out.detach().cpu().numpy().astype(np.float64)
        if values.shape != (len(MODEL_OUTPUTS),) or not np.all(np.isfinite(values)):
            raise RuntimeError(f"{MOOD_MODEL} returned {values!r}")
        return dict(zip(MODEL_OUTPUTS, (float(x) for x in values)))


def read_mood(audio: np.ndarray, segments: Sequence, skip_seconds: float, score, baseline: Baseline) -> Mood:
    """One reply's mood: too short under MIN_SPEECH_SECONDS of speech, else `score` (MoodModel.score)
    on speech_span against `baseline`. Raises what `score` raises."""
    span, speech = speech_span(audio, segments, skip_seconds)
    if speech < MIN_SPEECH_SECONDS or len(span) < int(MIN_SPEECH_SECONDS * RATE):
        return Mood(TOO_SHORT)
    return baseline.mood(score(span))

