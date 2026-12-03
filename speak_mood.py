"""The input mood tag (DECISION (Frank, 2026-12-02), docs/DESIGN_REMOTE_DAEMON.md 13.3, release 1):
how the owner sounds on a reply, read from the audio and not the words.

A dimensional speech-emotion model (MOOD_MODEL at MOOD_REVISION) gives arousal, dominance and
valence for the reply's speech. Each is turned into a z-score against Frank's own baseline (the
median and spread of his kept reply clips, written once by scripts/calibrate_mood.py into
SPEAK_MOOD_BASELINE_FILE), and the first matching rule of RULES names the mood. The transcript
gets one line right after the speaker line:

  [speaker: Frank]
  [mood: tired (arousal -1.3, valence -0.4)]
  <words>

Display only: the mood never gates an instruction, a persona change or a call action. A missing
or invalid baseline fails the daemon's start; a failure on one reply drops the line (the daemon
logs a warning and records MOOD_FAILED_EVENT).

Stdlib and numpy only at import; MoodModel imports torch and transformers when built, so the
rules, the baseline and the span are tested without a model.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import math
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
TOO_SHORT = "too short"
MOOD_FAILED_EVENT = "mood_failed"  # call_debug: scoring one reply's mood failed; the line was dropped
NEUTRAL = "neutral"

# The label rules, first match wins (design 13.3). a, v, d are the arousal, valence and dominance
# z-scores against the baseline. Starting values; scripts/calibrate_mood.py prints the share of
# the baseline clips in each label, and a label other than neutral or calm above
# MAX_LABEL_SHARE of them means the thresholds are retuned and the change recorded in 13.3.
RULES = (
    ("frustrated", lambda a, v, d: a >= 1.0 and v <= -0.5),
    ("excited", lambda a, v, d: a >= 1.0 and v >= 1.0),
    ("amused", lambda a, v, d: v >= 1.0),
    ("tired", lambda a, v, d: a <= -1.0 and d <= -0.5),
    ("sad", lambda a, v, d: v <= -1.0 and a < 0.0),
    ("calm", lambda a, v, d: a <= -0.5),
)
LABELS = tuple(name for name, _rule in RULES) + (NEUTRAL,)
MAX_LABEL_SHARE = 0.25

BASELINE_VERSION = 1
BASELINE_MIN_CLIPS = 20            # fewer of his clips than this: no baseline is written
# A spread is the median absolute deviation scaled by 1.4826 (the standard deviation for normal
# data, robust to a few odd clips). One under this is refused: a z-score against it would be noise.
MIN_SPREAD = 1e-3
MAD_SCALE = 1.4826


def label_of(a: float, v: float, d: float) -> str:
    for name, rule in RULES:
        if rule(a, v, d):
            return name
    return NEUTRAL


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
    start of Whisper's first segment with words, to the end of its last; so a reply is scored on
    the same audio the baseline clips hold. Speech is the sum of those segments, clipped."""
    seconds = len(audio) / RATE
    spans = [(max(skip_seconds, s.start), min(seconds, s.end)) for s in segments if s.text.strip()]
    spans = [(a, b) for a, b in spans if b > a]
    if not spans:
        return audio[:0], 0.0
    start, end = min(a for a, _b in spans), max(b for _a, b in spans)
    return audio[int(start * RATE):int(end * RATE)], sum(b - a for a, b in spans)


def windows(audio: np.ndarray) -> np.ndarray:
    """`audio` as a (k, n) batch of k equal windows of at most WINDOW_SECONDS (the few samples
    left over by the split are dropped), so a long reply is one batched pass with bounded attention."""
    k = max(1, math.ceil(len(audio) / (WINDOW_SECONDS * RATE)))
    n = len(audio) // k
    return audio[:k * n].reshape(k, n)


@dataclasses.dataclass(frozen=True)
class Baseline:
    """Frank's median and spread per dimension, from his kept reply clips."""

    median: dict[str, float]
    spread: dict[str, float]
    clips: int
    made_at: str

    def z(self, raw: dict[str, float]) -> dict[str, float]:
        return {k: (raw[k] - self.median[k]) / self.spread[k] for k in DIMENSIONS}

    def mood(self, raw: dict[str, float]) -> Mood:
        z = self.z(raw)
        return Mood(label_of(z["arousal"], z["valence"], z["dominance"]), z, dict(raw))

    @classmethod
    def from_scores(cls, scores: Sequence[dict[str, float]], made_at: str) -> "Baseline":
        if len(scores) < BASELINE_MIN_CLIPS:
            raise ValueError(f"{len(scores)} clips scored; a baseline needs at least {BASELINE_MIN_CLIPS}")
        median, spread = {}, {}
        for k in DIMENSIONS:
            values = np.array([s[k] for s in scores], dtype=np.float64)
            median[k] = float(np.median(values))
            spread[k] = float(MAD_SCALE * np.median(np.abs(values - median[k])))
            if not spread[k] >= MIN_SPREAD:
                raise ValueError(f"the {k} spread of {len(scores)} clips is {spread[k]}; under {MIN_SPREAD}")
        return cls(median, spread, len(scores), made_at)

    def to_json(self) -> dict:
        return {"version": BASELINE_VERSION, "model": MOOD_MODEL, "revision": MOOD_REVISION, "made_at": self.made_at,
                "clips": self.clips, **{k: {"median": self.median[k], "spread": self.spread[k]} for k in DIMENSIONS}}

    @classmethod
    def load(cls, path: str) -> "Baseline":
        """The baseline file. Raises when it is missing, unreadable, of another version, made with
        another model or revision, or holds a non-finite value or a spread under MIN_SPREAD:
        there is no default baseline."""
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
        if not isinstance(data.get("clips"), int) or data["clips"] < BASELINE_MIN_CLIPS:
            raise ValueError(f"{path}: clips is {data.get('clips')!r}; at least {BASELINE_MIN_CLIPS} are needed")
        if not isinstance(data.get("made_at"), str) or not data["made_at"]:
            raise ValueError(f"{path}: no made_at")
        return cls(median, spread, data["clips"], data["made_at"])

    def save(self, path: str) -> None:
        """Writes the file; refuses one that exists (nothing is overwritten)."""
        with open(path, "x", encoding="utf-8") as f:
            json.dump(self.to_json(), f, indent=1, allow_nan=False)
            f.write("\n")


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
        split by windows() and the window outputs averaged."""
        if audio.ndim != 1 or len(audio) < int(MIN_SPEECH_SECONDS * RATE):
            raise ValueError(f"mood needs mono audio of at least {MIN_SPEECH_SECONDS}s, got shape {audio.shape}")
        batch = windows(audio.astype(np.float32))
        inputs = self._extractor(list(batch), sampling_rate=RATE, return_tensors="pt")
        # cuDNN TF32 off for this forward pass only: the GPU then computes in true fp32, as the
        # CPU calibration did (the baseline spreads are ~0.05, so a TF32 offset would shift z).
        # cudnn.flags() resets every flag it is not given, so the others are passed as they stand.
        cudnn = self._torch.backends.cudnn
        with self._lock, self._torch.inference_mode(), cudnn.flags(
                enabled=cudnn.enabled, benchmark=cudnn.benchmark, benchmark_limit=cudnn.benchmark_limit,
                deterministic=cudnn.deterministic, allow_tf32=False):
            out = self._model(inputs["input_values"].to(self.device)).mean(dim=0)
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

