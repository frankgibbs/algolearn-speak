"""Speaker labels: whether the words a listen captured are the owner's voice or someone else's
(owner decision 2026-12-02, docs/DESIGN_REMOTE_DAEMON.md section 12).

Not a security vault, a distinction: only the owner's voice gives instructions; other voices
are conversation. Nothing is dropped: every voice is transcribed and returned, and the
transcript of a listen, a converse and an answered call starts with one label line:

  [speaker: Frank]                      every segment scored as the owner
  [speaker: not Frank]                  no segment scored as the owner
  [speaker: mixed]                      more than one; each following line starts "Frank: ",
                                        "not Frank: " or "unverified: " (too short to check alone)
  [speaker: unverified (<why>)]         the check could not run (no voiceprint enrolled, too
                                        little speech, the model failed): never the owner by default

How: a voiceprint is the mean of the owner's speech windows that agree with each other,
learned passively from his replies on normal calls (learn, bootstrap: owner decision 2026-12-02,
section 12.6), from one enrol_voice capture of at least ENROL_MIN_SPEECH_SECONDS of his
speech, or from saved reply clips (scripts/enrol_from_clips.py). SPEAK_VOICEPRINT_FILE on the
speak_state volume keeps a set of them, the "prints" (DECISION (Frank, 2026-12-03), section 12.11:
his healthy voice and his voice with a cold). A reply is split into chunks along Whisper's
segments (segments join until a chunk holds MIN_CHUNK_SECONDS), each chunk is embedded
(Engines.embed, WavLM x-vector) and scored by cosine similarity against every print, keeping the
best: at or above accept_for(the chunk's length) is the owner, and each segment of a chunk that
passed is checked alone (see label_transcript).

Stdlib and numpy only; the embedding is passed in, so this module is tested without a model.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import logging
import math
import os
import threading
import wave
from collections.abc import Callable, Sequence

import numpy as np

log = logging.getLogger("speak.speakers")

RATE = 16_000                       # the capture's rate (speak_engines.STT_RATE)
OWNER = "Frank"
OTHER = "not Frank"
MIXED = "mixed"
UNSURE = "unverified"               # a line of a mixed reply whose speaker could not be checked
LABEL_EVENT = "speaker_label"       # call_debug: the label of one captured reply, with its scores
ENROL_EVENT = "voiceprint_enrolled"

# Calibrated 2026-12-02 on LibriSpeech dev-clean through an Opus round trip
# (scripts/calibrate_speaker.py; docs/DESIGN_REMOTE_DAEMON.md 12.4). Tied to SPEAKER_MODEL in
# speak_engines: a voiceprint made with another model is not used, and a new model needs a new
# calibration. ACCEPT is (seconds, cosine score), linear between the points, the first value
# below the first point and the last beyond the last.
#
# ACCEPT: the score a chunk needs to be the owner's. DECISION (Frank, 2026-12-03; 12.11): the
# thresholds are set so that no stranger recording of the test set clears ANY print of the set.
# Each point is the highest LibriSpeech stranger chunk of that length against any installed print
# (healthy, cold), plus GPU_MARGIN 0.005 (CUDA against CPU, 12.10), rounded up to the thousandth
# (scripts/calibrate_accept.py: 40 speakers, 240 s each through Opus, non-overlapping chunks;
# 0 of 12,720 stranger chunks pass). Tied to that set: a changed set needs a new calibration.
# Not monotonic: the measured maxima are not. (Earlier tables: 12.4, the impostor p99 per length;
# 12.9, (2, 0.955) to (15, 0.933) against the one B58 print.)
ACCEPT = ((2.0, 0.970), (3.0, 0.960), (4.0, 0.965), (5.0, 0.956), (6.0, 0.944), (8.0, 0.947), (10.0, 0.945),
          (15.0, 0.946))
# REJECT: under this a chunk or sentence is clearly another voice ("not Frank"); between REJECT
# and ACCEPT it is not shown to be his (UNSURE before the call is authenticated). Design 12.7:
# Frank's own replies on Telegram scored down to 0.860 (2 s, a cold, early morning) while the 3 s
# impostor median is 0.665; at 0.80 no LibriSpeech target window and 74% of impostor 3 s windows
# fall under it.
REJECT = 0.80
# Inside a chunk of several segments that passed, each segment of at least SEGMENT_MIN_SECONDS is
# checked alone, so that a sentence of a clearly different voice joined to the owner's never takes
# his label: under REJECT it is "not Frank"; otherwise it carries the chunk's label (a sentence
# alone is too short to hold to ACCEPT: 12.4, 2 s is 34% false "not Frank" at 0.934).
# 3.0, not 2.0 (design 16.2): scored alone, Frank's own 2 to 3 s sentences fell under REJECT
# (0.765 on the 2026-12-02 evening call) while every one of 3 s or more held 0.859 or more.
SEGMENT_MIN_SECONDS = 3.0
# Enrolment: a window whose leave-one-out score is under this (the 3 s equal-error point) is off
# the voice and left out of the voiceprint.
ENROL_WINDOW_MIN_SCORE = 0.91
MIN_CHUNK_SECONDS = 3.0             # Whisper segments are joined into chunks of at least this
MIN_VERIFY_SECONDS = 2.0            # less speech than this in the whole reply: unverified (too short)
EMBEDDING_DIM = 512                 # SPEAKER_MODEL's x-vector
ENROL_MIN_SPEECH_SECONDS = 20.0     # an enrolment needs this much speech
ENROL_WINDOW_SECONDS = 3.0          # the enrolment speech is embedded in windows this long
ENROL_MAX_DROPPED = 0.20            # more of the windows than this off the voice: refused (12.4)
ENROL_MIN_WINDOWS = 6               # fewer windows than this left: refused


@dataclasses.dataclass(frozen=True)
class Segment:
    """One Whisper segment: start and end in seconds from the start of the captured audio, from its
    first word's start to its last word's end (speak_engines.word_span; design 12.7, third amendment)."""

    start: float
    end: float
    text: str


@dataclasses.dataclass(frozen=True)
class Chunk:
    """Consecutive segments (clipped to the audio) scored together."""

    segments: tuple[Segment, ...]

    @property
    def spans(self) -> tuple[tuple[float, float], ...]:
        return tuple((s.start, s.end) for s in self.segments)

    @property
    def seconds(self) -> float:
        return sum(end - start for start, end in self.spans)


def _interpolate(points: tuple[tuple[float, float], ...], seconds: float) -> float:
    if seconds <= points[0][0]:
        return points[0][1]
    for (s0, t0), (s1, t1) in zip(points, points[1:]):
        if seconds <= s1:
            return t0 + (t1 - t0) * (seconds - s0) / (s1 - s0)
    return points[-1][1]


def accept_for(seconds: float) -> float:
    return _interpolate(ACCEPT, seconds)


def header(label: str) -> str:
    return f"[speaker: {label}]"


def unverified(reason: str) -> str:
    return f"unverified ({reason})"


def chunks_of(segments: Sequence[Segment], audio_seconds: float) -> list[Chunk]:
    """The segments clipped to the audio, those with no duration or no text dropped, grouped in
    order: a segment joins the previous chunk when either is shorter than MIN_CHUNK_SECONDS, so
    a short "yes" is scored with the words around it rather than on its own."""
    groups: list[list[Segment]] = []
    for seg in segments:
        start, end = max(0.0, seg.start), min(audio_seconds, seg.end)
        if end <= start or not seg.text.strip():
            continue
        seg = Segment(start, end, seg.text)
        if groups and (sum(s.end - s.start for s in groups[-1]) < MIN_CHUNK_SECONDS
                       or seg.end - seg.start < MIN_CHUNK_SECONDS):
            groups[-1].append(seg)
        else:
            groups.append([seg])
    return [Chunk(tuple(g)) for g in groups]


def chunk_audio(audio: np.ndarray, spans: Sequence[tuple[float, float]]) -> np.ndarray:
    return np.concatenate([audio[int(start * RATE):int(end * RATE)] for start, end in spans])


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


@dataclasses.dataclass(frozen=True)
class Labelled:
    """A labelled transcript: `text` is what the tool returns (the label line, then the words);
    `label` is the header's label; `checks` every score taken, each {"kind": "chunk" or
    "segment", "seconds", "score" (the best over the prints), "print" (the print that gave it),
    "threshold", "reject", "passed"} (empty when unverified before scoring)."""

    text: str
    label: str
    checks: tuple[dict, ...]


class _NonFinite(Exception):
    pass


def label_transcript(audio: np.ndarray, segments: Sequence[Segment], words: str,
                     embed: Callable[[np.ndarray], np.ndarray], voiceprints: dict[str, np.ndarray] | None,
                     why_no_voiceprint: str | None, authenticated: bool = False) -> Labelled:
    """The transcript `words` with its speaker label. `voiceprints` ({name: embedding}, the
    store's prints) None: unverified with `why_no_voiceprint`. Each check scores the audio
    against every print and keeps the best score, recording that print's name (DECISION (Frank,
    2026-12-03), design 12.11: a chunk is his if any print matches). Every reply is scored, on an
    `authenticated` call too (DECISION (Frank, 2026-12-02, about 14:45 PT), design 12.7: he wants
    to know if someone else talks on the call).
    Each chunk: under REJECT every segment of it is "not Frank"; at ACCEPT for its length it is
    the owner's; between the two it is the owner's on an `authenticated` call, else UNSURE. In a
    chunk of several segments that is not "not Frank", each segment of at least
    SEGMENT_MIN_SECONDS is scored alone and is "not Frank" under REJECT, else the chunk's label.
    A reply of under MIN_VERIFY_SECONDS of speech is not scored: Frank on an `authenticated`
    call, else unverified (too short). One label when every segment agrees (all UNSURE:
    unverified, under the Frank threshold), else mixed with a line per run ("Frank: ",
    "not Frank: ", "unverified: "). An embedding that raises or a score that is not finite makes
    the whole reply unverified, naming the error, on an authenticated call too; the words are
    returned either way."""
    checks: list[dict] = []

    def plain(label: str) -> Labelled:
        return Labelled(f"{header(label)}\n{words}", label, tuple(checks))

    def score(kind: str, spans, seconds: float, threshold: float) -> float:
        vector = embed(chunk_audio(audio, spans))
        scores = {name: cosine(vector, v) for name, v in voiceprints.items()}
        for name, value in scores.items():
            if not np.isfinite(value):
                raise _NonFinite(f"non-finite score {value} against print {name!r}")
        best = max(scores, key=scores.get)
        value = scores[best]
        checks.append({"kind": kind, "seconds": round(seconds, 2), "score": round(value, 3), "print": best,
                       "threshold": round(threshold, 3), "reject": REJECT, "passed": value >= threshold})
        return value

    if not voiceprints:
        return plain(unverified(why_no_voiceprint or "no voiceprint"))
    chunks = chunks_of(segments, len(audio) / RATE)
    speech = sum(c.seconds for c in chunks)
    if speech < MIN_VERIFY_SECONDS:
        if authenticated:
            return plain(OWNER)
        return plain(unverified(f"too little speech to verify: {speech:.1f}s"))
    names: list[tuple[str, str]] = []           # (label, text) per segment
    try:
        for c in chunks:
            threshold = accept_for(c.seconds)
            value = score("chunk", c.spans, c.seconds, threshold)
            if value < REJECT:
                chunk_name = OTHER
            elif value >= threshold or authenticated:
                chunk_name = OWNER
            else:
                chunk_name = UNSURE
            for seg in c.segments:
                seconds = seg.end - seg.start
                name = chunk_name
                if chunk_name != OTHER and len(c.segments) > 1 and seconds >= SEGMENT_MIN_SECONDS:
                    if score("segment", [(seg.start, seg.end)], seconds, accept_for(seconds)) < REJECT:
                        name = OTHER
                names.append((name, seg.text.strip()))
    except _NonFinite as e:
        log.error("speaker check failed: %s", e)
        checks.clear()
        return plain(unverified(f"verification failed: {e}"))
    except Exception as e:   # the label says so; never the owner by default
        log.exception("speaker check failed")
        checks.clear()
        return plain(unverified(f"verification failed: {type(e).__name__}: {e}"))
    if len({n for n, _ in names}) == 1:
        if names[0][0] == UNSURE:
            return plain(unverified("under the Frank threshold, not clearly another voice"))
        return plain(names[0][0])
    lines: list[tuple[str, str]] = []
    for name, text in names:
        if lines and lines[-1][0] == name:
            lines[-1] = (name, f"{lines[-1][1]} {text}")
        else:
            lines.append((name, text))
    body = "\n".join(f"{name}: {text}" for name, text in lines)
    return Labelled(f"{header(MIXED)}\n{body}", MIXED, tuple(checks))


# ------------------------------------------------------------------ enrolment

SOURCE_ACTIVE = "enrol_voice"       # one capture of him talking alone (the enrol_voice op)
SOURCE_PASSIVE = "passive"          # learned from his replies on normal calls (learn, bootstrap)
SOURCE_CLIPS = "reply_clips"        # enrolled from saved reply clips (enrol_clips, scripts/enrol_from_clips.py; 12.9)
SOURCES = (SOURCE_ACTIVE, SOURCE_PASSIVE, SOURCE_CLIPS)


@dataclasses.dataclass(frozen=True)
class Enrolment:
    embedding: np.ndarray
    speech_seconds: float
    windows: int
    self_scores: dict          # {"min", "median", "dropped"}: each window against the others (passive: + "cross_min")
    calls: int = 1             # the calls its windows came from
    source: str = SOURCE_ACTIVE


def _speech(audio: np.ndarray, segments: Sequence[Segment]) -> np.ndarray:
    """The speech of a capture: Whisper's segments with words, clipped to the audio, joined."""
    spans = [(max(0.0, s.start), min(len(audio) / RATE, s.end)) for s in segments if s.text.strip()]
    spans = [(a, b) for a, b in spans if b > a]
    return chunk_audio(audio, spans) if spans else np.zeros(0, dtype=np.float32)


def _unit_vectors(windows: Sequence[np.ndarray], embed: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Each window embedded and normalized, shape (n, EMBEDDING_DIM). Raises ValueError on an
    embedding of the wrong size, non-finite or zero."""
    if not windows:
        return np.zeros((0, EMBEDDING_DIM))
    vectors = np.stack([np.asarray(embed(w), dtype=np.float64).reshape(-1) for w in windows])
    if vectors.shape[1] != EMBEDDING_DIM:
        raise ValueError(f"the speaker model returned a {vectors.shape[1]}-d embedding, not {EMBEDDING_DIM}-d")
    norms = np.linalg.norm(vectors, axis=1)
    if not np.all(np.isfinite(vectors)) or not np.all(norms > 0):
        raise ValueError("the speaker model returned a non-finite or zero embedding; nothing was stored")
    return vectors / norms[:, None]


def _leave_one_out(vectors: np.ndarray) -> np.ndarray:
    total = vectors.sum(axis=0)
    return np.array([cosine(vectors[i], total - vectors[i]) for i in range(len(vectors))])


def enrol(audio: np.ndarray, segments: Sequence[Segment], embed: Callable[[np.ndarray], np.ndarray]) -> Enrolment:
    """The owner's voiceprint from one capture: the speech spans (Whisper's segments) joined,
    cut into ENROL_WINDOW_SECONDS windows (a last piece under half a window is dropped), each
    embedded. Each window is scored against the mean of the others (leave one out); a window
    under ENROL_WINDOW_MIN_SCORE is off the voice and dropped, and the voiceprint is the
    normalized mean of the windows kept. Raises ValueError, storing nothing, when there is less
    than ENROL_MIN_SPEECH_SECONDS of speech, more than ENROL_MAX_DROPPED of the windows were
    dropped (someone else spoke, or the line was bad), or fewer than ENROL_MIN_WINDOWS are
    left."""
    speech = _speech(audio, segments)
    seconds = len(speech) / RATE
    if seconds < ENROL_MIN_SPEECH_SECONDS:
        raise ValueError(f"only {seconds:.1f}s of speech was captured; enrolment needs at least "
                         f"{ENROL_MIN_SPEECH_SECONDS:g}s. Nothing was stored; ask him to talk for longer and enrol again.")
    step = int(ENROL_WINDOW_SECONDS * RATE)
    windows = [speech[i:i + step] for i in range(0, len(speech), step)]
    if len(windows[-1]) < step // 2:
        windows.pop()
    vectors = _unit_vectors(windows, embed)
    loo = _leave_one_out(vectors)
    keep = loo >= ENROL_WINDOW_MIN_SCORE
    stats = {"min": round(float(loo.min()), 3), "median": round(float(np.median(loo)), 3),
             "dropped": int((~keep).sum())}
    if (~keep).sum() > ENROL_MAX_DROPPED * len(windows) or keep.sum() < ENROL_MIN_WINDOWS:
        raise ValueError(f"the enrolment audio is not one consistent voice ({stats['dropped']} of {len(windows)} "
                         f"windows off the voice, at most {ENROL_MAX_DROPPED:.0%} allowed; scores {stats}). "
                         f"Nothing was stored; make sure only the owner speaks and enrol again.")
    mean = vectors[keep].sum(axis=0)
    mean = mean / np.linalg.norm(mean)
    return Enrolment(mean.astype(np.float32), round(seconds, 1), int(keep.sum()), stats)


# ------------------------------------------------------------------ passive enrolment
# Owner decision 2026-12-02 (docs/DESIGN_REMOTE_DAEMON.md 12.6): the voiceprint is learned from
# his replies on normal calls, never from a forced monologue. Every reply's speech is cut into
# full ENROL_WINDOW_SECONDS windows, embedded and pooled with the call it came from. The pool
# becomes the voiceprint (bootstrap) only when the dominant voice is consistent across calls.
# After that nothing changes a print (DECISION (Frank, 2026-12-03), design 12.11: ACCEPT is
# calibrated on the exact prints installed; refinement had moved the stranger max, 12.10).

PASSIVE_MIN_WINDOWS = 20            # 60 s of his speech in the voiceprint (12.6: 1.5x the 40 s calibrated)
PASSIVE_MIN_CALLS = 2               # from at least this many calls...
PASSIVE_MIN_CALL_WINDOWS = 5        # ...each giving at least 15 s of the kept voice
PASSIVE_MAX_DROPPED = 0.20          # more of the pooled windows off the voice than this: not yet (one voice?)
PASSIVE_MIN_MEDIAN = 0.95           # the kept windows' leave-one-out median: a pool with a third or more of a
                                    # close second voice sits under it (12.6 calibration; clean p5 0.959)
PASSIVE_MEDIAN_SAMPLE = 32          # ...taken over this many kept windows, evenly spaced: the pool size it was
                                    # calibrated at (a leave-one-out score rises with the pool, so the gate would
                                    # loosen as a refused pool grows to POOL_MAX_WINDOWS)
PASSIVE_CLUSTER_PASSES = 10         # the leave-one-out rule iterated until the kept set stops changing
POOL_MAX_WINDOWS = 200              # the pool before enrolment: newest kept (10 min)
LEARN_EVENT = "voiceprint_learned"
LEARN_FAILED_EVENT = "voiceprint_learn_failed"


def reply_windows(audio: np.ndarray, segments: Sequence[Segment],
                  embed: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """A reply's speech (Whisper's segments, joined) cut into full ENROL_WINDOW_SECONDS windows,
    each embedded and normalized: shape (n, EMBEDDING_DIM), n 0 for under one window."""
    speech = _speech(audio, segments)
    step = int(ENROL_WINDOW_SECONDS * RATE)
    return _unit_vectors([speech[i:i + step] for i in range(0, len(speech) - step + 1, step)], embed)


def cluster(vectors: np.ndarray) -> np.ndarray | None:
    """The dominant voice among `vectors` (unit rows), as a boolean mask. Seeded with the half of
    the windows most like the rest (by median cosine to the others: the majority voice's windows
    sit closer to each other), then enrol's rule iterated: every window is scored against the
    mean of the windows kept by the last pass (a kept window leave-one-out), and is kept at
    ENROL_WINDOW_MIN_SCORE or more, until the kept set stops changing. None when it has not
    settled after PASSIVE_CLUSTER_PASSES (no dominant voice: not promoted).
    A plain leave-one-out against the mean of all (enrol) fails when another voice fills a
    quarter of the pool: the mean sits between the voices and every window falls under it."""
    n = len(vectors)
    if n < 2:
        return np.ones(n, dtype=bool)
    gram = vectors @ vectors.T
    np.fill_diagonal(gram, np.nan)
    typical = np.nanmedian(gram, axis=1)
    keep = np.zeros(n, dtype=bool)
    keep[np.argsort(-typical, kind="stable")[:(n + 1) // 2]] = True
    for _ in range(PASSIVE_CLUSTER_PASSES):
        if keep.sum() < 2:
            return keep
        total = vectors[keep].sum(axis=0)
        scores = np.array([cosine(v, total - v) if k else cosine(v, total) for v, k in zip(vectors, keep)])
        new = scores >= ENROL_WINDOW_MIN_SCORE
        if np.array_equal(new, keep):
            return keep
        keep = new
    return None


def bootstrap(calls: Sequence[str], vectors: np.ndarray) -> tuple[Enrolment | None, dict]:
    """The voiceprint from the pool (`calls[i]` is the call window `vectors[i]` came from), or
    None while the pool is not enough, with the progress {"pooled", "kept", "calls", "seconds",
    "needs"}. Promoted only when: at least PASSIVE_MIN_WINDOWS windows, at most
    PASSIVE_MAX_DROPPED of them off the dominant voice (cluster), at least PASSIVE_MIN_CALLS calls
    each with PASSIVE_MIN_CALL_WINDOWS kept windows, PASSIVE_MIN_WINDOWS kept windows from those
    calls, and each such call's kept windows, averaged, reaching accept_for(their length)
    against those of the other calls (the voice is the same person on every call)."""
    n = len(vectors)
    progress = {"pooled": n, "kept": 0, "calls": 0, "seconds": 0.0}
    need = (f"{PASSIVE_MIN_WINDOWS * ENROL_WINDOW_SECONDS:g}s of one voice across {PASSIVE_MIN_CALLS} calls, "
            f"each at least {PASSIVE_MIN_CALL_WINDOWS * ENROL_WINDOW_SECONDS:g}s")
    if n == 0:
        return None, {**progress, "needs": need}
    keep = cluster(vectors)
    if keep is None:
        return None, {**progress, "needs": f"{need} (no single voice settles in the pool)"}
    calls_a = np.asarray(calls)
    counts = {c: int((keep & (calls_a == c)).sum()) for c in dict.fromkeys(calls)}
    good = [c for c, k in counts.items() if k >= PASSIVE_MIN_CALL_WINDOWS]
    use = keep & np.isin(calls_a, good)
    progress.update(kept=int(keep.sum()), calls=len(good), seconds=round(float(use.sum()) * ENROL_WINDOW_SECONDS, 1))
    dropped = int((~keep).sum())
    if n < PASSIVE_MIN_WINDOWS:
        return None, {**progress, "needs": need}
    if dropped > PASSIVE_MAX_DROPPED * n:
        return None, {**progress, "needs": f"{need} ({dropped} of {n} pooled windows are off the main voice, "
                                           f"at most {PASSIVE_MAX_DROPPED:.0%}: more than one voice)"}
    if len(good) < PASSIVE_MIN_CALLS or use.sum() < PASSIVE_MIN_WINDOWS:
        return None, {**progress, "needs": need}
    cross = {}
    for c in good:
        mine, rest = use & (calls_a == c), use & (calls_a != c)
        score = cosine(vectors[mine].sum(axis=0), vectors[rest].sum(axis=0))
        threshold = accept_for(float(mine.sum()) * ENROL_WINDOW_SECONDS)
        cross[c] = round(score, 3)
        if not score >= threshold:
            return None, {**progress, "needs": f"{need} (call {c} does not match the others: "
                                               f"{score:.3f} < {threshold:.3f})"}
    loo = _leave_one_out(vectors[use])
    kept = vectors[use]
    sample = kept[np.linspace(0, len(kept) - 1, min(len(kept), PASSIVE_MEDIAN_SAMPLE)).round().astype(int)]
    median = float(np.median(_leave_one_out(sample)))
    if median < PASSIVE_MIN_MEDIAN:
        return None, {**progress, "needs": f"{need} (the kept windows are not consistent enough: median "
                                           f"{median:.3f} < {PASSIVE_MIN_MEDIAN})"}
    mean = vectors[use].sum(axis=0)
    mean = mean / np.linalg.norm(mean)
    stats = {"min": round(float(loo.min()), 3), "median": round(median, 3), "dropped": dropped,
             "cross_min": min(cross.values())}
    return (Enrolment(mean.astype(np.float32), round(float(use.sum()) * ENROL_WINDOW_SECONDS, 1), int(use.sum()),
                      stats, calls=len(good), source=SOURCE_PASSIVE), progress)


# ------------------------------------------------------------------ the store

def valid_embedding(values) -> bool:
    """A list of EMBEDDING_DIM finite numbers with a norm above zero."""
    if (not isinstance(values, list) or len(values) != EMBEDDING_DIM
            or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in values)):
        return False
    v = np.asarray(values, dtype=np.float64)
    return bool(np.all(np.isfinite(v)) and np.linalg.norm(v) > 0)


VOICEPRINT_FILE_VERSION = 3
VOICEPRINT_FIELDS = ("version", "model", "revision", "prints", "windows")
PRINT_FIELDS = ("name", "embedding", "source", "enrolled_at", "speech_seconds", "windows", "calls", "self_scores")
WINDOW_FIELDS = ("call", "at", "embedding")
# A version 1 or 2 file holds one voiceprint, read as one print of this name (DECISION (Frank,
# 2026-12-03), design 12.11: the version 2 file installed then was his healthy voiceprint).
CONVERTED_PRINT_NAME = "healthy"


def _count(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= 1


def _valid_print(p) -> bool:
    return (isinstance(p, dict) and set(p) == set(PRINT_FIELDS) and isinstance(p["name"], str) and p["name"] != ""
            and valid_embedding(p["embedding"]) and p["source"] in SOURCES and isinstance(p["enrolled_at"], str)
            and isinstance(p["speech_seconds"], (int, float)) and not isinstance(p["speech_seconds"], bool)
            and math.isfinite(p["speech_seconds"]) and p["speech_seconds"] > 0
            and _count(p["windows"]) and _count(p["calls"]) and isinstance(p["self_scores"], dict))


def _valid_file(data) -> bool:
    if not isinstance(data, dict) or set(data) != set(VOICEPRINT_FIELDS) or data["version"] != VOICEPRINT_FILE_VERSION:
        return False
    if not isinstance(data["model"], str) or not isinstance(data["revision"], str):
        return False
    prints = data["prints"]
    if not isinstance(prints, list) or not all(_valid_print(p) for p in prints):
        return False
    if len({p["name"] for p in prints}) != len(prints):
        return False
    windows = data["windows"]
    if not isinstance(windows, list) or len(windows) > POOL_MAX_WINDOWS or (prints and windows):
        return False
    return all(isinstance(w, dict) and set(w) == set(WINDOW_FIELDS) and isinstance(w["call"], str)
               and valid_embedding(w["embedding"]) for w in windows)


V1_FIELDS = ("version", "model", "revision", "embedding", "enrolled_at", "speech_seconds", "windows", "self_scores")
V2_FIELDS = ("version", "model", "revision", "enrolled", "windows")
V2_ENROLLED_FIELDS = ("embedding", "anchor", "anchor_windows", "source", "enrolled_at", "speech_seconds", "windows",
                      "calls", "self_scores", "refined_windows", "refined_at")


def _valid_v1(data) -> bool:
    """A version 1 file (one enrol_voice voiceprint, commit bcc3fd8): the format before 12.6."""
    return (isinstance(data, dict) and set(data) == set(V1_FIELDS) and data["version"] == 1
            and valid_embedding(data["embedding"]) and isinstance(data["windows"], int)
            and not isinstance(data["windows"], bool) and data["windows"] >= 1)


def _valid_v2(data) -> bool:
    """A version 2 file (one voiceprint, refined from calls; 12.6 to 12.10)."""
    if not isinstance(data, dict) or set(data) != set(V2_FIELDS) or data["version"] != 2:
        return False
    if not isinstance(data["model"], str) or not isinstance(data["revision"], str):
        return False
    e = data["enrolled"]
    if e is not None and (not isinstance(e, dict) or set(e) != set(V2_ENROLLED_FIELDS)
                          or not valid_embedding(e["embedding"]) or e["source"] not in SOURCES):
        return False
    windows = data["windows"]
    return (isinstance(windows, list) and len(windows) <= POOL_MAX_WINDOWS
            and all(isinstance(w, dict) and set(w) == set(WINDOW_FIELDS) and isinstance(w["call"], str)
                    and valid_embedding(w["embedding"]) for w in windows))


def _from_v1(data: dict) -> dict:
    """Version 1 as version 3: its voiceprint is one enrol_voice print."""
    return {"version": VOICEPRINT_FILE_VERSION, "model": data["model"], "revision": data["revision"],
            "prints": [{"name": CONVERTED_PRINT_NAME, "embedding": data["embedding"], "source": SOURCE_ACTIVE,
                        "enrolled_at": data["enrolled_at"], "speech_seconds": data["speech_seconds"],
                        "windows": data["windows"], "calls": 1, "self_scores": data["self_scores"]}],
            "windows": []}


def _from_v2(data: dict) -> dict:
    """Version 2 as version 3. Enrolled: one print, its embedding the voiceprint in use (the
    anchor with its refinement windows already in it); the refinement windows themselves are
    not kept, as nothing refines a print any more (12.11). Not enrolled: the pool, unchanged."""
    e = data["enrolled"]
    if e is None:
        return {"version": VOICEPRINT_FILE_VERSION, "model": data["model"], "revision": data["revision"],
                "prints": [], "windows": data["windows"]}
    return {"version": VOICEPRINT_FILE_VERSION, "model": data["model"], "revision": data["revision"],
            "prints": [{"name": CONVERTED_PRINT_NAME, "embedding": e["embedding"], "source": e["source"],
                        "enrolled_at": e["enrolled_at"], "speech_seconds": e["speech_seconds"],
                        "windows": e["windows"], "calls": e["calls"], "self_scores": e["self_scores"]}],
            "windows": []}


def read_voiceprint(data) -> tuple[dict, int | None]:
    """A voiceprint file's parsed JSON as version 3, and the version it was converted from (1 or
    2; None when it is version 3). The one reader of the format: VoiceprintStore.open and the
    calibration scripts. Raises ValueError on a body the store refuses; the model and revision
    are the caller's to check."""
    converted = None
    for version, valid, convert in ((1, _valid_v1, _from_v1), (2, _valid_v2, _from_v2)):
        if valid(data):
            data, converted = convert(data), version
            break
    if not _valid_file(data):
        raise ValueError(f"not version {VOICEPRINT_FILE_VERSION} with fields {VOICEPRINT_FIELDS}, prints each "
                         f"{PRINT_FIELDS} with a unique name, and at most {POOL_MAX_WINDOWS} pool windows "
                         f"{WINDOW_FIELDS} (none once there are prints), every embedding a finite, non-zero "
                         f"{EMBEDDING_DIM}-d vector (nor version 1 or 2)")
    return data, converted


def _unit(values) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    return v / np.linalg.norm(v)


def _shown(p: dict) -> dict:
    """A print's fields but its embedding (info, save, add_print: the status op shows the rest)."""
    return {k: p[k] for k in PRINT_FIELDS if k != "embedding"}


class VoiceprintStore:
    """The owner's voiceprints, SPEAK_VOICEPRINT_FILE on the speak_state volume, version 3:
    {"version", "model", "revision", "prints": [{"name", "embedding", "source" (enrol_voice,
    passive or reply_clips), "enrolled_at", "speech_seconds", "windows", "calls", "self_scores"}],
    "windows": [{"call", "at", "embedding"}]}. A chunk is scored against every print and takes
    the best score (label_transcript; DECISION (Frank, 2026-12-03), design 12.11). "prints"
    empty: not enrolled, and "windows" is the passive pool (at most POOL_MAX_WINDOWS, the
    newest); with prints, "windows" is empty. A print never changes once made (12.11: ACCEPT is
    calibrated on the exact prints installed). Version 1 and 2 files are read as one print named
    CONVERTED_PRINT_NAME and written as version 3 at the next change. Written with the
    missed-call store's atomic write. A missing file means not enrolled and an empty pool; an
    unreadable or malformed one stops the daemon, as the other state files do. A file made with
    another model or revision is not used: the daemon starts again from an empty pool (its
    embeddings mean nothing to this model) and the file is moved aside."""

    def __init__(self, path: str, tz: datetime.tzinfo, model: str, revision: str, data: dict) -> None:
        self.path = path
        self.tz = tz
        self.model = model
        self.revision = revision
        self._data = data
        self._lock = threading.Lock()
        self._progress = self._bootstrap_progress()

    @classmethod
    def open(cls, path: str, tz: datetime.tzinfo, model: str, revision: str) -> "VoiceprintStore":
        directory = os.path.dirname(path) or "."
        if not os.path.isdir(directory):
            raise RuntimeError(f"SPEAK_VOICEPRINT_FILE {path!r}: directory {directory!r} does not exist")
        empty = {"version": VOICEPRINT_FILE_VERSION, "model": model, "revision": revision, "prints": [],
                 "windows": []}
        if not os.path.exists(path):
            log.warning("voiceprint: %s does not exist; labels are unverified until the voiceprint is learned "
                        "from calls (or enrol_voice)", path)
            return cls(path, tz, model, revision, empty)
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        try:
            data, converted = read_voiceprint(data)
        except ValueError as e:
            raise RuntimeError(f"voiceprint file {path!r} is {e}") from None
        if converted is not None:
            log.warning("voiceprint: %s is version %d; read as version %d with %d print(s) named %r; written "
                        "as version %d at the next change", path, converted, VOICEPRINT_FILE_VERSION,
                        len(data["prints"]), CONVERTED_PRINT_NAME, VOICEPRINT_FILE_VERSION)
        if (data["model"], data["revision"]) != (model, revision):
            kept = f"{path}.{data['revision']}.json"
            os.replace(path, kept)
            log.error("voiceprint: %s was made with %s@%s, not %s@%s; moved to %s (not deleted) and not used; "
                      "learning again from calls", path, data["model"], data["revision"], model, revision, kept)
            return cls(path, tz, model, revision, empty)
        if not data["prints"]:
            log.info("voiceprint: not enrolled yet, %d windows pooled from calls", len(data["windows"]))
        for p in data["prints"]:
            log.info("voiceprint: print %r enrolled %s (%s, %ss of speech, %d calls)", p["name"], p["enrolled_at"],
                     p["source"], p["speech_seconds"], p["calls"])
        return cls(path, tz, model, revision, data)

    def _bootstrap_progress(self) -> dict | None:
        if self._data["prints"]:
            return None
        windows = self._data["windows"]
        if not windows:
            return {"pooled": 0, "kept": 0, "calls": 0, "seconds": 0.0, "needs": bootstrap([], np.zeros((0, EMBEDDING_DIM)))[1]["needs"]}
        _, progress = bootstrap([w["call"] for w in windows], np.stack([_unit(w["embedding"]) for w in windows]))
        return progress

    def current(self) -> tuple[dict[str, np.ndarray] | None, str | None]:
        """({print name: embedding}, None), or (None, why there is none yet)."""
        with self._lock:
            prints = self._data["prints"]
            progress = self._progress
            if prints:
                return {p["name"]: np.asarray(p["embedding"], dtype=np.float32) for p in prints}, None
        return None, (f"no voiceprint enrolled yet; learning his voice from calls: {progress['seconds']:g}s "
                      f"of one voice from {progress['calls']} call(s) so far")

    def info(self) -> dict:
        """{"prints": each print's fields but the embedding (empty before enrolment); "windows":
        how many are pooled; "learning": the bootstrap progress before enrolment, None after}."""
        with self._lock:
            return {"prints": [_shown(p) for p in self._data["prints"]], "windows": len(self._data["windows"]),
                    "learning": self._progress}

    def save(self, e: Enrolment, name: str) -> dict:
        """Replace every print with `e`, named `name` (enrol_voice, or a bootstrap); the pool is
        emptied. Returns the print's fields but the embedding."""
        with self._lock:
            p = self._print(e, name)
            self._write({**self._header(), "prints": [p], "windows": []})
            self._progress = None
            return _shown(p)

    def add_print(self, e: Enrolment, name: str) -> dict:
        """Add `e` as one more print named `name` (scripts/enrol_from_clips.py --add; 12.11). There
        must be a print already and none of that name. Returns the print's fields but the embedding."""
        with self._lock:
            prints = self._data["prints"]
            if not prints:
                raise ValueError("no print enrolled yet: add_print adds to an enrolled set, save starts one")
            if name in {p["name"] for p in prints}:
                raise ValueError(f"a print named {name!r} is already stored")
            p = self._print(e, name)
            self._write({**self._header(), "prints": prints + [p], "windows": []})
            return _shown(p)

    def _header(self) -> dict:
        return {"version": VOICEPRINT_FILE_VERSION, "model": self.model, "revision": self.revision}

    def _print(self, e: Enrolment, name: str) -> dict:
        if not isinstance(name, str) or not name:
            raise ValueError(f"a print needs a non-empty name, got {name!r}")
        embedding = [round(float(x), 7) for x in e.embedding]
        if not valid_embedding(embedding):
            raise ValueError(f"refusing to store a voiceprint that is not a finite, non-zero {EMBEDDING_DIM}-d vector")
        return {"name": name, "embedding": embedding, "source": e.source, "enrolled_at": self._now(),
                "speech_seconds": e.speech_seconds, "windows": e.windows, "calls": e.calls,
                "self_scores": e.self_scores}

    def _now(self) -> str:
        return datetime.datetime.now(self.tz).isoformat(timespec="seconds")

    def learn(self, call: str, windows: Callable[[], np.ndarray]) -> dict | None:
        """One reply on a call (docs/DESIGN_REMOTE_DAEMON.md 12.6). Not enrolled: its windows
        (`windows()`, reply_windows) join the pool under `call`, the oldest beyond
        POOL_MAX_WINDOWS leave, and the pool is tried (bootstrap); a promotion is saved as the
        one print, named SOURCE_PASSIVE. Enrolled: the reply is not used (no print is refined:
        12.11). Returns what happened ({"action": "pooled" | "promoted", ...}) or None when the
        reply was not used. Raises on a bad embedding or a failed write; the stored state is
        then unchanged. The embedding runs outside the lock; the state is read again under it."""
        with self._lock:
            if self._data["prints"]:
                return None
        vectors = windows()
        if len(vectors) == 0:
            return None
        with self._lock:
            if self._data["prints"]:        # enrolled meanwhile (enrol_voice)
                return None
            return self._pool(call, vectors)

    def _new_windows(self, call: str, vectors: np.ndarray) -> list[dict]:
        at = self._now()
        out = []
        for v in vectors:
            embedding = [round(float(x), 6) for x in v]
            if not valid_embedding(embedding):
                raise ValueError(f"refusing to keep a window that is not a finite, non-zero {EMBEDDING_DIM}-d vector")
            out.append({"call": call, "at": at, "embedding": embedding})
        return out

    def _pool(self, call: str, vectors: np.ndarray) -> dict:
        windows = (self._data["windows"] + self._new_windows(call, vectors))[-POOL_MAX_WINDOWS:]
        enrolment, progress = bootstrap([w["call"] for w in windows],
                                        np.stack([_unit(w["embedding"]) for w in windows]))
        if enrolment is None:
            self._write({**self._data, "windows": windows})
            self._progress = progress
            return {"action": "pooled", "added": len(vectors), **progress}
        p = self._print(enrolment, SOURCE_PASSIVE)
        self._write({**self._header(), "prints": [p], "windows": []})
        self._progress = None
        stored = _shown(p)
        log.warning("voiceprint: learned from calls and enrolled: %s", stored)
        return {"action": "promoted", "added": len(vectors), **stored}

    def _write(self, data: dict) -> None:
        """Atomic write, then the swap in memory (the caller holds the lock)."""
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, allow_nan=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        fd = os.open(os.path.dirname(self.path) or ".", os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        self._data = data


# ------------------------------------------------------------------ reply clips (12.8)

CLIP_EVENT = "reply_clip_saved"           # call_debug: one reply's audio kept for recalibration
CLIP_FAILED_EVENT = "reply_clip_failed"   # call_debug: keeping it failed; the reply was labelled as usual
CLIP_MIN_MAX_BYTES = 10 * 1024 * 1024     # a cap under this would prune a long reply as soon as it is written
TAILS_DIR = "tails"                       # each clip's tail WAV, <dir>/tails/<name>.wav (docs/DESIGN_TURN_TAKING.md 4.5)
TAIL_SPEECH, TAIL_HOLD, TAIL_QUIET = "speech", "hold", "quiet"   # the VAD's state over one block of the tail


@dataclasses.dataclass(frozen=True)
class VadTrace:
    """The capture VAD's speech probability per block (docs/DESIGN_TURN_TAKING.md 4.5): probs[i]
    covers samples [i * block, (i + 1) * block) of the capture. A block at or above `threshold`
    is speech (it starts speech and resets a silence); under `end_threshold` it is quiet (it
    starts or continues the silence that ends the capture); between them it holds (Silero's
    VADIterator neither starts nor resets a silence there)."""
    probs: np.ndarray
    block: int
    threshold: float
    end_threshold: float

    def state(self, p: float) -> str:
        return TAIL_SPEECH if p >= self.threshold else TAIL_QUIET if p < self.end_threshold else TAIL_HOLD

    def timeline(self, start: int) -> list[list]:
        """The VAD's runs from sample `start` of the capture to its end: [state, from_ms, to_ms],
        in ms from `start`. The first block may begin before `start`; its run is counted from 0."""
        first = start // self.block
        runs: list[list] = []
        for i in range(first, len(self.probs)):
            state = self.state(float(self.probs[i]))
            a = max(0, round((i * self.block - start) / RATE * 1000))
            b = round(((i + 1) * self.block - start) / RATE * 1000)
            if runs and runs[-1][0] == state:
                runs[-1][2] = b
            else:
                runs.append([state, a, b])
        return runs


def timeline_text(runs: Sequence[Sequence]) -> str:
    """A tail timeline for the log: "speech 0-420 ms, hold 420-610 ms, quiet 610-2620 ms"."""
    return ", ".join(f"{state} {a}-{b} ms" for state, a, b in runs) if runs else "no blocks"


class ReplyClips:
    """Every labelled reply's audio, kept for recalibrating ACCEPT on Frank's real call audio
    (DECISION (Frank, 2026-12-02), docs/DESIGN_REMOTE_DAEMON.md 12.8). One clip is the capture
    from the later of `skip_seconds` (the capture's pre-roll: an echo of the ear-open beep from
    his phone could sit in it) and the start of Whisper's first segment with words, to the end
    of its last, as 16 kHz mono 16-bit WAV. The capture holds only incoming call audio; ours is
    never mixed in. Beside it, <name>.json: the label, the checks with their scores and thresholds,
    the call, authenticated, verified, the words, and the segments in seconds from the clip's
    start. And the tail (docs/DESIGN_TURN_TAKING.md 4.5): the capture from the end of his last
    word to the end of the capture, as tails/<name>.wav, with the VAD's per-block probabilities
    and speech/hold/quiet timeline over it in the sidecar's "tail". A clip's WAV, sidecar and tail
    together are one entry; all entries stay under `max_bytes`: after each write the oldest are
    removed. Not thread-safe by itself; the daemon calls it with the audio lock held."""

    def __init__(self, directory: str, max_bytes: int, tz: datetime.tzinfo,
                 index: list[tuple[str, int]]) -> None:
        self.directory = directory
        self.max_bytes = max_bytes
        self.tz = tz
        self._index = index                       # (name, bytes of the entry: clip, tail and sidecar), oldest first
        self._seq = 0

    @classmethod
    def open(cls, directory: str, max_bytes: int, tz: datetime.tzinfo) -> "ReplyClips":
        if max_bytes < CLIP_MIN_MAX_BYTES:
            raise ValueError(f"the reply clip cap is {max_bytes} bytes; it must be at least {CLIP_MIN_MAX_BYTES}")
        tails = os.path.join(directory, TAILS_DIR)
        os.makedirs(tails, exist_ok=True)
        for d in (directory, tails):
            for f in os.listdir(d):
                if f.endswith(".tmp"):          # a write cut short by a crash
                    os.unlink(os.path.join(d, f))
        names = sorted({f[:-len(".wav")] for f in os.listdir(directory) if f.endswith(".wav")}
                       | {f[:-len(".json")] for f in os.listdir(directory) if f.endswith(".json")}
                       | {f[:-len(".wav")] for f in os.listdir(tails) if f.endswith(".wav")})
        store = cls(directory, max_bytes, tz, [(n, store_size(directory, n)) for n in names])
        store._prune()
        log.info("reply clips: %d in %s, %.1f MB of a %.0f MB cap", len(store._index), directory,
                 store.total_bytes() / 1e6, max_bytes / 1e6)
        return store

    def total_bytes(self) -> int:
        return sum(size for _name, size in self._index)

    def save(self, audio: np.ndarray, segments: Sequence[Segment], *, skip_seconds: float, call: str, label: str,
             authenticated: bool, verified: bool, checks: Sequence[dict], text: str,
             vad: VadTrace, mood: dict | None = None) -> dict | None:
        """Keep one reply and its tail. None when Whisper found no words after `skip_seconds`
        (nothing to keep). `vad`: the capture VAD's per-block probabilities over `audio`.
        `mood` (the input mood fields, design 13.3) is written into the sidecar as given.
        Raises on a `vad` that does not cover `audio` block for block, on a clip bigger than the
        cap (nothing written), on a failed write (no partial entry left) and on a failed prune
        (the clip is kept and still counted)."""
        if len(vad.probs) != len(audio) // vad.block:
            raise ValueError(f"{len(vad.probs)} VAD probabilities for {len(audio)} samples in blocks of {vad.block}")
        seconds = len(audio) / RATE
        spans = [(max(skip_seconds, s.start), min(seconds, s.end), s.text) for s in segments if s.text.strip()]
        spans = [(a, b, t) for a, b, t in spans if b > a]
        if not spans:
            return None
        start, end = min(a for a, _b, _t in spans), max(b for _a, b, _t in spans)
        clip = audio[int(start * RATE):int(end * RATE)]
        tail = audio[int(end * RATE):]   # from the end of his last word to the end of the capture
        if (len(clip) + len(tail)) * 2 + 4096 > self.max_bytes:
            raise ValueError(f"a {len(clip) / RATE:.0f}s clip with its {len(tail) / RATE:.0f}s tail is bigger than the {self.max_bytes} byte cap; not kept")
        now = datetime.datetime.now(self.tz)
        self._seq += 1
        name = f"{now.astimezone(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}-{self._seq:04d}"   # UTC: sorts in time order
        sidecar = {"at": now.isoformat(timespec="milliseconds"), "call": call, "label": label,
                   "authenticated": authenticated, "verified": verified, "checks": list(checks),
                   "text": text, "seconds": round(len(clip) / RATE, 3), "rate": RATE,
                   "segments": [{"start": round(a - start, 3), "end": round(b - start, 3), "text": t}
                                for a, b, t in spans],
                   "tail": {"file": f"{TAILS_DIR}/{name}.wav", "seconds": round(len(tail) / RATE, 3),
                            "vad_block": vad.block, "vad_threshold": vad.threshold,
                            "vad_end_threshold": vad.end_threshold,
                            "vad": vad.timeline(int(end * RATE)),
                            # the blocks from the one holding the tail's first sample
                            "vad_probs": [round(float(p), 3) for p in vad.probs[int(end * RATE) // vad.block:]]}}
        if mood is not None:
            sidecar.update(mood)
        wav_path, json_path, tail_path = self._paths(name)
        try:
            _write_wav(wav_path + ".tmp", clip)
            _write_wav(tail_path + ".tmp", tail)
            with open(json_path + ".tmp", "w", encoding="utf-8") as f:
                json.dump(sidecar, f, ensure_ascii=False, allow_nan=False)
            os.replace(json_path + ".tmp", json_path)
            os.replace(tail_path + ".tmp", tail_path)
            os.replace(wav_path + ".tmp", wav_path)
        except BaseException:
            for p in (wav_path, json_path, tail_path):
                for q in (p, p + ".tmp"):
                    if os.path.exists(q):
                        os.unlink(q)
            raise
        self._index.append((name, store_size(self.directory, name)))
        pruned = self._prune()
        return {"clip": name, "seconds": sidecar["seconds"], "tail_seconds": sidecar["tail"]["seconds"],
                "tail_vad": sidecar["tail"]["vad"], "pruned": pruned,
                "clips": len(self._index), "mb": round(self.total_bytes() / 1e6, 1)}

    def _paths(self, name: str) -> tuple[str, str, str]:
        return _entry_paths(self.directory, name)

    def _prune(self) -> int:
        """Removes the oldest entries (clip, tail, sidecar) until the total is at most max_bytes; how many were removed."""
        pruned = 0
        while self._index and self.total_bytes() > self.max_bytes:
            name = self._index[0][0]
            try:
                for p in self._paths(name):
                    if os.path.exists(p):
                        os.unlink(p)
            except OSError as e:     # what is left of the entry stays counted, so the cap is not lost
                self._index[0] = (name, store_size(self.directory, name))
                raise RuntimeError(f"removing the old clip {name} failed after {pruned} were removed: {e}") from e
            self._index.pop(0)
            pruned += 1
        return pruned


def _entry_paths(directory: str, name: str) -> tuple[str, str, str]:
    """One entry's clip WAV, sidecar and tail WAV."""
    return (os.path.join(directory, name + ".wav"), os.path.join(directory, name + ".json"),
            os.path.join(directory, TAILS_DIR, name + ".wav"))


def _write_wav(path: str, audio: np.ndarray) -> None:
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())


def store_size(directory: str, name: str) -> int:
    """Bytes of one entry: the clip's WAV, its sidecar and its tail WAV (any may be missing)."""
    return sum(os.path.getsize(p) for p in _entry_paths(directory, name) if os.path.exists(p))


# ------------------------------------------------------------------ enrolment from saved clips (12.9)

def read_clip(wav_path: str) -> tuple[np.ndarray, list[Segment], dict]:
    """One ReplyClips pair: (audio as float32 at RATE, its segments in seconds from the clip's
    start, the sidecar). Raises ValueError on a WAV that is not RATE mono 16-bit, or a sidecar
    whose rate is not RATE or with no segments."""
    if not wav_path.endswith(".wav"):
        raise ValueError(f"{wav_path!r} is not a reply clip's .wav")
    with wave.open(wav_path, "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (RATE, 1, 2):
            raise ValueError(f"{wav_path}: {w.getframerate()} Hz, {w.getnchannels()} channel(s), "
                             f"{8 * w.getsampwidth()}-bit; a reply clip is {RATE} Hz mono 16-bit")
        audio = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32767.0
    with open(wav_path[:-len(".wav")] + ".json", encoding="utf-8") as f:
        sidecar = json.load(f)
    if sidecar.get("rate") != RATE or not sidecar.get("segments") or not isinstance(sidecar.get("call"), str):
        raise ValueError(f"{wav_path}: the sidecar's rate is {sidecar.get('rate')!r} (not {RATE}), it has no "
                         f"segments, or no call")
    segments = [Segment(float(s["start"]), float(s["end"]), str(s["text"])) for s in sidecar["segments"]]
    return audio, segments, sidecar


def enrol_clips(clips: Sequence[tuple[np.ndarray, Sequence[Segment], dict]],
                embed: Callable[[np.ndarray], np.ndarray]) -> Enrolment:
    """The owner's voiceprint from saved reply clips (read_clip), by enrol's rule exactly: the
    clips' speech joined in the order given and enrolled as one capture (the same windows,
    leave-one-out check and refusals). Source SOURCE_CLIPS; `calls` is the number of distinct
    calls the clips came from. The caller picks clips of the owner alone: the check refuses a
    second voice only above ENROL_MAX_DROPPED of the windows."""
    if not clips:
        raise ValueError("no clips given; nothing was stored")
    audio, segments, offset = [], [], 0.0
    for a, segs, _side in clips:
        audio.append(a)
        segments += [Segment(s.start + offset, s.end + offset, s.text) for s in segs]
        offset += len(a) / RATE
    e = enrol(np.concatenate(audio), segments, embed)
    return dataclasses.replace(e, calls=len({side["call"] for _a, _s, side in clips}), source=SOURCE_CLIPS)
