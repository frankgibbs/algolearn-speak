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

How: the voiceprint is the mean of the owner's speech windows that agree with each other,
learned passively from his replies on normal calls (learn, bootstrap: owner decision 2026-12-02,
section 12.6), or from one enrol_voice capture of at least ENROL_MIN_SPEECH_SECONDS of his
speech, kept in SPEAK_VOICEPRINT_FILE on the speak_state volume. A reply is split into chunks along Whisper's segments (segments join
until a chunk holds MIN_CHUNK_SECONDS),
each chunk is embedded (Engines.embed, WavLM x-vector) and scored by cosine similarity against
the voiceprint: at or above accept_for(the chunk's length) is the owner, and each segment of a
chunk that passed is checked alone (see label_transcript).

Stdlib and numpy only; the embedding is passed in, so this module is tested without a model.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import logging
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
# ACCEPT: the score a chunk needs to be the owner's. DECISION (Frank, 2026-12-02; 12.9): each
# point is the next thousandth above the highest stranger chunk of that length against the
# installed voiceprint (the B58 reply-clip enrolment, source reply_clips), so that no LibriSpeech
# stranger chunk passes (scripts/calibrate_accept.py: 40 speakers, 240 s each through Opus,
# non-overlapping chunks). Tied to that voiceprint: a new enrolment needs a new calibration.
# Not monotonic: the measured maxima are not. (The first table, 2026-12-02 12.4, was the impostor
# p99 per length against each speaker's own print: (2, 0.925), (3, 0.934), (5, 0.937).)
ACCEPT = ((2.0, 0.955), (3.0, 0.957), (4.0, 0.961), (5.0, 0.954), (6.0, 0.943), (8.0, 0.945), (10.0, 0.943),
          (15.0, 0.933))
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
    "segment", "seconds", "score", "threshold", "passed"} (empty when unverified before scoring)."""

    text: str
    label: str
    checks: tuple[dict, ...]


class _NonFinite(Exception):
    pass


def label_transcript(audio: np.ndarray, segments: Sequence[Segment], words: str,
                     embed: Callable[[np.ndarray], np.ndarray], voiceprint: np.ndarray | None,
                     why_no_voiceprint: str | None, authenticated: bool = False) -> Labelled:
    """The transcript `words` with its speaker label. `voiceprint` None: unverified with
    `why_no_voiceprint`. Every reply is scored, on an `authenticated` call too (DECISION (Frank,
    2026-12-02, about 14:45 PT), design 12.7: he wants to know if someone else talks on the call).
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
        value = cosine(embed(chunk_audio(audio, spans)), voiceprint)
        if not np.isfinite(value):
            raise _NonFinite(f"non-finite score {value}")
        checks.append({"kind": kind, "seconds": round(seconds, 2), "score": round(value, 3),
                       "threshold": round(threshold, 3), "reject": REJECT, "passed": value >= threshold})
        return value

    if voiceprint is None:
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
# After that, windows of replies verified as Frank by their own scores (every check at ACCEPT)
# refine it, each checked against the fixed anchor.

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
POOL_MAX_WINDOWS = 200              # pool before enrolment, refinement windows after: newest kept (10 min)
REFINE_MIN_SCORE = 3.0              # seconds: a refinement window needs accept_for(this) against the anchor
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


VOICEPRINT_FILE_VERSION = 2
VOICEPRINT_FIELDS = ("version", "model", "revision", "enrolled", "windows")
ENROLLED_FIELDS = ("embedding", "anchor", "anchor_windows", "source", "enrolled_at", "speech_seconds", "windows",
                   "calls", "self_scores", "refined_windows", "refined_at")
WINDOW_FIELDS = ("call", "at", "embedding")
_HIDDEN = ("embedding", "anchor")   # never in info(): the status op shows the rest


def _valid_file(data) -> bool:
    if not isinstance(data, dict) or set(data) != set(VOICEPRINT_FIELDS) or data["version"] != VOICEPRINT_FILE_VERSION:
        return False
    if not isinstance(data["model"], str) or not isinstance(data["revision"], str):
        return False
    e = data["enrolled"]
    if e is not None:
        if (not isinstance(e, dict) or set(e) != set(ENROLLED_FIELDS) or not valid_embedding(e["embedding"])
                or not valid_embedding(e["anchor"]) or e["source"] not in SOURCES
                or not isinstance(e["anchor_windows"], int) or isinstance(e["anchor_windows"], bool)
                or e["anchor_windows"] < 1):
            return False
    windows = data["windows"]
    if not isinstance(windows, list) or len(windows) > POOL_MAX_WINDOWS:
        return False
    return all(isinstance(w, dict) and set(w) == set(WINDOW_FIELDS) and isinstance(w["call"], str)
               and valid_embedding(w["embedding"]) for w in windows)


V1_FIELDS = ("version", "model", "revision", "embedding", "enrolled_at", "speech_seconds", "windows", "self_scores")


def _valid_v1(data) -> bool:
    """A version 1 file (one enrol_voice voiceprint, commit bcc3fd8): the format before 12.6."""
    return (isinstance(data, dict) and set(data) == set(V1_FIELDS) and data["version"] == 1
            and valid_embedding(data["embedding"]) and isinstance(data["windows"], int)
            and not isinstance(data["windows"], bool) and data["windows"] >= 1)


def _from_v1(data: dict) -> dict:
    """Version 1 as version 2: its voiceprint is an enrol_voice one, its own anchor, unrefined."""
    return {"version": VOICEPRINT_FILE_VERSION, "model": data["model"], "revision": data["revision"],
            "enrolled": {"embedding": data["embedding"], "anchor": data["embedding"], "anchor_windows": data["windows"],
                         "source": SOURCE_ACTIVE, "enrolled_at": data["enrolled_at"],
                         "speech_seconds": data["speech_seconds"], "windows": data["windows"], "calls": 1,
                         "self_scores": data["self_scores"], "refined_windows": 0, "refined_at": None},
            "windows": []}


def _unit(values) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    return v / np.linalg.norm(v)


class VoiceprintStore:
    """The owner's voiceprint, SPEAK_VOICEPRINT_FILE on the speak_state volume, version 2:
    {"version", "model", "revision", "enrolled": null or {"embedding" (the voiceprint in use),
    "anchor" (the voiceprint as enrolled; refinement is checked against it), "anchor_windows",
    "source" (enrol_voice or passive), "enrolled_at", "speech_seconds", "windows", "calls",
    "self_scores", "refined_windows", "refined_at"}, "windows": [{"call", "at", "embedding"}]}.
    "windows" is the passive pool before enrolment and the refinement windows after; at most
    POOL_MAX_WINDOWS, the newest. Written with the missed-call store's atomic write. A missing
    file means not enrolled and an empty pool; an unreadable or malformed one stops the daemon,
    as the other state files do. A file made with another model or revision is not used: the
    daemon starts again from an empty pool (its embeddings mean nothing to this model) and the
    file is replaced at the next write."""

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
        empty = {"version": VOICEPRINT_FILE_VERSION, "model": model, "revision": revision, "enrolled": None,
                 "windows": []}
        if not os.path.exists(path):
            log.warning("voiceprint: %s does not exist; labels are unverified until the voiceprint is learned "
                        "from calls (or enrol_voice)", path)
            return cls(path, tz, model, revision, empty)
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if _valid_v1(data):
            data = _from_v1(data)
            log.warning("voiceprint: %s is version 1 (enrol_voice %s); read as version %d, the anchor is that "
                        "voiceprint; written as version %d at the next change", path, data["enrolled"]["enrolled_at"],
                        VOICEPRINT_FILE_VERSION, VOICEPRINT_FILE_VERSION)
        if not _valid_file(data):
            raise RuntimeError(f"voiceprint file {path!r} is not version {VOICEPRINT_FILE_VERSION} with fields "
                               f"{VOICEPRINT_FIELDS}, enrolled null or {ENROLLED_FIELDS}, and at most "
                               f"{POOL_MAX_WINDOWS} windows {WINDOW_FIELDS}, every embedding a finite, non-zero "
                               f"{EMBEDDING_DIM}-d vector")
        if (data["model"], data["revision"]) != (model, revision):
            kept = f"{path}.{data['revision']}.json"
            os.replace(path, kept)
            log.error("voiceprint: %s was made with %s@%s, not %s@%s; moved to %s (not deleted) and not used; "
                      "learning again from calls", path, data["model"], data["revision"], model, revision, kept)
            return cls(path, tz, model, revision, empty)
        e = data["enrolled"]
        if e is None:
            log.info("voiceprint: not enrolled yet, %d windows pooled from calls", len(data["windows"]))
        else:
            log.info("voiceprint: enrolled %s (%s, %ss of speech, %d calls), %d refinement windows",
                     e["enrolled_at"], e["source"], e["speech_seconds"], e["calls"], len(data["windows"]))
        return cls(path, tz, model, revision, data)

    def _bootstrap_progress(self) -> dict | None:
        if self._data["enrolled"] is not None:
            return None
        windows = self._data["windows"]
        if not windows:
            return {"pooled": 0, "kept": 0, "calls": 0, "seconds": 0.0, "needs": bootstrap([], np.zeros((0, EMBEDDING_DIM)))[1]["needs"]}
        _, progress = bootstrap([w["call"] for w in windows], np.stack([_unit(w["embedding"]) for w in windows]))
        return progress

    def current(self) -> tuple[np.ndarray | None, str | None]:
        """(voiceprint, None), or (None, why there is none yet)."""
        with self._lock:
            e = self._data["enrolled"]
            progress = self._progress
            if e is not None:
                return np.asarray(e["embedding"], dtype=np.float32), None
        return None, (f"no voiceprint enrolled yet; learning his voice from calls: {progress['seconds']:g}s "
                      f"of one voice from {progress['calls']} call(s) so far")

    def info(self) -> dict:
        """{"enrolled": the enrolled fields but the embeddings, or None; "windows": how many are
        pooled (before) or refine it (after); "learning": the bootstrap progress before, None after}."""
        with self._lock:
            e = self._data["enrolled"]
            return {"enrolled": None if e is None else {k: e[k] for k in ENROLLED_FIELDS if k not in _HIDDEN},
                    "windows": len(self._data["windows"]), "learning": self._progress}

    def save(self, e: Enrolment) -> dict:
        """Replace the voiceprint with `e` (enrol_voice, or a bootstrap): it is also the anchor,
        and the pool and refinement windows are emptied. Returns the enrolled fields but the
        embeddings."""
        with self._lock:
            data = self._enrolled(e)
            self._write(data)
            self._progress = None
            return {k: data["enrolled"][k] for k in ENROLLED_FIELDS if k not in _HIDDEN}

    def _enrolled(self, e: Enrolment) -> dict:
        embedding = [round(float(x), 7) for x in e.embedding]
        if not valid_embedding(embedding):
            raise ValueError(f"refusing to store a voiceprint that is not a finite, non-zero {EMBEDDING_DIM}-d vector")
        return {"version": VOICEPRINT_FILE_VERSION, "model": self.model, "revision": self.revision,
                "enrolled": {"embedding": embedding, "anchor": embedding, "anchor_windows": e.windows,
                             "source": e.source, "enrolled_at": self._now(), "speech_seconds": e.speech_seconds,
                             "windows": e.windows, "calls": e.calls, "self_scores": e.self_scores,
                             "refined_windows": 0, "refined_at": None},
                "windows": []}

    def _now(self) -> str:
        return datetime.datetime.now(self.tz).isoformat(timespec="seconds")

    def learn(self, call: str, verified: bool, windows: Callable[[], np.ndarray]) -> dict | None:
        """One reply on a call (docs/DESIGN_REMOTE_DAEMON.md 12.6). Not enrolled: its windows
        (`windows()`, reply_windows) join the pool under `call`, the oldest beyond
        POOL_MAX_WINDOWS leave, and the pool is tried (bootstrap); a promotion is saved as the
        voiceprint. Enrolled (by enrol_voice or a promotion; never replaced here): only a reply
        `verified` as the owner by its own scores (every check at ACCEPT) refines it, and only with its
        windows that reach accept_for(REFINE_MIN_SCORE) against the anchor; the voiceprint is
        the normalized anchor * anchor_windows plus the refinement windows. Returns what happened
        ({"action": "pooled" | "promoted" | "refined", ...}) or None when the reply was not used.
        Raises on a bad embedding or a failed write; the stored state is then unchanged. The
        embedding runs outside the lock; the state is read again under it."""
        with self._lock:
            if self._data["enrolled"] is not None and not verified:
                return None
        vectors = windows()
        if len(vectors) == 0:
            return None
        with self._lock:
            if self._data["enrolled"] is None:
                return self._pool(call, vectors)
            if not verified:        # enrolled meanwhile (enrol_voice): this reply was never checked against it
                return None
            return self._refine(call, vectors)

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
        data = self._enrolled(enrolment)
        self._write(data)
        self._progress = None
        stored = {k: data["enrolled"][k] for k in ENROLLED_FIELDS if k not in _HIDDEN}
        log.warning("voiceprint: learned from calls and enrolled: %s", stored)
        return {"action": "promoted", "added": len(vectors), **stored}

    def _refine(self, call: str, vectors: np.ndarray) -> dict | None:
        e = self._data["enrolled"]
        anchor = _unit(e["anchor"])
        threshold = accept_for(REFINE_MIN_SCORE)
        scores = vectors @ anchor
        good = vectors[scores >= threshold]
        if len(good) == 0:
            return None
        windows = (self._data["windows"] + self._new_windows(call, good))[-POOL_MAX_WINDOWS:]
        total = anchor * e["anchor_windows"] + np.sum([_unit(w["embedding"]) for w in windows], axis=0)
        embedding = [round(float(x), 7) for x in total / np.linalg.norm(total)]
        if not valid_embedding(embedding):
            raise ValueError(f"refusing to store a voiceprint that is not a finite, non-zero {EMBEDDING_DIM}-d vector")
        enrolled = {**e, "embedding": embedding, "refined_windows": len(windows), "refined_at": self._now()}
        self._write({**self._data, "enrolled": enrolled, "windows": windows})
        return {"action": "refined", "added": len(good), "offered": len(vectors), "refined_windows": len(windows),
                "drift": round(cosine(np.asarray(embedding), anchor), 4)}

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


class ReplyClips:
    """Every labelled reply's audio, kept for recalibrating ACCEPT on Frank's real call audio
    (DECISION (Frank, 2026-12-02), docs/DESIGN_REMOTE_DAEMON.md 12.8). One clip is the capture
    from the later of `skip_seconds` (the capture's pre-roll: an echo of the ear-open beep from
    his phone could sit in it) and the start of Whisper's first segment with words, to the end
    of its last, as 16 kHz mono 16-bit WAV. The capture holds only incoming call audio; ours is
    never mixed in. Beside it, <name>.json: the label, the checks with their scores and thresholds,
    the call, authenticated, verified, the words, and the segments in seconds from the clip's
    start. The clips and sidecars together stay under `max_bytes`: after each write the oldest
    pairs are removed. Not thread-safe by itself; the daemon calls it with the audio lock held."""

    def __init__(self, directory: str, max_bytes: int, tz: datetime.tzinfo,
                 index: list[tuple[str, int]]) -> None:
        self.directory = directory
        self.max_bytes = max_bytes
        self.tz = tz
        self._index = index                       # (name, bytes of the pair), oldest first
        self._seq = 0

    @classmethod
    def open(cls, directory: str, max_bytes: int, tz: datetime.tzinfo) -> "ReplyClips":
        if max_bytes < CLIP_MIN_MAX_BYTES:
            raise ValueError(f"the reply clip cap is {max_bytes} bytes; it must be at least {CLIP_MIN_MAX_BYTES}")
        os.makedirs(directory, exist_ok=True)
        for f in os.listdir(directory):
            if f.endswith(".tmp"):          # a write cut short by a crash
                os.unlink(os.path.join(directory, f))
        names = sorted({f[:-len(".wav")] for f in os.listdir(directory) if f.endswith(".wav")}
                       | {f[:-len(".json")] for f in os.listdir(directory) if f.endswith(".json")})
        store = cls(directory, max_bytes, tz, [(n, store_size(directory, n)) for n in names])
        store._prune()
        log.info("reply clips: %d in %s, %.1f MB of a %.0f MB cap", len(store._index), directory,
                 store.total_bytes() / 1e6, max_bytes / 1e6)
        return store

    def total_bytes(self) -> int:
        return sum(size for _name, size in self._index)

    def save(self, audio: np.ndarray, segments: Sequence[Segment], *, skip_seconds: float, call: str, label: str,
             authenticated: bool, verified: bool, checks: Sequence[dict], text: str,
             mood: dict | None = None) -> dict | None:
        """Keep one reply. None when Whisper found no words after `skip_seconds` (nothing to
        keep). `mood` (the input mood fields, design 13.3) is written into the sidecar as given.
        Raises on a clip bigger than the cap (nothing written), on a failed write (no
        partial pair left) and on a failed prune (the clip is kept and still counted)."""
        seconds = len(audio) / RATE
        spans = [(max(skip_seconds, s.start), min(seconds, s.end), s.text) for s in segments if s.text.strip()]
        spans = [(a, b, t) for a, b, t in spans if b > a]
        if not spans:
            return None
        start, end = min(a for a, _b, _t in spans), max(b for _a, b, _t in spans)
        clip = audio[int(start * RATE):int(end * RATE)]
        if len(clip) * 2 + 4096 > self.max_bytes:
            raise ValueError(f"a {len(clip) / RATE:.0f}s clip is bigger than the {self.max_bytes} byte cap; not kept")
        now = datetime.datetime.now(self.tz)
        self._seq += 1
        name = f"{now.astimezone(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}-{self._seq:04d}"   # UTC: sorts in time order
        sidecar = {"at": now.isoformat(timespec="milliseconds"), "call": call, "label": label,
                   "authenticated": authenticated, "verified": verified, "checks": list(checks),
                   "text": text, "seconds": round(len(clip) / RATE, 3), "rate": RATE,
                   "segments": [{"start": round(a - start, 3), "end": round(b - start, 3), "text": t}
                                for a, b, t in spans]}
        if mood is not None:
            sidecar.update(mood)
        pcm = (np.clip(clip, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        wav_path, json_path = self._paths(name)
        try:
            with wave.open(wav_path + ".tmp", "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(RATE)
                w.writeframes(pcm)
            with open(json_path + ".tmp", "w", encoding="utf-8") as f:
                json.dump(sidecar, f, ensure_ascii=False, allow_nan=False)
            os.replace(json_path + ".tmp", json_path)
            os.replace(wav_path + ".tmp", wav_path)
        except BaseException:
            for p in (wav_path, json_path, wav_path + ".tmp", json_path + ".tmp"):
                if os.path.exists(p):
                    os.unlink(p)
            raise
        self._index.append((name, store_size(self.directory, name)))
        pruned = self._prune()
        return {"clip": name, "seconds": sidecar["seconds"], "pruned": pruned,
                "clips": len(self._index), "mb": round(self.total_bytes() / 1e6, 1)}

    def _paths(self, name: str) -> tuple[str, str]:
        return os.path.join(self.directory, name + ".wav"), os.path.join(self.directory, name + ".json")

    def _prune(self) -> int:
        """Removes the oldest pairs until the total is at most max_bytes; how many were removed."""
        pruned = 0
        while self._index and self.total_bytes() > self.max_bytes:
            name = self._index[0][0]
            try:
                for p in self._paths(name):
                    if os.path.exists(p):
                        os.unlink(p)
            except OSError as e:     # what is left of the pair stays counted, so the cap is not lost
                self._index[0] = (name, store_size(self.directory, name))
                raise RuntimeError(f"removing the old clip {name} failed after {pruned} were removed: {e}") from e
            self._index.pop(0)
            pruned += 1
        return pruned


def store_size(directory: str, name: str) -> int:
    """Bytes of one clip's WAV and sidecar (either may be missing)."""
    return sum(os.path.getsize(p) for p in (os.path.join(directory, name + ext) for ext in (".wav", ".json"))
               if os.path.exists(p))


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
