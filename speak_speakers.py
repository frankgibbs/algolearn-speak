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

How: the voiceprint is the mean of the owner's enrolment windows that agree with each other (enrol_voice, one capture
of at least ENROL_MIN_SPEECH_SECONDS of his speech on a call), kept in SPEAK_VOICEPRINT_FILE on
the speak_state volume. A reply is split into chunks along Whisper's segments (segments join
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
# ACCEPT: the score a chunk needs to be the owner's. Each point is the 99th percentile of the
# impostor scores at that length (a false "Frank" at most ~1% per chunk): a false "Frank" lets
# another voice instruct, a false "not Frank" costs a confirmation.
ACCEPT = ((2.0, 0.925), (3.0, 0.934), (5.0, 0.937))
# Inside a chunk of several segments that passed, each segment is checked alone, so that a short
# sentence of another voice joined to the owner's never takes his label: a segment of at least
# SEGMENT_MIN_SECONDS against ACCEPT at its length (Frank or not Frank); a shorter one cannot be
# told apart at ~1% (12.4: 1.5 s is ~46% false "not Frank" at that rate) and is UNSURE.
SEGMENT_MIN_SECONDS = 2.0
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
VOICEPRINT_FILE_VERSION = 1
VOICEPRINT_FIELDS = ("version", "model", "revision", "embedding", "enrolled_at", "speech_seconds", "windows",
                     "self_scores")


@dataclasses.dataclass(frozen=True)
class Segment:
    """One Whisper segment: start and end in seconds from the start of the captured audio."""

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
                     why_no_voiceprint: str | None) -> Labelled:
    """The transcript `words` with its speaker label. `voiceprint` None: unverified with
    `why_no_voiceprint`. Every segment of a chunk whose score is under accept_for(its length)
    is "not Frank". A chunk that passes and is one segment is the owner's; in a chunk of
    several segments that passes, each segment is checked alone: at least SEGMENT_MIN_SECONDS
    and reaching accept_for(its length) is the owner's, under it "not Frank", shorter UNSURE.
    One label when every segment agrees (all UNSURE: unverified, too short), else mixed with
    a line per run ("Frank: ", "not Frank: ", "unverified: "). An embedding that raises or a score that is not finite makes the whole reply
    unverified, naming the error; the words are returned either way."""
    checks: list[dict] = []

    def plain(label: str) -> Labelled:
        return Labelled(f"{header(label)}\n{words}", label, tuple(checks))

    def check(kind: str, spans, seconds: float, threshold: float) -> bool:
        score = cosine(embed(chunk_audio(audio, spans)), voiceprint)
        if not np.isfinite(score):
            raise _NonFinite(f"non-finite score {score}")
        passed = score >= threshold
        checks.append({"kind": kind, "seconds": round(seconds, 2), "score": round(score, 3),
                       "threshold": round(threshold, 3), "passed": passed})
        return passed

    if voiceprint is None:
        return plain(unverified(why_no_voiceprint or "no voiceprint"))
    chunks = chunks_of(segments, len(audio) / RATE)
    speech = sum(c.seconds for c in chunks)
    if speech < MIN_VERIFY_SECONDS:
        return plain(unverified(f"too little speech to verify: {speech:.1f}s"))
    names: list[tuple[str, str]] = []           # (label, text) per segment
    try:
        for c in chunks:
            owner = check("chunk", c.spans, c.seconds, accept_for(c.seconds))
            for seg in c.segments:
                seconds = seg.end - seg.start
                if not owner:
                    name = OTHER
                elif len(c.segments) == 1:
                    name = OWNER
                elif seconds < SEGMENT_MIN_SECONDS:
                    name = UNSURE
                else:
                    own = check("segment", [(seg.start, seg.end)], seconds, accept_for(seconds))
                    name = OWNER if own else OTHER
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
            return plain(unverified(f"each sentence under {SEGMENT_MIN_SECONDS:g}s: too short to verify alone"))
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

@dataclasses.dataclass(frozen=True)
class Enrolment:
    embedding: np.ndarray
    speech_seconds: float
    windows: int
    self_scores: dict          # {"min", "median", "dropped"}: each window against the others


def enrol(audio: np.ndarray, segments: Sequence[Segment], embed: Callable[[np.ndarray], np.ndarray]) -> Enrolment:
    """The owner's voiceprint from one capture: the speech spans (Whisper's segments) joined,
    cut into ENROL_WINDOW_SECONDS windows (a last piece under half a window is dropped), each
    embedded. Each window is scored against the mean of the others (leave one out); a window
    under ENROL_WINDOW_MIN_SCORE is off the voice and dropped, and the voiceprint is the
    normalized mean of the windows kept. Raises ValueError, storing nothing, when there is less
    than ENROL_MIN_SPEECH_SECONDS of speech, more than ENROL_MAX_DROPPED of the windows were
    dropped (someone else spoke, or the line was bad), or fewer than ENROL_MIN_WINDOWS are
    left."""
    spans = [(max(0.0, s.start), min(len(audio) / RATE, s.end)) for s in segments if s.text.strip()]
    spans = [(a, b) for a, b in spans if b > a]
    speech = chunk_audio(audio, spans) if spans else np.zeros(0, dtype=np.float32)
    seconds = len(speech) / RATE
    if seconds < ENROL_MIN_SPEECH_SECONDS:
        raise ValueError(f"only {seconds:.1f}s of speech was captured; enrolment needs at least "
                         f"{ENROL_MIN_SPEECH_SECONDS:g}s. Nothing was stored; ask him to talk for longer and enrol again.")
    step = int(ENROL_WINDOW_SECONDS * RATE)
    windows = [speech[i:i + step] for i in range(0, len(speech), step)]
    if len(windows[-1]) < step // 2:
        windows.pop()
    vectors = np.stack([np.asarray(embed(w), dtype=np.float64) for w in windows])
    norms = np.linalg.norm(vectors, axis=1)
    if not np.all(np.isfinite(vectors)) or not np.all(norms > 0):
        raise ValueError("the speaker model returned a non-finite or zero embedding; nothing was stored")
    vectors = vectors / norms[:, None]
    total = vectors.sum(axis=0)
    loo = np.array([cosine(vectors[i], total - vectors[i]) for i in range(len(vectors))])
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


# ------------------------------------------------------------------ the store

def valid_embedding(values) -> bool:
    """A list of EMBEDDING_DIM finite numbers with a norm above zero."""
    if (not isinstance(values, list) or len(values) != EMBEDDING_DIM
            or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in values)):
        return False
    v = np.asarray(values, dtype=np.float64)
    return bool(np.all(np.isfinite(v)) and np.linalg.norm(v) > 0)


class VoiceprintStore:
    """The owner's voiceprint, SPEAK_VOICEPRINT_FILE on the speak_state volume. Persisted as
    JSON {"version", "model", "revision", "embedding": [floats], "enrolled_at" (local ISO),
    "speech_seconds", "windows", "self_scores"} with the missed-call store's atomic write. A
    missing file means not enrolled (the labels say so); an unreadable or malformed one stops
    the daemon, as the other state files do. A voiceprint made with another model or revision
    is kept but not used: the labels say it must be enrolled again."""

    def __init__(self, path: str, tz: datetime.tzinfo, model: str, revision: str, data: dict | None) -> None:
        self.path = path
        self.tz = tz
        self.model = model
        self.revision = revision
        self._data = data
        self._lock = threading.Lock()

    @classmethod
    def open(cls, path: str, tz: datetime.tzinfo, model: str, revision: str) -> "VoiceprintStore":
        directory = os.path.dirname(path) or "."
        if not os.path.isdir(directory):
            raise RuntimeError(f"SPEAK_VOICEPRINT_FILE {path!r}: directory {directory!r} does not exist")
        if not os.path.exists(path):
            log.warning("voiceprint: %s does not exist; every speaker label is unverified until enrol_voice", path)
            return cls(path, tz, model, revision, None)
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if (not isinstance(data, dict) or set(data) != set(VOICEPRINT_FIELDS)
                or data["version"] != VOICEPRINT_FILE_VERSION or not isinstance(data["embedding"], list)
                or not valid_embedding(data["embedding"])):
            raise RuntimeError(f"voiceprint file {path!r} is not version {VOICEPRINT_FILE_VERSION} "
                               f"with fields {VOICEPRINT_FIELDS} and a finite, non-zero {EMBEDDING_DIM}-d embedding")
        log.info("voiceprint: enrolled %s with %s@%s (%ss of speech)", data["enrolled_at"], data["model"],
                 data["revision"], data["speech_seconds"])
        return cls(path, tz, model, revision, data)

    def current(self) -> tuple[np.ndarray | None, str | None]:
        """(voiceprint, None), or (None, why there is none to use)."""
        with self._lock:
            data = self._data
        if data is None:
            return None, "no voiceprint enrolled; enrol_voice on a call with the owner"
        if (data["model"], data["revision"]) != (self.model, self.revision):
            return None, (f"the voiceprint was enrolled with {data['model']}@{data['revision']}, not "
                          f"{self.model}@{self.revision}; enrol_voice again")
        return np.asarray(data["embedding"], dtype=np.float32), None

    def info(self) -> dict | None:
        with self._lock:
            data = self._data
        return None if data is None else {k: data[k] for k in VOICEPRINT_FIELDS if k != "embedding"}

    def save(self, e: Enrolment) -> dict:
        """Replace the voiceprint (atomic write, then the swap). Returns the stored fields but the embedding."""
        data = {"version": VOICEPRINT_FILE_VERSION, "model": self.model, "revision": self.revision,
                "embedding": [round(float(x), 7) for x in e.embedding],
                "enrolled_at": datetime.datetime.now(self.tz).isoformat(timespec="seconds"),
                "speech_seconds": e.speech_seconds, "windows": e.windows, "self_scores": e.self_scores}
        if not valid_embedding(data["embedding"]):
            raise ValueError(f"refusing to store a voiceprint that is not a finite, non-zero {EMBEDDING_DIM}-d vector")
        with self._lock:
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
        return {k: data[k] for k in VOICEPRINT_FIELDS if k != "embedding"}
