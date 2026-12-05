"""The Telegram call itself: one private voice call from the algolearn.ai account
to the owner, driven by raw PCM (docs/DESIGN_TELEGRAM_CALL.md sections 2-4, 8).

`TelegramLink` owns the Telethon client, py-tgcalls and at most one call, on its
own asyncio loop in a background thread. Its public methods are synchronous and
thread-safe (the speak daemon calls them from its request threads).
Instantiated only by speak_telegram_daemon.py; the thin MCP client never imports
Telethon or ntgcalls.

Built around what the 2026-10-09 spike verified:
- The call opens on a real audio FILE of at least OPENER_MIN_SECONDS (shorter
  openers gave all-zero audio both ways), waits for it to finish plus 1 s,
  then switches to raw frames.
- A 10 ms pump sends a frame every 10 ms for the whole call (silence when idle)
  and never bursts after a stall (bursts played the next audio sped up).

Speech streams (owner decision 2026-10-16, docs/DESIGN_STREAMED_SPEECH.md):
`play_stream` queues each segment as its producer (Kokoro, on the calling
thread) yields it, so playback starts after the first segment. If the producer
falls behind, the pump sends silence until the next segment arrives and
records the gap as a `speak_underrun` event; it never bursts to catch up.
- py-tgcalls raises CallDeclined / CallBusy / TimedOutAnswer / CallDiscarded
  from play() when the call is not taken (read in pytgcalls
  methods/internal/handle_mtproto_updates.py and connect_call.py).

Every call has a generation number and, once over, an end reason: "remote"
(the owner hung up or the call dropped), "hung_up" (our hang_up), "failed" (an
error tore it down), "not_answered" or "busy". The daemon compares these with a session's
expected generation to decide whether a call it was using dropped (call back) or
was hung up on request.
"""

from __future__ import annotations

import asyncio
import collections
import dataclasses
import datetime
import logging
import os
import queue
import re
import socket
import tempfile
import threading
import time
import uuid
import wave
from collections.abc import Iterable
from typing import Callable

import ntgcalls
import numpy as np
from scipy.signal import resample_poly

from speak_protocol import (  # noqa: F401  (re-exported: the daemon and tests use tg.<name>)
    ALREADY_CONNECTED, ANSWERED, AUDIO_FAILED_PREFIX, BUSY, CONNECT_GRACE_SECONDS, CONNECTED, END_BUSY,
    END_FAILED, END_HUNG_UP, END_NOT_ANSWERED, END_REMOTE, HUNG_UP, HUNG_UP_DURING_GREETING, NO_ACTIVE_CALL,
    NONE, NOT_ANSWERED, OPENER_MIN_SECONDS, REDIAL_SETTLE_SECONDS, RING_TIMEOUT_SECONDS, RINGING, is_audio_failure,
)

log = logging.getLogger("speak.telegram")

CALL_RATE, CALL_CHANNELS = 48_000, 2
FRAME_BYTES = CALL_RATE // 100 * 2 * CALL_CHANNELS   # 10 ms of s16le stereo
VAD_RATE, VAD_BLOCK = 16_000, 512                    # Silero contract (32 ms)
NATIVE_BLOCK = VAD_BLOCK * CALL_RATE // VAD_RATE     # 1536 samples at 48 kHz
OPENER_TAIL_SECONDS = 1.0  # wait after the opener file before switching to raw frames
PUMP_MAX_LAG = 0.05        # behind by more than this -> reset the clock instead of bursting
PRE_ROLL_SECONDS = 0.5     # audio kept from just before speech starts
# Watching the owner's audio while Angie speaks or is held (docs/DESIGN_INTERRUPT.md
# section 4.4, Release 2). Only a short utterance after a pause is a command candidate.
WATCH_SILENCE_SECONDS = 0.4           # end of a command utterance (listen uses 2.0 s)
WATCH_LEADING_SILENCE_SECONDS = 0.8   # non-speech required before a candidate
WATCH_MIN_UTTERANCE_SECONDS = 0.3     # shorter is a click or a cough
WATCH_MAX_UTTERANCE_SECONDS = 2.0     # longer is conversation: dropped untranscribed
VAD_BLOCK_SECONDS = VAD_BLOCK / VAD_RATE   # 0.032
WATCH_POLL_SECONDS = 0.05             # how often the watch looks at the queue while nothing else runs
WATCH_DRAIN_GRACE_SECONDS = 30.0      # play_watched: the drain may run this long past the audio queued
HANG_UP_TIMEOUT = 8.0      # leave_call; with disconnect, stays inside compose's stop_grace_period
DISCONNECT_TIMEOUT = 5.0
# Telegram link recovery (owner decision 2026-12-01, after the link died at 11:14Z and stayed dead
# until a restart): once Telethon gives up on its own reconnects, the link reconnects the same
# client, retrying until it is back. The wait between attempts doubles from the first to the cap.
LINK_CONNECT_TIMEOUT = 120.0     # one reconnect attempt: Telethon's own 5 tries take up to ~55 s, then the init requests
LINK_RETRY_FIRST_DELAY = 5.0
LINK_RETRY_MAX_DELAY = 60.0
EVENT_BUFFER_SIZE = 500
STATS_FAST_INTERVAL = 1.0    # amplitude summaries: every second ...
STATS_FAST_SECONDS = 10.0    # ... for the first 10 s after the call is answered ...
STATS_SLOW_INTERVAL = 10.0   # ... then every 10 s
MAX_LAG_EVENTS = 20   # pump_stall events per call, so a stalled call cannot flood the buffer
STREAM_STEP_TIMEOUT = 5.0   # play_stream: one loop round-trip to open, queue into, or stop a stream

TIMEOUT = object()   # record(): nobody spoke within start_timeout_seconds; watch_for(): no command in time
# The model end of turn (docs/DESIGN_TURN_TAKING.md 4.1, 4.3, 7): call events.
END_OF_TURN_EVENT = "end_of_turn"                    # a silence reached the beat and the turn model scored it
TURN_CONTINUED_EVENT = "turn_continued"              # his speech resumed within the window after a turn end
TURN_RESUMED_EVENT = "turn_resumed"                  # an op took the continued turn: it hears the rest
CONTINUATION_DROPPED_EVENT = "continuation_dropped"  # it did not continue: the next op ran normally
# The two rules that end a turn (DECISION (Frank, 2026-12-05), docs/DESIGN_TURN_TAKING.md 4.3):
RULE_MODEL = "model"       # the turn model at the beat
RULE_SILENCE = "silence"   # the listen's silence_seconds of quiet
# resolve_continuation's op when the reply whose capture continued takes the rest itself (4.3, path A)
SAME_REPLY = "same_reply"
CLIENT_LEFT = object()   # watch_for(): the request's client went away during the hold


class CallEnded(RuntimeError):
    pass


class _Stream:
    """One streamed utterance (play_stream), touched on the loop thread only."""

    def __init__(self) -> None:
        self.t0 = time.monotonic()
        self.segments = 0
        self.audio_bytes = 0
        self.first_audio_ms: int | None = None   # stream start -> first segment queued
        self.audio_started = False   # the pump has sent the first segment's first frame
        self.gap_frames = 0          # silence frames sent since the queue ran dry mid-stream
        self.resume_segment = 0      # the segment queued into an empty buffer after audio started
        self.underruns = 0
        self.underrun_frames = 0


@dataclasses.dataclass(frozen=True)
class Classified:
    """What the daemon's classify made of one watch candidate."""
    phrase: str | None   # the command whose phrase the whole transcript matched exactly, else None
    text: str            # Whisper's transcript (in events only while debug is on)


@dataclasses.dataclass(frozen=True)
class Caller:
    """Who placed a call (owner decision 2026-11-02): every call comes from one Telegram
    account, so each call's events carry this as "caller" and its log lines name it, so a
    missed call says which session placed it."""
    persona: str      # the persona name the greeting was spoken as
    project: str      # the client's project (folder basename)
    session_id: str   # the client process's session id

    def fields(self) -> dict:
        return {"persona": self.persona, "project": self.project, "session_id": self.session_id}

    def __str__(self) -> str:
        return f"{self.persona} ({self.project}, session {self.session_id})"


@dataclasses.dataclass(frozen=True)
class PlayOutcome:
    """play_watched's result. `command` is None when everything played."""
    command: str | None
    played_bytes: int        # call PCM sent before the cut (all of it when completed)
    cut_tag: object | None   # tag of the segment that was playing at the cut; None when completed, or
                             # when the cut fell between segments (nothing queued was left unsent)
    seconds: float           # seconds of audio sent


@dataclasses.dataclass(frozen=True)
class _Hit:
    command: str
    utterance_end: float   # monotonic arrival time of the frame that ended the utterance


@dataclasses.dataclass(frozen=True)
class EndOfTurn:
    """The model end of turn (DECISION (Frank, 2026-12-05), docs/DESIGN_TURN_TAKING.md 4.1). Once
    a silence after speech reaches `beat_seconds`, `score` (Engines.turn_end: the capture so far,
    16 kHz float32, -> the probability that he has finished) is asked once for that silence; at or
    above `threshold` the capture ends there. Below it nothing changes: the VAD's silence still
    ends the turn. A turn end by either rule opens the net (4.3); `beep` at `beep_rate` is the
    ear-open beep it queues when his speech goes on (4.4)."""
    score: Callable[[np.ndarray], float]
    beat_seconds: float
    threshold: float
    beep: np.ndarray
    beep_rate: int


class _Continuation:
    """The net after a turn end, by either rule (DECISION (Frank, 2026-12-05),
    docs/DESIGN_TURN_TAKING.md 4.3): the ear stays open and the continuation-watch thread reads
    his frames until `deadline`. Speech starting in a frame that arrived by then continues the
    turn. `state` goes OPEN -> CONTINUED or CLOSED, under the link's _net_lock."""
    OPEN, CONTINUED, CLOSED = "open", "continued", "closed"

    def __init__(self, rule: str, t_end: float, window: float, pre_roll: tuple[tuple[float, bytes], ...],
                 beep_pcm: bytes, beep_ms: int) -> None:
        self.rule = rule            # RULE_MODEL or RULE_SILENCE
        self.t_end = t_end          # monotonic arrival time of the frame that ended the capture
        self.window = window        # the capture's silence_seconds (2.0 on a listen)
        self.deadline = t_end + window
        self.pre_roll = pre_roll    # the capture's last PRE_ROLL_SECONDS of frames
        self.beep_pcm = beep_pcm    # the ear-open beep, call PCM
        self.beep_ms = beep_ms
        self.state = self.OPEN
        self.chime_at: float | None = None      # when the captured chime was queued in the window (echo check)
        self.error: BaseException | None = None  # the watch failed: resolve_continuation raises it
        self.stop = threading.Event()   # another session's op: stop watching, his words are not its turn
        self.done = threading.Event()   # the watch has made its last VAD call and exited


class _VadFeed:
    """48 kHz stereo s16 call frames -> 32 ms 16 kHz blocks, each with the VAD's event.
    Shared by the listen capture and the watch (docs/DESIGN_INTERRUPT.md section 4.5)."""

    def __init__(self, vad: Callable) -> None:
        self.vad = vad
        self.native = np.zeros(0, dtype=np.float32)

    def blocks(self, raw: bytes):
        s16 = np.frombuffer(raw, dtype=np.int16).reshape(-1, CALL_CHANNELS).mean(axis=1)
        self.native = np.concatenate([self.native, (s16 / 32768.0).astype(np.float32)])
        while len(self.native) >= NATIVE_BLOCK:
            block = resample_poly(self.native[:NATIVE_BLOCK], VAD_RATE, CALL_RATE).astype(np.float32)
            self.native = self.native[NATIVE_BLOCK:]
            yield block, self.vad(block)


class _Watcher:
    """The owner's audio while Angie speaks or is held, cut into utterances by the VAD
    (end after WATCH_SILENCE_SECONDS of quiet). An utterance is a candidate only when at
    least WATCH_LEADING_SILENCE_SECONDS of non-speech came before it and it lasted from
    WATCH_MIN_UTTERANCE_SECONDS to WATCH_MAX_UTTERANCE_SECONDS; anything else is dropped
    untranscribed. Each candidate goes to `classify` (Whisper and the phrase match, in the
    daemon). Every utterance is recorded as a watch_candidate event; the transcript is in
    it only while debug is on (link.audio_stats). Runs on the request thread."""

    def __init__(self, link: "TelegramLink", classify: Callable[[np.ndarray], Classified],
                 accept: frozenset[str], mode: str) -> None:
        self.link = link
        self.classify = classify
        # The commands this state acts on (speak_protocol.ACCEPT_PLAYING / ACCEPT_HELD): hold or
        # interrupt while playing, resume or interrupt while held. Any other phrase is ignored.
        self.accept = accept
        self.mode = mode       # "playing" or "held", for the events
        self.feed = _VadFeed(link._vad_factory(WATCH_SILENCE_SECONDS))
        self.pre_roll: collections.deque[np.ndarray] = collections.deque(
            maxlen=int(PRE_ROLL_SECONDS * VAD_RATE / VAD_BLOCK))
        self.quiet_blocks = 0     # non-speech blocks since the last utterance ended (or the watch began)
        self.after_utterance = False   # an utterance has ended: its end already took WATCH_SILENCE_SECONDS
        self.speaking = False
        self.utterance: list[np.ndarray] = []
        self.utterance_blocks = 0
        self.too_long = False
        self.leading_s = 0.0

    def poll(self, timeout: float) -> _Hit | None:
        """Process the frames queued now, waiting up to `timeout` for the first one. Returns
        the first candidate that classify turned into a command, or None."""
        q = self.link._incoming
        try:
            item = q.get(timeout=timeout) if timeout > 0 else q.get_nowait()
        except queue.Empty:
            return None
        more = q.qsize()   # only what is queued now, so a steady stream cannot keep poll from returning
        while True:
            t, raw = item
            for block, event in self.feed.blocks(raw):
                hit = self._block(block, event, t)
                if hit is not None:
                    return hit
            if more <= 0:
                return None
            more -= 1
            try:
                item = q.get_nowait()
            except queue.Empty:
                return None

    def _block(self, block: np.ndarray, event: dict | None, t: float) -> _Hit | None:
        if not self.speaking:
            if event and "start" in event:
                self.speaking = True
                self.leading_s = self.quiet_blocks * VAD_BLOCK_SECONDS + (
                    WATCH_SILENCE_SECONDS if self.after_utterance else 0.0)
                self.utterance = [*self.pre_roll, block]
                self.utterance_blocks = 1
                self.too_long = False
                self.pre_roll.clear()
            else:
                self.quiet_blocks += 1
                self.pre_roll.append(block)
            return None
        self.utterance_blocks += 1
        if not self.too_long:
            self.utterance.append(block)
            if self.utterance_blocks * VAD_BLOCK_SECONDS > WATCH_MAX_UTTERANCE_SECONDS + WATCH_SILENCE_SECONDS:
                self.too_long = True   # conversation: stop keeping it, it will not be transcribed
                self.utterance = []
        if event and "end" in event:
            self.speaking = False
            self.quiet_blocks = 0
            self.after_utterance = True
            return self._candidate(t)
        return None

    def _candidate(self, t_end: float) -> _Hit | None:
        length = self.utterance_blocks * VAD_BLOCK_SECONDS - WATCH_SILENCE_SECONDS
        fields = {"mode": self.mode, "length_ms": round(length * 1000),
                  "leading_silence_ms": round(self.leading_s * 1000)}
        if self.leading_s < WATCH_LEADING_SILENCE_SECONDS:
            reason = "no_leading_pause"
        elif length < WATCH_MIN_UTTERANCE_SECONDS:
            reason = "too_short"
        elif self.too_long or length > WATCH_MAX_UTTERANCE_SECONDS:
            reason = "too_long"
        else:
            reason = None
        if reason is not None:
            self.utterance = []
            self.link._event("watch_candidate", result="dropped", reason=reason, **fields)
            return None
        audio = np.concatenate(self.utterance)
        self.utterance = []
        t0 = time.monotonic()
        c = self.classify(audio)
        acted = c.phrase is not None and c.phrase in self.accept
        fields.update(result="transcribed", transcribe_ms=round((time.monotonic() - t0) * 1000),
                      matched=c.phrase, acted=acted)
        if self.link.audio_stats:   # privacy: the transcript only while debug is on (design 4.7)
            fields["text"] = c.text
        self.link._event("watch_candidate", **fields)
        return _Hit(c.phrase, t_end) if acted else None


def describe(error: BaseException) -> str:
    """`Type: message`, or just `Type` when the message is empty (ntgcalls.TelegramServerError has none)."""
    return f"{type(error).__name__}: {error}" if str(error) else type(error).__name__


class CallEventLog:
    """Thread-safe in-memory ring buffer of structured call events (newest last).

    Every event also goes to the daemon log at INFO, so the container log carries the
    same record. Fields: ts (local ISO), call_id, event, plus event-specific extras."""

    def __init__(self, size: int = EVENT_BUFFER_SIZE) -> None:
        self._events: collections.deque[dict] = collections.deque(maxlen=size)
        self._lock = threading.Lock()

    def record(self, call_id: str | None, event: str, **fields) -> dict:
        entry = {"ts": datetime.datetime.now().isoformat(timespec="milliseconds"), "call_id": call_id,
                 "event": event, **fields}
        with self._lock:
            self._events.append(entry)
        log.info("call-event %s", entry)
        return entry

    def recent(self, n: int) -> list[dict]:
        with self._lock:
            return list(self._events)[-n:]


def dbfs(level: float) -> float | None:
    """int16 amplitude -> dB relative to full scale; None for exact silence."""
    return round(20 * np.log10(level / 32768.0), 1) if level > 0 else None


class AudioStats:
    """Peak / RMS / frame counts over a window of s16le frames. add() runs every 10 ms, so it only
    views the existing bytes (np.frombuffer) and makes one small float temporary."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.frames = self.zero_frames = 0
        self.peak = 0
        self._sumsq = 0.0
        self._samples = 0

    def add(self, data: bytes) -> None:
        a = np.frombuffer(data, dtype=np.int16, count=len(data) // 2)
        self.frames += 1
        if a.size == 0:
            self.zero_frames += 1
            return
        hi, lo = int(a.max()), int(a.min())
        peak = max(hi, -lo)
        if peak == 0:
            self.zero_frames += 1
            return
        self.peak = max(self.peak, peak)
        f = a.astype(np.float32)
        self._sumsq += float(np.dot(f, f))
        self._samples += a.size

    @property
    def rms(self) -> float:
        # Zero frames contribute samples of 0 to the mean, so count them in the denominator.
        n = self._samples + (self.zero_frames * (FRAME_BYTES // 2))
        return float(np.sqrt(self._sumsq / n)) if n else 0.0

    def fields(self, prefix: str = "") -> dict:
        rms = self.rms
        return {f"{prefix}frames": self.frames, f"{prefix}zero_frames": self.zero_frames,
                f"{prefix}peak": self.peak, f"{prefix}peak_dbfs": dbfs(self.peak),
                f"{prefix}rms": round(rms, 1), f"{prefix}rms_dbfs": dbfs(rms)}


def wav_stats(path: str) -> dict:
    """Peak / RMS of a 16-bit WAV file (the opener), over the whole file."""
    with wave.open(path, "rb") as w:
        data = w.readframes(w.getnframes())
    a = np.frombuffer(data, dtype=np.int16).astype(np.float32)
    peak = int(np.abs(a).max()) if a.size else 0
    rms = float(np.sqrt(np.mean(a * a))) if a.size else 0.0
    return {"peak": peak, "peak_dbfs": dbfs(peak), "rms": round(rms, 1), "rms_dbfs": dbfs(rms)}


def to_call_pcm(audio: np.ndarray, rate: int) -> bytes:
    """Mono float PCM at `rate` -> 48 kHz stereo s16le bytes."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    up = resample_poly(audio, CALL_RATE, rate) if rate != CALL_RATE else audio
    s16 = (np.clip(up, -1.0, 1.0) * 32767).astype(np.int16)
    return np.repeat(s16, CALL_CHANNELS).tobytes()


def write_opener(path: str, audio: np.ndarray, rate: int) -> float:
    """The greeting as a 48 kHz mono WAV. Returns its length. Raises ValueError if it is shorter than
    OPENER_MIN_SECONDS: a short opener gives a dead call, and padding it would leave dead air after the
    greeting's question. The daemon's call op rejects short greetings before dialing, so this is a backstop."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    up = resample_poly(audio, CALL_RATE, rate) if rate != CALL_RATE else audio
    s16 = (np.clip(up, -1.0, 1.0) * 32767).astype(np.int16)
    if len(s16) < int(OPENER_MIN_SECONDS * CALL_RATE):
        raise ValueError(f"greeting is {len(s16) / CALL_RATE:.1f}s; the call opener must be at least {OPENER_MIN_SECONDS:g}s")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(CALL_RATE)
        w.writeframes(s16.tobytes())
    return len(s16) / CALL_RATE


_silero_model = None


def preload_silero_vad() -> None:
    """Load the Silero model (and torch) now. Run at link start so no load blocks the loop mid-call."""
    global _silero_model
    from silero_vad import load_silero_vad

    if _silero_model is None:
        _silero_model = load_silero_vad()


class _ProbeModel:
    """The shared Silero model as one VADIterator sees it, keeping the speech probability of the
    block it scored last (VADIterator computes it in __call__ and does not expose it; the tail
    diagnostic, docs/DESIGN_TURN_TAKING.md 4.5, records it per block). One per iterator; the
    model's state calls pass through."""

    def __init__(self, model) -> None:
        self._model = model
        self.last: float | None = None

    def __call__(self, x, sr):
        out = self._model(x, sr)
        self.last = float(out.item())
        return out

    def reset_states(self, *args, **kwargs):
        return self._model.reset_states(*args, **kwargs)


class _SileroVad:
    """One VADIterator: called per 32 ms block, it returns Silero's start/end event or None."""

    def __init__(self, it, probe: _ProbeModel | None = None) -> None:
        self._it = it
        self._probe = probe

    def __call__(self, block: np.ndarray):
        import torch

        return self._it(torch.from_numpy(block.copy()), return_seconds=False)

    def prob(self) -> float:
        """The speech probability of the block it was last called with."""
        if self._probe is None or self._probe.last is None:
            raise RuntimeError("no speech probability: the VAD has not scored a block through its probe")
        return self._probe.last

    def silence(self) -> tuple[int, int] | None:
        """The silence after speech that the end event counts (VADIterator.temp_end): (the
        sample it began at, its samples so far), samples counted from the first block fed.
        None outside one. A block at or above the threshold ends it (the sample resets)."""
        it = self._it
        if not it.triggered or not it.temp_end:
            return None
        return int(it.temp_end), int(it.current_sample - it.temp_end)


VAD_THRESHOLD = 0.5                       # Silero speech: a block at or above it starts speech, resets a silence
VAD_END_THRESHOLD = VAD_THRESHOLD - 0.15  # VADIterator's own: under it a block starts or continues the silence


def silero_vad_factory(silence_seconds: float) -> _SileroVad:
    """A Silero VADIterator (threshold VAD_THRESHOLD, 16 kHz; model from preload_silero_vad)."""
    from silero_vad import VADIterator

    if _silero_model is None:
        raise RuntimeError("Silero model not loaded: preload_silero_vad() runs in TelegramLink.start()")
    probe = _ProbeModel(_silero_model)
    return _SileroVad(VADIterator(probe, threshold=VAD_THRESHOLD, sampling_rate=VAD_RATE,
                                  min_silence_duration_ms=int(silence_seconds * 1000), speech_pad_ms=300), probe)


# ------------------------------------------------------------------ voice pulse (case lights)
#
# proxmox01's case lights pulse with the persona's voice (lan/gpu/case-fan-loop/DESIGN-voice-pulse.md).
# The link sends one UDP datagram per 30 ms of persona speech to the receiver there:
#   pulse2 <utterance id> <seq> <RRGGBB> <RMS dBFS, one decimal, or -inf>
#   pulse2 <utterance id> <seq> <RRGGBB> end
# RRGGBB is the speaking persona's pulse_colour (DECISION Frank, 2026-11-18), taken when the
# utterance begins; the receiver pulses that one colour, brightness riding the level.
# Each utterance's id is its wall-clock start in ms, kept strictly above the previous id of this run,
# so ids rise across utterances and restarts and stay near the current time (never far behind a
# datagram sent by hand). The receiver's idle reset covers a wall clock stepped back.
# Only speech pulses: speak/converse streams, the call greeting and the spoken part of the
# session-switch announcement. Cues, the chime and the owner's voice never do. The lights are
# decoration: a failed send never touches the call (DECISION PM 2026-11-18, design 2.6).

PULSE_WINDOW_FRAMES = 3                         # 30 ms of call audio per level
PULSE_WINDOW_SECONDS = PULSE_WINDOW_FRAMES / 100
PULSE_COLOUR_RE = re.compile(r"[0-9A-F]{6}")


def check_pulse_colour(colour) -> str:
    """The colour a pulsed utterance carries: six upper-case hex digits (the persona store's
    form). Raises ValueError, before anything is queued on the call."""
    if not isinstance(colour, str) or not PULSE_COLOUR_RE.fullmatch(colour):
        raise ValueError(f"pulse colour {colour!r} is not six upper-case hex digits RRGGBB")
    return colour


def pulse_level(pcm: np.ndarray) -> float:
    """RMS of int16 (or float in [-1, 1]) samples in dB relative to full scale; -inf for exact silence."""
    a = np.asarray(pcm)
    if a.size == 0:
        raise ValueError("pulse_level of no samples")
    f = a.astype(np.float64)
    if np.issubdtype(a.dtype, np.integer):
        f /= 32768.0
    ms = float(np.dot(f, f)) / f.size
    return float(10.0 * np.log10(ms)) if ms > 0 else float("-inf")


def pulse_envelope(audio: np.ndarray, rate: int) -> list[float]:
    """Levels of mono float audio in consecutive 30 ms windows (the last, shorter one included):
    the greeting's envelope, which is played as a file before the pump runs."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    step = round(rate * PULSE_WINDOW_SECONDS)
    return [pulse_level(audio[i:i + step]) for i in range(0, len(audio), step)]


def pulse_datagram(utterance: int, seq: int, colour: str, level: float | None) -> bytes:
    """One datagram; level None is the utterance's end."""
    if level is None:
        body = "end"
    elif level == float("-inf"):
        body = "-inf"
    else:
        body = f"{level:.1f}"
    return f"pulse2 {utterance} {seq} {colour} {body}".encode("ascii")


def parse_pulse_target(value: str) -> tuple[str, int]:
    """SPEAK_PULSE_TARGET "host:port" -> (host, port). Raises RuntimeError when it is not that."""
    host, sep, port = value.rpartition(":")
    if not sep or not host or not port.isdigit() or not 1 <= int(port) <= 65535:
        raise RuntimeError(f"SPEAK_PULSE_TARGET={value!r} is not host:port")
    return host, int(port)


class PulseSender:
    """An unconnected, non-blocking UDP socket aimed at the case-light receiver. The host name is
    resolved once, here (a failure stops the daemon at start). send() raises OSError on a failed send."""

    def __init__(self, host: str, port: int) -> None:
        infos = socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_DGRAM)
        if not infos:
            raise RuntimeError(f"SPEAK_PULSE_TARGET: {host} has no IPv4 address")
        self.address = infos[0][4]
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setblocking(False)

    def send(self, payload: bytes) -> None:
        self._sock.sendto(payload, self.address)

    def close(self) -> None:
        self._sock.close()


class _PulseUtterance:
    """One pulsed utterance (loop thread only). `skip_bytes` of queued audio at its front are not
    speech (the session-switch cue); frames count once the first speech frame is sent, and from then
    on the silence of gaps and pauses counts too, so the lights dip between words."""

    def __init__(self, utterance: int, colour: str, skip_bytes: int) -> None:
        self.id = utterance
        self.colour = colour
        self.seq = 0
        self.skip_bytes = skip_bytes
        self.started = False
        self.window: list[bytes] = []


class TelegramLink:
    """See the module docstring. `client_factory()` returns a Telethon client and
    `calls_factory(client)` a PyTgCalls; both are injected so tests never touch Telegram."""

    def __init__(
        self,
        target: str,
        client_factory: Callable,
        calls_factory: Callable,
        vad_factory: Callable = silero_vad_factory,
        vad_preload: Callable = preload_silero_vad,
        *,
        pulse,
    ) -> None:
        self.target = target
        self._pulse = pulse   # PulseSender (or a test fake with send(bytes)): the case-light datagrams
        self._client_factory = client_factory
        self._calls_factory = calls_factory
        self._vad_factory = vad_factory
        self._vad_preload = vad_preload
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="telegram-loop", daemon=True)
        self._client = None
        self._calls = None
        self._user_id: int | None = None
        self._state = NONE
        self._generation = 0
        self._discard_claimed = 0           # generation whose phone.discardCall is sent or owned by leave_call
        self._end_reason: str | None = None
        self._ended = threading.Event()     # set when the current call ends (read from VAD threads too)
        self._ended_at: float | None = None # monotonic time the last call ended (REDIAL_SETTLE_SECONDS)
        self._outgoing = bytearray()
        self._drained: asyncio.Event | None = None
        self._pump_task: asyncio.Task | None = None
        self._ring_task: asyncio.Task | None = None
        self._incoming: queue.Queue[tuple[float, bytes]] = queue.Queue()   # (monotonic arrival, frame)
        self._listening = False
        self._watching = False   # play_watched / watch_for: the owner's frames are queued during playback too
        # The net after every turn end (docs/DESIGN_TURN_TAKING.md 4.3): a turn capture ended by
        # either rule leaves the ear open (_listening stays set) while the continuation-watch thread
        # reads the frames; they stop queueing at _listen_until. A continued turn's frames wait in
        # _carried for record(resume=True). _net_lock orders the watch, the chime, resolve_continuation
        # and the call's end; nothing blocks while holding it (loop work is only scheduled under it).
        self._net_lock = threading.Lock()
        self._continuation: _Continuation | None = None
        self._carried: list[tuple[float, bytes]] | None = None
        self._listen_until: float | None = None
        # The VAD's speech probability per VAD_BLOCK of the audio the last record() returned (the
        # tail diagnostic, docs/DESIGN_TURN_TAKING.md 4.5); None before one returned audio.
        self._capture_vad: np.ndarray | None = None
        self.events = CallEventLog()
        self._incoming_seen = False
        self._call_id: str | None = None
        self._call_t0 = 0.0
        self._caller: Caller | None = None   # who placed the current/last call; set with _call_id
        self._accepted = False   # Telegram confirmed the callee accepted this call (see _start)
        # Amplitude diagnostics (all touched on the loop thread only). Frames are always counted;
        # the events are recorded only while debug is on (set_debug sets audio_stats), so they can't
        # crowd a long call's own events out of the ring (owner decision 2026-10-12: reactive debugging).
        self.audio_stats = False
        self._phase = "opener"                # "opener" until the switch to raw frames, then "raw"
        self._in_stats = AudioStats()         # every incoming frame, listening or not
        self._out_stats = AudioStats()        # every frame the pump sends
        self._out_audio_stats = AudioStats()  # only the pump frames carrying queued audio
        self._out_silence_frames = 0
        self._opener_out_stats = AudioStats() # outgoing frames py-tgcalls reports during the opener file
        self._stats_task: asyncio.Task | None = None
        self._stats_t = 0.0
        # Pump timing per playback (loop thread only): the largest lag behind the 10 ms schedule
        # and the number of stalls over PUMP_MAX_LAG since the last play/play_stream began.
        self._lag_max = 0.0
        self._lag_stalls = 0
        self._stream: _Stream | None = None
        # Voice pulse (loop thread only): the utterance being pulsed, the last utterance id given out
        # (this run), the greeting's envelope task and this call's failed sends.
        self._pulse_utt: _PulseUtterance | None = None
        self._pulse_last_id = 0
        self._pulse_task: asyncio.Task | None = None
        self._pulse_failures = 0
        # Telegram link supervision (loop thread only): the task watching Telethon's `disconnected`,
        # and while the link is down, why it went down and since when (monotonic).
        self._link_task: asyncio.Task | None = None
        self._link_down: str | None = None
        self._link_down_at = 0.0
        self._link_disconnect: asyncio.Future | None = None   # the supervisor's client.disconnect()
        self._stopping = False   # set by _disconnect: supervision is cancelled on purpose

    def _event(self, event: str, **fields) -> None:
        """Record a call event for the current call (elapsed seconds since it was requested)."""
        if self._call_id is not None:
            fields["elapsed_s"] = round(time.monotonic() - self._call_t0, 3)
            fields["caller"] = self._caller.fields()   # set with _call_id, never without it
        self.events.record(self._call_id, event, **fields)

    def record_event(self, event: str, **fields) -> None:
        """A call event recorded by the daemon's tool logic (e.g. hold_expire_hangup_failed)."""
        self._event(event, **fields)

    def record_unbound_event(self, event: str, **fields) -> None:
        """An event recorded by the daemon's tool logic that belongs to no call (call_refused:
        nothing was dialed), so it carries no call_id and no elapsed_s, never the last call's."""
        self.events.record(None, event, **fields)

    # ------------------------------------------------------------ lifecycle

    def start(self) -> None:
        try:
            self._vad_preload()   # a load failure fails start; never load a model during a call
            self._thread.start()
            self._run(self._start(), 60.0, "connecting to Telegram")
        except BaseException:
            self._close_loop()
            raise
        log.info("telegram link ready (target %s, user id %s)", self.target, self._user_id)

    async def _start(self) -> None:
        from pytgcalls.types import ChatUpdate, Device, Direction, StreamFrames

        self._drained = asyncio.Event()
        self._client = self._client_factory()
        self._calls = self._calls_factory(self._client)

        @self._calls.on_update()
        async def on_update(_, update):
            if isinstance(update, StreamFrames):
                if update.chat_id == self._user_id and update.direction & Direction.INCOMING \
                        and update.device & Device.MICROPHONE:
                    if self._state == CONNECTED:
                        for f in update.frames:
                            self._in_stats.add(f.frame)
                    now = time.monotonic()
                    until = self._listen_until   # an open continuation's bound (design 4.3)
                    if self._watching or (self._listening and (until is None or now <= until)):
                        if not self._incoming_seen:
                            self._incoming_seen = True
                            self._event("first_incoming_frame", during="listen" if self._listening else "watch")
                        for f in update.frames:
                            self._incoming.put((now, f.frame))
                elif update.chat_id == self._user_id and update.direction & Direction.OUTGOING \
                        and update.device & Device.MICROPHONE and self._state == CONNECTED and self._phase == "opener":
                    # Probe: does ntgcalls report the frames of the opener FILE? (audio_opener_out says.)
                    for f in update.frames:
                        self._opener_out_stats.add(f.frame)
            elif isinstance(update, ChatUpdate) and update.chat_id == self._user_id:
                self._event("chat_update", status=str(update.status))
                if update.status & (ChatUpdate.Status.DISCARDED_CALL | ChatUpdate.Status.LEFT_CALL | ChatUpdate.Status.BUSY_CALL):
                    if self._state == NONE:
                        return   # a late update for a call already torn down; never end the next one
                    log.info("call ended by the other side (%s)", update.status)
                    self._end_call(END_REMOTE)

        # RawCallUpdate (the callee accepting) is consumed inside py-tgcalls and never reaches
        # on_update, so observe it by wrapping the handler py-tgcalls registers in start().
        # Private API: fail at startup if it is not there.
        from pytgcalls.types import RawCallUpdate
        mtproto_handler = self._calls._handle_mtproto_updates

        async def observe_mtproto(update):
            if isinstance(update, RawCallUpdate) and update.chat_id == self._user_id \
                    and update.status & RawCallUpdate.Type.UPDATED_CALL and self._state != NONE:
                self._accepted = True
                self._event("accepted", status=str(update.status))
            await mtproto_handler(update)

        self._calls._handle_mtproto_updates = observe_mtproto

        # Every ntgcalls ConnectionState change is logged. py-tgcalls 3.0.0's own handler for a
        # connected call that drops calls self._app.discard_call(chat_id) without its required
        # is_missed argument (handle_connection_changed.py:28 vs telethon_client.py:837); the
        # TypeError dies unseen in run_coroutine_threadsafe (start.py), so Telegram never gets
        # phone.discardCall, the iPhone's VoIP session stays half-open and later calls get dead
        # air (calls 14da950c, 114c7fc6, e118cd17, 7145db87 on 2026-11-02). That drop branch is
        # handled here instead: end the call, discard it, clear py-tgcalls' per-chat state.
        # Private API, looked up now so a py-tgcalls upgrade that moves it fails at startup.
        from ntgcalls import ConnectionState
        connection_handler = self._calls._handle_connection_changed
        wait_connect = self._calls._wait_connect
        clear_cache = self._calls._clear_cache
        self._get_input_call = self._calls._app.get_input_call
        self._discard_call = self._calls._app.discard_call

        async def observe_connection(chat_id, net_state):
            # py-tgcalls runs this through run_coroutine_threadsafe and never reads the result:
            # anything raised here would vanish like the library's own TypeError, so log it.
            try:
                await handle_connection(chat_id, net_state)
            except asyncio.CancelledError:
                raise
            except BaseException as e:
                log.exception("ntgcalls connection-change handling failed for chat %s: %s", chat_id, describe(e))
                self._event("connection_handler_failed", chat_id=chat_id, error=describe(e))

        async def handle_connection(chat_id, net_state):
            state = net_state.state
            fields = {"chat_id": chat_id, "connection": state.name, "kind": str(net_state.kind),
                      "call_state": self._state}
            log.info("ntgcalls connection state for chat %s: %s (call %s)", chat_id, state.name, self._state)
            if chat_id != self._user_id or state in (ConnectionState.CONNECTING, ConnectionState.CONNECTED) \
                    or chat_id in wait_connect:
                self._event("connection_state", **fields)
                await connection_handler(chat_id, net_state)
                return
            if self._state == RINGING:
                # A late drop of the previous call's connection while the next one rings, before
                # py-tgcalls registers it in _wait_connect: that call's discard was already
                # settled, and this one must not be discarded. (Once registered, the library's
                # own branch above handles it, as it always has.)
                self._event("connection_state", ignored="a new call is ringing", **fields)
                return
            self._event("connection_state", library_drop=True, **fields)
            if self._state == CONNECTED:
                log.warning("call %d for %s: ntgcalls dropped the connection (%s)",
                            self._generation, self._caller, state.name)
                self._end_call(END_REMOTE)
            if self._claim_discard():
                await self._send_discard(f"ntgcalls connection {state.name}")
            clear_cache(chat_id)

        self._calls._handle_connection_changed = observe_connection

        await self._connect_client()
        await self._calls.start()
        self._user_id = (await self._client.get_entity(self.target)).id
        self._link_task = asyncio.get_running_loop().create_task(self._supervise_link(), name="telegram-link")
        self._link_task.add_done_callback(self._link_task_done)

    async def _connect_client(self) -> None:
        # connect() + is_user_authorized(), not start(): start() would prompt on stdin for a
        # phone number if the session were revoked, which under a restart policy loops forever.
        await self._client.connect()
        if not await self._client.is_user_authorized():
            raise RuntimeError("TELEGRAM_SESSION is not authorized (revoked or expired); create a new session for the algolearn.ai account")

    # ------------------------------------------------------------ link supervision

    async def _supervise_link(self) -> None:
        """Telethon reconnects a dropped connection itself, `connection_retries` (5) times; when
        those fail it disconnects for good and resolves `client.disconnected`
        (telethon/network/mtprotosender.py `_reconnect` -> `_disconnect(error=...)`), and nothing
        reconnects it: py-tgcalls then raises MTProtoClientNotConnected on every call (2026-12-01).
        This watches that future and reconnects the same client until it is back. stop() cancels
        it before its own disconnect, so a deliberate disconnect is never treated as a loss.
        (Telethon's own _switch_dc also disconnects and reconnects; it runs only on a login-time
        migrate error, which this daemon's authorized session does not hit.)"""
        while True:
            try:
                await self._client.disconnected   # a fresh future after each successful connect()
                updates_error = getattr(self._client, "_updates_error", None)   # set by the update loop's disconnect
                reason = describe(updates_error) if updates_error else "Telethon disconnected from Telegram"
            except asyncio.CancelledError:
                if self._own_cancel():
                    raise
                reason = "Telethon cancelled the connection"
            except BaseException as e:
                reason = describe(e)
            self._link_down, self._link_down_at = reason, time.monotonic()
            log.error("telegram link DOWN: %s; reconnecting until it is back (call state %s)", reason, self._state)
            self.record_unbound_event("telegram_link_down", reason=reason, call_state=self._state)
            await self._reconnect_link()

    @staticmethod
    def _own_cancel() -> bool:
        """True when the running task itself was cancelled (stop()); False for a CancelledError
        leaking out of Telethon, which cancels pending requests when it disconnects
        (mtprotosender.py _disconnect) and must count as a failed attempt, not end supervision."""
        return asyncio.current_task().cancelling() > 0

    async def _reconnect_link(self) -> None:
        attempt = 0
        delay = LINK_RETRY_FIRST_DELAY
        while True:
            attempt += 1
            log.warning("telegram link DOWN: reconnect attempt %d (down %.0fs: %s)",
                        attempt, time.monotonic() - self._link_down_at, self._link_down)
            try:
                # disconnect() first: it cancels the dead client's update and keepalive loops,
                # so connect() starts exactly one of each (telegrambaseclient.py _disconnect).
                # It runs as a shielded task, kept so stop() can wait for it instead of racing it.
                self._link_disconnect = asyncio.ensure_future(self._client.disconnect())
                await self._link_disconnect
                await asyncio.wait_for(self._connect_client(), LINK_CONNECT_TIMEOUT)
            except asyncio.CancelledError as e:
                if self._own_cancel():
                    raise
                error = e
            except BaseException as e:
                error = e
            else:
                down_s = round(time.monotonic() - self._link_down_at, 1)
                self._link_down = None
                log.info("telegram link ready (target %s, user id %s; reconnected on attempt %d after %.0fs down)",
                         self.target, self._user_id, attempt, down_s)
                self.record_unbound_event("telegram_link_ready", attempt=attempt, down_s=down_s)
                return
            log.error("telegram link DOWN: reconnect attempt %d failed: %s; next attempt in %.0fs",
                      attempt, describe(error), delay)
            self.record_unbound_event("telegram_link_retry_failed", attempt=attempt, error=describe(error),
                                      retry_in_s=delay)
            await asyncio.sleep(delay)
            delay = min(delay * 2, LINK_RETRY_MAX_DELAY)

    def _link_task_done(self, task: asyncio.Task) -> None:
        if task.cancelled() and self._stopping:
            return
        error = None if task.cancelled() else task.exception()
        log.error("telegram link supervision STOPPED: %s; a lost link will not be reconnected",
                  describe(error) if error else "cancelled" if task.cancelled() else "it returned")

    def stop(self) -> None:
        """Hang up (or abandon a ringing call) and disconnect. The caller must then os._exit:
        ntgcalls aborts in its C++ destructors at interpreter exit."""
        try:
            if self._state != NONE:
                self.hang_up()
        finally:
            try:
                self._run(self._disconnect(), DISCONNECT_TIMEOUT, "disconnecting from Telegram")
            finally:
                self._close_loop()

    def _close_loop(self) -> None:
        """Stop the loop thread and close the loop. Raises if the thread does not stop."""
        if self._thread.is_alive():
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(DISCONNECT_TIMEOUT)
            if self._thread.is_alive():
                raise RuntimeError(f"Telegram link: the loop thread did not stop within {DISCONNECT_TIMEOUT:.0f}s")
        self._loop.close()

    async def _disconnect(self) -> None:
        # Supervision first, so this deliberate disconnect is not taken for a lost link.
        self._stopping = True
        if self._link_task is not None:
            self._link_task.cancel()
            await asyncio.wait([self._link_task])
            self._link_task = None
        if self._link_disconnect is not None and not self._link_disconnect.done():
            await asyncio.wait([self._link_disconnect])   # the supervisor's own disconnect, still running
        # Telethon's disconnect() is a coroutine when called on its running loop (here),
        # but runs synchronously and returns None when called from another thread.
        await self._client.disconnect()

    def _run(self, coro, timeout: float, what: str):
        """Run `coro` on the loop; on timeout cancel it (so it cannot finish later) and say what timed out."""
        return self._result(asyncio.run_coroutine_threadsafe(coro, self._loop), timeout, what)

    @staticmethod
    def _result(fut, timeout: float, what: str):
        """`fut`'s result (a coroutine scheduled on the loop); on timeout cancel it and say what timed out."""
        try:
            return fut.result(timeout)
        except TimeoutError:
            fut.cancel()
            raise TimeoutError(f"Telegram link: {what} did not finish within {timeout:.0f}s") from None

    # ------------------------------------------------------------ state

    def state(self) -> str:
        return self._state

    def info(self) -> dict:
        """State plus the current/last call's generation and end reason."""
        return {"state": self._state, "generation": self._generation, "end_reason": self._end_reason}

    def _end_call(self, reason: str) -> None:
        """On the loop thread: the call is over, whoever ended it."""
        if self._state == NONE and self._ended.is_set():
            return
        self._state = NONE
        self._end_reason = reason
        self._ended_at = time.monotonic()
        if self._pulse_task is not None:
            self._pulse_task.cancel()
            self._pulse_task = None
        self._pulse_end()
        self._event("ended", reason=reason, duration_s=round(time.monotonic() - self._call_t0, 3),
                    pulse_send_failures=self._pulse_failures)
        self._ended.set()
        with self._net_lock:   # the watch stops on _ended; a continuation ends with its call (design 4.3)
            c = self._continuation
            if c is not None or self._carried is not None:   # observed, not lost (design 7)
                self._event(CONTINUATION_DROPPED_EVENT, waited_ms=0, op=None, own=None, reason="call_ended",
                            rule=None if c is None else c.rule)
                log.info("end of turn: the call ended with the continuation open")
            self._continuation = None
            self._carried = None
            self._listen_until = None
            self._listening = False
        self._watching = False
        self._stop_stats()
        self._outgoing.clear()
        self._drained.set()
        if self._pump_task is not None:
            self._pump_task.cancel()
            self._pump_task = None

    async def _leave(self) -> None:
        """Best-effort leave_call while tearing down: a failure is logged, never raised over the real error.
        leave_call sends phone.discardCall itself, but raises NotInCallError before it when ntgcalls
        has already dropped the call (leave_call.py:33); then the discard is sent here."""
        from pytgcalls.exceptions import NotInCallError

        claimed = self._claim_discard()
        try:
            await asyncio.wait_for(self._calls.leave_call(self._user_id), HANG_UP_TIMEOUT)
        except NotInCallError:
            self._event("leave_not_in_call")
            if claimed:
                await self._send_discard("leave_call: ntgcalls had already dropped the call")
        except BaseException as e:
            log.error("leave_call failed while tearing the call down: %s: %s; no separate phone.discardCall "
                      "is sent for this call", type(e).__name__, e)

    def _claim_discard(self) -> bool:
        """On the loop thread: True once per call generation, for whichever path sends its
        phone.discardCall (leave_call, the drop observer, or the pump seeing NotInCallError)."""
        if self._discard_claimed == self._generation:
            return False
        self._discard_claimed = self._generation
        return True

    async def _send_discard(self, why: str) -> None:
        """Send phone.discardCall for the owner's call so Telegram ends the call on both sides.
        No input call cached means Telegram's PhoneCallDiscarded already arrived (it drops the
        cache, telethon_client.py:149) or the cache expired (CACHE_DURATION, 1 h since the last
        call update); both are logged. A failure is logged loudly, never retried or raised."""
        try:
            input_call = await self._get_input_call(self._user_id)
            if input_call is None:
                # The normal case after the owner hangs up (PhoneCallDiscarded came first).
                level = logging.INFO if self._end_reason == END_REMOTE else logging.WARNING
                log.log(level, "call %d for %s: no discard sent (%s): Telethon holds no input call, so "
                        "Telegram already discarded it or the 1 h cache expired", self._generation, self._caller, why)
                self._event("discard_not_sent", why=why, reason="no input call cached")
                return
            await asyncio.wait_for(self._discard_call(self._user_id, False), HANG_UP_TIMEOUT)
        except BaseException as e:
            log.error("call %d for %s: phone.discardCall FAILED (%s): %s; the owner's phone may keep a "
                      "half-open call", self._generation, self._caller, why, describe(e))
            self._event("discard_failed", why=why, error=describe(e))
            if isinstance(e, asyncio.CancelledError):
                raise
            return
        log.info("call %d for %s: sent phone.discardCall (%s)", self._generation, self._caller, why)
        self._event("discard_sent", why=why)

    # ------------------------------------------------------------ call / hang up

    def call(self, greeting: np.ndarray, rate: int, caller: Caller, pulse_colour: str) -> str:
        """Dial the owner with `greeting`; `caller` tags every event of the call and its log lines.
        The greeting pulses the case lights in `pulse_colour` (the caller's persona's)."""
        if not isinstance(caller, Caller):
            raise TypeError(f"caller must be a Caller, got {caller!r}")
        check_pulse_colour(pulse_colour)
        budget = REDIAL_SETTLE_SECONDS + RING_TIMEOUT_SECONDS + CONNECT_GRACE_SECONDS + len(greeting) / rate + 15.0
        return self._run(self._call(greeting, rate, caller, pulse_colour), budget, "placing the call")

    async def _call(self, greeting: np.ndarray, rate: int, caller: Caller, pulse_colour: str) -> str:
        from pytgcalls.exceptions import CallBusy, CallDeclined, CallDiscarded, TimedOutAnswer
        from pytgcalls.types import CallConfig, ExternalMedia, MediaStream, RecordStream
        from pytgcalls.types.raw import AudioParameters

        if self._state == CONNECTED:
            return ALREADY_CONNECTED
        if self._state != NONE:
            raise RuntimeError(f"a Telegram call is already {self._state}")
        # Nothing is dialed on a dead link: say so, never a bare MTProtoClientNotConnected.
        if self._link_task is None or self._link_task.done():
            raise RuntimeError("telegram link supervision has STOPPED (see the daemon log); "
                               "the link is not being reconnected: restart the speak-telegram container")
        if self._link_down is not None:
            raise RuntimeError(f"telegram link DOWN for {time.monotonic() - self._link_down_at:.0f}s "
                               f"({self._link_down}); the daemon is reconnecting it, call again shortly")
        if not self._client.is_connected():
            raise RuntimeError("telegram link DOWN: the Telegram client is not connected; "
                               "the daemon reconnects it once Telethon gives up its own retries")
        # A teardown whose leave_call failed (logged in _leave) can leave ntgcalls holding the
        # owner's chat; py-tgcalls' play() would then only swap the stream (play.py: `chat_id in
        # calls()`) and this call would report "answered" with no ring. Refuse loudly instead.
        if self._user_id in await self._calls._binding.calls():
            raise RuntimeError("ntgcalls still holds a connection to the owner from an earlier call that was "
                               "not torn down (see the daemon log); restart the speak-telegram container")
        params = AudioParameters(CALL_RATE, CALL_CHANNELS)
        fd, opener = tempfile.mkstemp(prefix="speak-telegram-opener-", suffix=".wav")
        os.close(fd)
        try:
            opener_seconds = write_opener(opener, greeting, rate)
            greeting_levels = pulse_envelope(greeting, rate)
            await self._redial_settle()
            self._generation += 1
            self._end_reason = None
            self._ended.clear()
            # no continuation survives into a new call, even one set while the last call was ending
            with self._net_lock:
                self._continuation = None
                self._carried = None
                self._listen_until = None
                self._listening = False
            self._incoming_seen = False
            self._accepted = False
            self._phase = "opener"
            for st in (self._in_stats, self._out_stats, self._out_audio_stats, self._opener_out_stats):
                st.reset()
            self._out_silence_frames = 0
            self._pulse_failures = 0
            self._call_id, self._call_t0, self._caller = uuid.uuid4().hex[:8], time.monotonic(), caller
            self._event("requested", generation=self._generation, target=self.target)
            log.info("call %d (%s): dialing for %s", self._generation, self._call_id, caller)
            if self.audio_stats:
                self._event("opener_written", duration_s=round(opener_seconds, 3), **wav_stats(opener))
            self._state = RINGING
            self._event("ringing", ring_timeout_s=RING_TIMEOUT_SECONDS)
            self._ring_task = asyncio.current_task()
            try:
                await self._calls.play(self._user_id, MediaStream(opener, params), CallConfig(timeout=RING_TIMEOUT_SECONDS))
            except CallBusy as e:
                # Telegram discarded the call as busy: the owner is on another call, or their app
                # is still ending the previous one. Its own outcome, never "not answered".
                log.info("call not placed for %s: CallBusy", caller)
                self._event("busy", error=describe(e))
                self._end_call(END_BUSY)
                return BUSY
            except (CallDeclined, TimedOutAnswer, CallDiscarded) as e:
                log.info("call not answered for %s: %s", caller, type(e).__name__)
                self._event({CallDeclined: "declined", TimedOutAnswer: "timeout",
                             CallDiscarded: "discarded"}[type(e)], error=describe(e))
                self._end_call(END_NOT_ANSWERED)
                return NOT_ANSWERED
            except ntgcalls.TelegramServerError as e:
                if self._accepted:
                    return await self._audio_failed(e)
                # No accepted/confirmed update for this call: py-tgcalls' clear_call raised this
                # because the call was cleared before the callee took it (declined/discarded).
                log.info("call not answered for %s: TelegramServerError before the callee accepted", caller)
                self._event("discarded_before_accept", error=describe(e))
                self._end_call(END_NOT_ANSWERED)
                return NOT_ANSWERED
            except BaseException as e:   # includes cancellation (timeout, hang_up, daemon stop): never leave it ringing
                self._event("error", error=describe(e))
                await self._leave()
                self._end_call(END_FAILED)
                raise
            finally:
                self._ring_task = None
            self._event("answered_media_connected", opener_s=round(opener_seconds, 3))  # the greeting file starts playing now
            self._pulse_task = asyncio.create_task(self._pulse_greeting(greeting_levels, pulse_colour))
            # Answered. Anything that fails from here tears the call down: never a live,
            # half-built call with no pump.
            try:
                self._state = CONNECTED
                self._start_stats()
                await self._calls.record(self._user_id, RecordStream(audio=True, audio_parameters=params))
                self._event("recording", opener_s=round(opener_seconds, 3))
                await asyncio.sleep(opener_seconds + OPENER_TAIL_SECONDS)
                if self._ended.is_set():
                    return self._ended_during_greeting()
                self._emit_audio_stats()   # closes the opener phase's window
                if self.audio_stats:
                    self._event("audio_opener_out", exposed=self._opener_out_stats.frames > 0,
                                **self._opener_out_stats.fields())
                self._phase = "raw"
                await self._calls.play(self._user_id, MediaStream(ExternalMedia.AUDIO, params))
                self._event("raw_frames")
                if self._ended.is_set():
                    # Ended while switching; py-tgcalls may have re-dialed, so make sure nothing is left up.
                    await self._leave()
                    return self._ended_during_greeting()
                self._pump_task = asyncio.create_task(self._pump())
                self._pump_task.add_done_callback(self._pump_done)
            except ntgcalls.TelegramServerError as e:   # the callee accepted (play() returned): a media-connect failure
                return await self._audio_failed(e)
            except BaseException as e:
                self._event("error", error=describe(e))
                await self._leave()
                self._end_call(END_FAILED)
                raise
        finally:
            os.unlink(opener)
        self._event("connected")
        log.info("call %d connected for %s; raw-frame pump running", self._generation, caller)
        return ANSWERED

    async def _redial_settle(self) -> None:
        """Wait out the rest of REDIAL_SETTLE_SECONDS since the last call ended, before dialing.
        Recorded as its own event (with the previous call's id) so a delayed ring is explained."""
        if self._ended_at is None:
            return
        wait = REDIAL_SETTLE_SECONDS - (time.monotonic() - self._ended_at)
        if wait > 0:
            self._event("redial_settle_wait", wait_s=round(wait, 3), gap_s=REDIAL_SETTLE_SECONDS)
            log.info("waiting %.1fs before dialing: the last call ended under %gs ago", wait, REDIAL_SETTLE_SECONDS)
            await asyncio.sleep(wait)

    # ------------------------------------------------------------ amplitude diagnostics

    def _start_stats(self) -> None:
        self._stats_t = time.monotonic()
        self._stats_task = asyncio.create_task(self._stats_loop())

    def _stop_stats(self) -> None:
        """Final summary, then stop the reporter (a no-op when it never started)."""
        if self._stats_task is not None:
            self._emit_audio_stats()
            self._stats_task.cancel()
            self._stats_task = None

    async def _stats_loop(self) -> None:
        t0 = time.monotonic()
        while True:
            elapsed = time.monotonic() - t0
            await asyncio.sleep(STATS_FAST_INTERVAL if elapsed < STATS_FAST_SECONDS else STATS_SLOW_INTERVAL)
            self._emit_audio_stats()

    def _emit_audio_stats(self) -> None:
        """audio_in / audio_out events (while audio_stats is on) for the window since the last one,
        then reset the window."""
        now = time.monotonic()
        window = round(now - self._stats_t, 3)
        self._stats_t = now
        if self.audio_stats:
            self._event("audio_in", phase=self._phase, window_s=window, **self._in_stats.fields())
            self._event("audio_out", phase=self._phase, window_s=window, audio_frames=self._out_audio_stats.frames,
                        silence_frames=self._out_silence_frames, **self._out_stats.fields(),
                        **{"audio_" + k: v for k, v in self._out_audio_stats.fields().items() if k != "frames"})
        for st in (self._in_stats, self._out_stats, self._out_audio_stats):
            st.reset()
        self._out_silence_frames = 0

    def _ended_during_greeting(self):
        """Outcome of a call that ended before the greeting finished. A hang_up from this
        side (another session) is HUNG_UP, so nobody re-dials; only the owner ending it
        is its own outcome, not a decline (owner decision 2026-10-12)."""
        if self._end_reason == END_HUNG_UP:
            self._event("hung_up_by_us_during_greeting")
            log.info("call %d for %s: hung up by us during the greeting", self._generation, self._caller)
            return HUNG_UP
        self._event("hung_up_during_greeting")
        log.info("call %d for %s: the owner hung up during the greeting", self._generation, self._caller)
        return HUNG_UP_DURING_GREETING

    async def _audio_failed(self, error: BaseException) -> str:
        """The owner answered but the media connection failed (ntgcalls.TelegramServerError etc.):
        discard the call and report it distinctly from "not answered". Only this call attempt ends:
        py-tgcalls' _connect_call drops its own per-call state (_wait_connect, _p2p_configs) on the
        way out, and _leave stops the ntgcalls connection (or confirms ntgcalls already dropped it),
        so the daemon keeps running and the next call() dials fresh."""
        message = describe(error)
        log.error("call %d for %s: answered but audio failed to connect: %s", self._generation, self._caller, message)
        self._event("audio_failed", error=message)
        await self._leave()
        self._end_call(END_FAILED)
        return AUDIO_FAILED_PREFIX + message

    def hang_up(self) -> str:
        return self._run(self._hang_up(), HANG_UP_TIMEOUT + 2.0, "hanging up")

    async def _hang_up(self) -> str:
        if self._state == NONE:
            return NO_ACTIVE_CALL
        ring = self._ring_task
        if self._state == RINGING and ring is not None:
            # The ringing play() holds py-tgcalls' per-chat lock, so leave_call would wait on it:
            # cancel the ring; _call's handler leaves the call and ends it.
            ring.cancel()
            await asyncio.wait({ring}, timeout=HANG_UP_TIMEOUT)
            self._end_reason = END_HUNG_UP   # ended on request, not by a failure
            return HUNG_UP
        # End first, then leave: leaving stops the library's side, and the pump's next
        # send_frame would otherwise record the end as a drop before we record the hang-up
        # (seen live 2026-10-09).
        self._end_call(END_HUNG_UP)
        await self._leave()
        return HUNG_UP

    # ------------------------------------------------------------ audio out

    async def _pump(self) -> None:
        from pytgcalls.types import Device

        silence = bytes(FRAME_BYTES)
        start, n = time.monotonic(), 0
        first_sent, lag_events, was_sending = False, 0, False
        while True:
            sending = bool(self._outgoing)
            stream = self._stream
            if sending:
                if not was_sending:
                    self._event("audio_out_start", queued_ms=len(self._outgoing) // FRAME_BYTES * 10)
                    if stream is not None:
                        if stream.gap_frames:   # the producer fell behind: the pump sent this much silence
                            stream.underruns += 1
                            stream.underrun_frames += stream.gap_frames
                            self._event("speak_underrun", gap_ms=stream.gap_frames * 10,
                                        before_segment=stream.resume_segment)
                            stream.gap_frames = 0
                        stream.audio_started = True
                was_sending = True
                frame = bytes(self._outgoing[:FRAME_BYTES]).ljust(FRAME_BYTES, b"\0")
                del self._outgoing[:FRAME_BYTES]
                if not self._outgoing:
                    self._drained.set()
            else:
                if was_sending:
                    self._event("audio_out_end")
                was_sending = False
                frame = silence
                if stream is not None and stream.audio_started:
                    stream.gap_frames += 1
            pulse_u = self._pulse_utt   # taken before the await: the utterance this frame belongs to
            await self._calls.send_frame(self._user_id, Device.MICROPHONE, frame)
            if pulse_u is not None:
                self._pulse_frame(pulse_u, frame, sending)
            self._out_stats.add(frame)
            if sending:
                self._out_audio_stats.add(frame)
            else:
                self._out_silence_frames += 1
            if not first_sent:
                first_sent = True
                self._event("first_frame_sent")
            n += 1
            lag = time.monotonic() - (start + n * 0.01)
            if lag > self._lag_max:
                self._lag_max = lag
            if lag > PUMP_MAX_LAG:
                self._lag_stalls += 1
                if lag_events < MAX_LAG_EVENTS:   # an underrun/gap: the outgoing stream stalled this long
                    lag_events += 1
                    self._event("pump_stall", lag_ms=round(lag * 1000), sending_audio=was_sending)
                start, n = time.monotonic(), 0
            await asyncio.sleep(max(0.0, start + n * 0.01 - time.monotonic()))

    def _pump_done(self, task: asyncio.Task) -> None:
        """A pump that stops by itself (not cancelled by _end_call) means the call is over.
        NotInCallError is the library saying the call is gone (the owner hung up, usually
        noticed here before the ChatUpdate arrives, seen live 2026-10-09): a remote end.
        Anything else is a failure."""
        from pytgcalls.exceptions import NotInCallError

        if task.cancelled() or self._state == NONE:
            return
        error = task.exception()
        if isinstance(error, NotInCallError):
            log.info("call ended by the other side (the library dropped the call)")
            self._end_call(END_REMOTE)
            if self._claim_discard():   # ntgcalls dropped it: nothing has told Telegram yet
                asyncio.ensure_future(self._send_discard("the pump found the call gone from ntgcalls"))
            return
        log.error("raw-frame pump stopped (%s); ending the call", describe(error))
        self._event("pump_failed", error=describe(error))
        self._end_call(END_FAILED)
        asyncio.ensure_future(self._leave())

    def play(self, audio: np.ndarray, rate: int, speech_from: int | None = None,
             pulse_colour: str | None = None) -> None:
        """Queue `audio` on the call and return once it has all been sent. Raises CallEnded.
        `speech_from` is the sample of `audio` where persona speech starts (the session-switch
        announcement after its cue): from there on it pulses the case lights in `pulse_colour`,
        which comes with it. Both None: a cue, no pulse."""
        if (speech_from is None) != (pulse_colour is None):
            raise ValueError("speech_from and pulse_colour go together: both for speech, neither for a cue")
        self._require_resolved("play")
        if pulse_colour is not None:
            check_pulse_colour(pulse_colour)
        pcm = to_call_pcm(audio, rate)
        skip = None if speech_from is None else round(speech_from * CALL_RATE / rate) * 2 * CALL_CHANNELS
        self._run(self._play(pcm, skip, pulse_colour), len(pcm) / (FRAME_BYTES * 100) + 30.0,
                  "playing audio into the call")

    def queue_chime(self, audio: np.ndarray, rate: int) -> bool:
        """Queue the captured chime and return at once, without waiting for it to play
        (docs/DESIGN_REMOTE_DAEMON.md 14.8: the speaker check runs while it plays). Audio queued
        after it plays after it. True, queueing nothing: his turn has already continued, the
        ear-open beep has been queued and the chime would mislead him (docs/DESIGN_TURN_TAKING.md
        4.3, path A). The chime's time is kept on an open continuation for the echo check (4.4).
        Raises CallEnded."""
        pcm = to_call_pcm(audio, rate)
        with self._net_lock:
            c = self._continuation
            if c is not None and c.state == _Continuation.CONTINUED:
                return True
            fut = asyncio.run_coroutine_threadsafe(self._queue_cue(pcm), self._loop)
            if c is not None and c.state == _Continuation.OPEN:
                c.chime_at = time.monotonic()
        self._result(fut, STREAM_STEP_TIMEOUT, "queueing the chime")
        return False

    async def _queue_cue(self, pcm: bytes) -> None:
        self._require_pump()
        self._drained.clear()
        self._outgoing.extend(pcm)
        self._event("playback_queued", audio_ms=len(pcm) // FRAME_BYTES * 10)

    async def _play(self, pcm: bytes, pulse_skip: int | None, pulse_colour: str | None) -> None:
        self._require_pump()
        self._lag_max, self._lag_stalls = 0.0, 0
        self._drained.clear()
        if pulse_skip is not None:
            self._pulse_begin(pulse_colour, pulse_skip)
        self._outgoing.extend(pcm)
        self._event("playback_queued", audio_ms=len(pcm) // FRAME_BYTES * 10)
        try:
            await self._wait_drained()
        finally:
            if pulse_skip is not None:
                self._pulse_end()
        if self._ended.is_set():
            raise CallEnded("the Telegram call ended during playback")
        self._event("playback_done", max_pump_lag_ms=round(self._lag_max * 1000), pump_stalls=self._lag_stalls)

    def _require_pump(self) -> None:
        if self._state != CONNECTED or self._pump_task is None or self._pump_task.done():
            raise CallEnded("no connected Telegram call")

    async def _wait_drained(self) -> None:
        """Until the pump has sent everything queued (or the call ended, which also sets it)."""
        try:
            while not self._drained.is_set():
                try:
                    await asyncio.wait_for(self._drained.wait(), timeout=0.5)
                except asyncio.TimeoutError:
                    pass
        except asyncio.CancelledError:
            self._outgoing.clear()   # timed out: the rest must not play after the error
            raise

    # ------------------------------------------------------------ voice pulse (case lights)

    def _pulse_send(self, payload: bytes) -> None:
        """Fire one datagram. A failure is dropped: the first of a call is recorded and logged,
        the rest only counted (the `ended` event's pulse_send_failures). Never raises."""
        try:
            self._pulse.send(payload)
        except OSError as e:
            self._pulse_failures += 1
            if self._pulse_failures == 1:
                log.warning("voice pulse: send failed (%s); speech goes on, later failures on this call "
                            "are only counted", describe(e))
                self._event("pulse_send_failed", error=describe(e))

    def _pulse_begin(self, colour: str, skip_bytes: int) -> _PulseUtterance:
        if self._pulse_utt is not None:   # one utterance at a time: close the one still open
            self._pulse_end()
        # The id is the utterance's wall-clock start in ms, strictly above the last one: two
        # utterances begun in the same ms (or a wall clock stepped back) still get rising ids.
        self._pulse_last_id = max(time.time_ns() // 1_000_000, self._pulse_last_id + 1)
        self._pulse_utt = _PulseUtterance(self._pulse_last_id, colour, skip_bytes)
        return self._pulse_utt

    def _pulse_level(self, u: _PulseUtterance, level: float) -> None:
        self._pulse_send(pulse_datagram(u.id, u.seq, u.colour, level))
        u.seq += 1

    def _pulse_frame(self, u: _PulseUtterance, frame: bytes, audio: bool) -> None:
        """The pump sent `frame` (`audio`: from the queue, else idle silence) while `u` was open.
        Every PULSE_WINDOW_FRAMES counted frames make one level. A frame of an utterance that closed
        while the frame was being sent is its own: it is counted into `u`, which has already sent
        its end, so it is dropped here."""
        if u is not self._pulse_utt:
            return
        if audio and not u.started and u.skip_bytes >= FRAME_BYTES:   # still the cue in front of the speech
            u.skip_bytes -= FRAME_BYTES
            return
        if not u.started and not frame.strip(b"\0"):   # before the first speech frame: idle silence while
            return                                      # Kokoro synthesizes, or leading zero padding
        u.started = True
        u.window.append(frame)
        if len(u.window) == PULSE_WINDOW_FRAMES:
            level = pulse_level(np.frombuffer(b"".join(u.window), dtype=np.int16))
            u.window.clear()
            self._pulse_level(u, level)

    def _pulse_end(self) -> None:
        """Close the open utterance; its `end` goes out only if a level did."""
        u = self._pulse_utt
        if u is None:
            return
        self._pulse_utt = None
        if u.window:   # the last, shorter window
            self._pulse_level(u, pulse_level(np.frombuffer(b"".join(u.window), dtype=np.int16)))
            u.window.clear()
        if u.seq:
            self._pulse_send(pulse_datagram(u.id, u.seq, u.colour, None))

    async def _pulse_greeting(self, levels: list[float], colour: str) -> None:
        """The greeting plays as a file outside the pump: send its precomputed envelope on the
        same 30 ms clock from the moment the file starts. _end_call cancels it (and sends the end)."""
        u = self._pulse_begin(colour, 0)
        u.started = True
        t0 = time.monotonic()
        try:
            for i, level in enumerate(levels):
                await asyncio.sleep(max(0.0, t0 + (i + 1) * PULSE_WINDOW_SECONDS - time.monotonic()))
                if self._pulse_utt is not u:   # a pump utterance took over (and sent this one's end)
                    return
                self._pulse_level(u, level)
            if self._pulse_utt is u:
                self._pulse_end()
        finally:
            if self._pulse_task is asyncio.current_task():
                self._pulse_task = None

    # ------------------------------------------------------------ streamed audio out

    def play_stream(self, segments: Iterable[np.ndarray], rate: int, pulse_colour: str) -> float:
        """Play audio that is produced segment by segment (owner decision 2026-10-16,
        docs/DESIGN_STREAMED_SPEECH.md). Each segment is queued on the call the moment
        `segments` yields it, while the earlier ones play; the iterator runs on the calling
        thread (Kokoro synthesis happens in its next()). Returns, once everything has been
        sent, the seconds of audio played (silence from underruns not counted).

        With no connected call this raises CallEnded before `segments` is touched. Any
        failure after that (the producer raised, the call ended, a timeout) clears what is
        still queued, so nothing plays after the error, records an aborted
        speech_stream_done, and propagates. Raises RuntimeError if `segments` is empty. The
        speech pulses the case lights in `pulse_colour`."""
        check_pulse_colour(pulse_colour)
        self._require_resolved("play_stream")
        self._run(self._stream_begin(pulse_colour), STREAM_STEP_TIMEOUT, "starting streamed playback")
        samples = 0
        queued_seconds = 0.0
        try:
            it = iter(segments)
            while True:
                t0 = time.monotonic()
                audio = next(it, None)
                if audio is None:
                    break
                produce_s = time.monotonic() - t0
                pcm = to_call_pcm(audio, rate)
                samples += len(audio)
                queued_seconds += len(pcm) / (FRAME_BYTES * 100)
                self._run(self._stream_add(pcm, produce_s), STREAM_STEP_TIMEOUT, "queueing streamed audio")
            if samples == 0:
                raise RuntimeError("streamed playback got no audio")
            self._run(self._stream_finish(), queued_seconds + 30.0, "playing streamed audio into the call")
        except BaseException as e:
            self._run(self._stream_abort(describe(e)), STREAM_STEP_TIMEOUT, "stopping streamed playback")
            raise
        return samples / rate

    async def _stream_begin(self, pulse_colour: str) -> None:
        self._require_pump()
        self._lag_max, self._lag_stalls = 0.0, 0
        self._stream = _Stream()
        self._pulse_begin(pulse_colour, 0)

    async def _stream_add(self, pcm: bytes, produce_s: float) -> None:
        st = self._stream
        if st is None:
            raise RuntimeError("streamed audio queued with no stream open")
        if self._state != CONNECTED or self._pump_task is None or self._pump_task.done():
            raise CallEnded("the Telegram call ended during playback")
        st.segments += 1
        st.audio_bytes += len(pcm)
        if st.first_audio_ms is None:
            st.first_audio_ms = round((time.monotonic() - st.t0) * 1000)
        if not self._outgoing and st.audio_started:
            st.resume_segment = st.segments   # into an empty buffer: speech resumes with this one
        self._drained.clear()
        self._outgoing.extend(pcm)
        self._event("playback_queued", audio_ms=len(pcm) // FRAME_BYTES * 10, segment=st.segments,
                    produce_ms=round(produce_s * 1000))

    async def _stream_finish(self) -> None:
        await self._wait_drained()
        if self._ended.is_set():
            raise CallEnded("the Telegram call ended during playback")
        self._stream_done(aborted=False)

    async def _stream_abort(self, error: str) -> None:
        self._outgoing.clear()   # nothing plays after the error
        self._drained.set()
        self._stream_done(aborted=True, error=error)

    def _stream_done(self, aborted: bool, error: str | None = None, cut: str | None = None) -> None:
        """One speech_stream_done summary per streamed utterance, debug on or off."""
        st = self._stream
        if st is None:   # already summarized: the failure came after a completed finish
            return
        self._stream = None
        self._pulse_end()
        fields = {"segments": st.segments, "audio_ms": round(st.audio_bytes / (FRAME_BYTES * 100) * 1000),
                  "first_audio_ms": st.first_audio_ms, "underruns": st.underruns,
                  "underrun_ms": st.underrun_frames * 10, "max_pump_lag_ms": round(self._lag_max * 1000),
                  "pump_stalls": self._lag_stalls, "aborted": aborted}
        if error is not None:
            fields["error"] = error
        if cut is not None:
            fields["cut"] = cut
        self._event("speech_stream_done", **fields)

    # ------------------------------------------------------------ watched audio out (hold on / continue)

    def play_watched(self, segments: Iterable[tuple[object, np.ndarray]], rate: int,
                     classify: Callable[[np.ndarray], Classified], accept: frozenset[str],
                     pulse_colour: str) -> PlayOutcome:
        """play_stream, while watching the owner's audio for a command in `accept`
        (docs/DESIGN_INTERRUPT.md, Release 2). `segments` yields (tag, audio); the tag of
        the segment playing at a cut comes back in the outcome. The watch runs between
        segments (while Kokoro makes the next one it pauses; the frames wait in the queue)
        and every WATCH_POLL_SECONDS while the last ones drain.

        On the command, what is still queued is dropped at once (the cut), a playback_cut
        event records how much had played and the command latency, and the outcome names
        the command. Otherwise everything plays and the outcome's command is None.
        Raises CallEnded on a drop; any failure clears what is queued, records an aborted
        speech_stream_done and propagates, as play_stream. The speech pulses the case lights in
        `pulse_colour`."""
        check_pulse_colour(pulse_colour)
        self._require_resolved("play_watched")
        self._run(self._stream_begin(pulse_colour), STREAM_STEP_TIMEOUT, "starting watched playback")
        marks: list[tuple[object, int]] = []   # (tag, cumulative call-PCM bytes at its end)
        total = 0
        queued_seconds = 0.0
        while not self._incoming.empty():   # stale frames from before this speech
            self._incoming.get_nowait()
        self._watching = True
        try:
            watcher = _Watcher(self, classify, accept, "playing")
            it = iter(segments)
            while True:
                t0 = time.monotonic()
                item = next(it, None)
                if item is None:
                    break
                tag, audio = item
                produce_s = time.monotonic() - t0
                pcm = to_call_pcm(audio, rate)
                total += len(pcm)
                marks.append((tag, total))
                queued_seconds += len(pcm) / (FRAME_BYTES * 100)
                self._run(self._stream_add(pcm, produce_s), STREAM_STEP_TIMEOUT, "queueing streamed audio")
                hit = watcher.poll(0)
                if hit is not None:
                    return self._cut(hit, marks, total)
            if total == 0:
                raise RuntimeError("streamed playback got no audio")
            deadline = time.monotonic() + queued_seconds + WATCH_DRAIN_GRACE_SECONDS
            while not self._drained.is_set():
                if self._ended.is_set():
                    raise CallEnded("the Telegram call ended during playback")
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Telegram link: playing watched audio did not finish within "
                                       f"{queued_seconds + WATCH_DRAIN_GRACE_SECONDS:.0f}s")
                hit = watcher.poll(WATCH_POLL_SECONDS)
                if hit is not None:
                    return self._cut(hit, marks, total)
            self._run(self._stream_finish(), STREAM_STEP_TIMEOUT, "finishing watched playback")
            return PlayOutcome(None, total, None, total / (FRAME_BYTES * 100))
        except BaseException as e:
            self._run(self._stream_abort(describe(e)), STREAM_STEP_TIMEOUT, "stopping streamed playback")
            raise
        finally:
            self._watching = False

    def _cut(self, hit: _Hit, marks: list[tuple[object, int]], total: int) -> PlayOutcome:
        remaining = self._run(self._stream_cut(hit.command, hit.utterance_end), STREAM_STEP_TIMEOUT,
                              "cutting playback")
        played = total - remaining
        cut_tag = next((tag for tag, end in marks if end > played), None)
        return PlayOutcome(hit.command, played, cut_tag, played / (FRAME_BYTES * 100))

    async def _stream_cut(self, command: str, utterance_end: float) -> int:
        """On the loop: drop what is queued (the pump sends silence from its next frame)."""
        if self._ended.is_set():
            raise CallEnded("the Telegram call ended during playback")
        remaining = len(self._outgoing)
        self._outgoing.clear()
        self._drained.set()
        st = self._stream
        played_ms = round((st.audio_bytes - remaining) / (FRAME_BYTES * 100) * 1000) if st is not None else None
        self._stream_done(aborted=False, cut=command)
        self._event("playback_cut", command=command, played_ms=played_ms,
                    dropped_ms=round(remaining / (FRAME_BYTES * 100) * 1000),
                    command_latency_ms=round((time.monotonic() - utterance_end) * 1000))
        return remaining

    def watch_for(self, timeout_s: float, classify: Callable[[np.ndarray], Classified], accept: frozenset[str],
                  client_left: Callable[[], bool]):
        """The hold: silence goes out (the pump idles) while the owner's audio is watched
        for a command in `accept`. Returns the command heard, TIMEOUT after `timeout_s`, or
        CLIENT_LEFT as soon as `client_left()` is true (the request's client went away, so
        nobody waits for the reply). Raises CallEnded if the call ends meanwhile; a classify
        failure propagates. Records hold_start and hold_end (how: the command, expired,
        call_ended, client_left or error)."""
        if self._state != CONNECTED:
            raise CallEnded("no connected Telegram call")
        self._require_resolved("watch_for")
        while not self._incoming.empty():
            self._incoming.get_nowait()
        t0 = time.monotonic()
        self._event("hold_start", max_s=round(timeout_s, 1))
        self._watching = True
        try:
            watcher = _Watcher(self, classify, accept, "held")
            while True:
                if self._ended.is_set():
                    self._event("hold_end", how="call_ended", held_s=round(time.monotonic() - t0, 1))
                    raise CallEnded("the Telegram call ended during the hold")
                left = timeout_s - (time.monotonic() - t0)
                if left <= 0:
                    self._event("hold_end", how="expired", held_s=round(time.monotonic() - t0, 1))
                    return TIMEOUT
                if client_left():
                    self._event("hold_end", how="client_left", held_s=round(time.monotonic() - t0, 1))
                    return CLIENT_LEFT
                try:
                    hit = watcher.poll(min(WATCH_POLL_SECONDS, left))
                except Exception as e:
                    self._event("hold_end", how="error", error=describe(e), held_s=round(time.monotonic() - t0, 1))
                    raise
                if hit is not None:
                    self._event("hold_end", how=hit.command, held_s=round(time.monotonic() - t0, 1),
                                command_latency_ms=round((time.monotonic() - hit.utterance_end) * 1000))
                    return hit.command
        finally:
            self._watching = False

    # ------------------------------------------------------------ audio in

    def record(self, max_seconds: float, silence_seconds: float, start_timeout_seconds: float,
               cue: np.ndarray | None, cue_rate: int, *, turn: EndOfTurn | None, resume: bool = False):
        """Play the ear-open `cue`, then capture the owner until `silence_seconds` of quiet
        after speech (Silero VAD), or `max_seconds` after his speech started. Returns 16 kHz float32,
        or TIMEOUT if nobody spoke within `start_timeout_seconds`. Raises CallEnded.

        `turn` (docs/DESIGN_TURN_TAKING.md 4.1): the model end of turn, which can end the capture
        sooner; a turn ended by either rule opens the net (4.3). None for a recording that is not
        a turn (the enrolment). `resume` (4.3): resolve_continuation() found that his speech
        continued the turn; the capture starts on the frames the watch carried and keeps the
        queue, and `cue` must be None (the ear never closed; the watch queued the ear-open beep, 4.4).
        last_capture_vad() then gives the VAD's per-block speech probability over the audio."""
        self._capture_vad = None
        if resume:
            if cue is not None:
                raise ValueError("a resumed capture plays no cue: the ear never closed")
            carried, self._carried = self._carried, None
            if carried is None:
                raise RuntimeError("record(resume=True) without a continued turn (resolve_continuation)")
        else:
            self._require_resolved("record")
            carried = []
            if cue is not None and len(cue):
                self.play(cue, cue_rate)
        if self._state != CONNECTED:
            raise CallEnded("no connected Telegram call")
        if not resume:
            while not self._incoming.empty():
                self._incoming.get_nowait()
        self._listen_until = None
        self._listening = True
        try:
            return self._capture(max_seconds, silence_seconds, start_timeout_seconds, turn, carried)
        finally:
            if self._continuation is None:   # a turn end keeps the ear open for the net (design 4.3)
                self._listening = False

    def _require_resolved(self, what: str) -> None:
        """Playback or a new capture never starts over an open continuation (design 4.3): the op
        resolves it first. The captured chime (queue_chime) is exempt: it marks the end it follows."""
        if self._continuation is not None or self._carried is not None:
            raise RuntimeError(f"{what} with an unresolved end-of-turn continuation: "
                               "resolve_continuation() runs first (docs/DESIGN_TURN_TAKING.md 4.3)")

    def _capture(self, max_seconds: float, silence_seconds: float, start_timeout_seconds: float,
                 turn: EndOfTurn | None, carried: list[tuple[float, bytes]]):
        vad = self._vad_factory(silence_seconds)
        feed = _VadFeed(vad)
        blocks: list[np.ndarray] = []
        probs: list[float] = []         # the VAD's speech probability of each block (design 4.5)
        speaking = False
        fed = 0                         # samples given to the VAD, its own count
        speech_at = 0                   # fed when the start event came
        quiet: tuple[int, int] | None = None   # vad.silence() after the previous block
        scored: int | None = None       # the start sample of the silence the turn model last scored
        # The last PRE_ROLL_SECONDS of frames, the pre-roll of a continued turn (design 4.3).
        recent: collections.deque[tuple[float, bytes]] = collections.deque()
        recent_bytes = 0
        pending = collections.deque(carried)   # a continued turn's frames come first
        t_open = time.monotonic()
        while True:
            if self._ended.is_set():
                raise CallEnded("the Telegram call ended during listen")
            if pending:
                t, raw = pending.popleft()
            else:
                try:
                    t, raw = self._incoming.get(timeout=0.5)
                except queue.Empty:
                    t, raw = time.monotonic(), None
            if raw is not None:
                recent.append((t, raw))
                recent_bytes += len(raw)
                while recent_bytes - len(recent[0][1]) >= PRE_ROLL_SECONDS * CALL_RATE * CALL_CHANNELS * 2:
                    recent_bytes -= len(recent.popleft()[1])
            for block, event in (feed.blocks(raw) if raw is not None else ()):
                blocks.append(block)
                probs.append(vad.prob())
                fed += len(block)
                if event and "start" in event and not speaking:
                    speaking = True
                    speech_at = fed
                    t_speech = t   # arrival time: a continued turn's frames were queued earlier
                    keep = int(PRE_ROLL_SECONDS * VAD_RATE / VAD_BLOCK)
                    blocks, probs = blocks[-keep:], probs[-keep:]
                if event and "end" in event and speaking:
                    if quiet is None:   # the VAD ended speech outside a silence it reported
                        raise RuntimeError("the VAD ended speech without a silence before it")
                    log.info("capture: %.2fs of speech, first speech %.2fs after the ear opened, ended "
                             "after %.2fs of silence (silence_seconds %.1f)", (quiet[0] - speech_at) / VAD_RATE,
                             speech_at / VAD_RATE, (fed - quiet[0]) / VAD_RATE, silence_seconds)
                    if turn is not None:
                        self._open_continuation(turn, RULE_SILENCE, t, silence_seconds, recent, max_seconds)
                    return self._captured(blocks, probs)
                quiet = vad.silence() if speaking else None
                if (turn is not None and quiet is not None and quiet[0] != scored
                        and quiet[1] >= turn.beat_seconds * VAD_RATE):
                    scored = quiet[0]   # once per silence: speech resets it to a new start sample
                    audio = np.concatenate(blocks)
                    if self._turn_ended(turn, audio, quiet, speech_at, silence_seconds):
                        self._open_continuation(turn, RULE_MODEL, t, silence_seconds, recent, max_seconds)
                        return self._captured(blocks, probs)
            if not speaking and time.monotonic() - t_open > start_timeout_seconds:
                return TIMEOUT
            # max_seconds counts from the start of speech (owner decision 2026-12-02, design 12.7:
            # it counted from the ear opening plus the start timeout, so an enrolment ran to 98 s).
            if speaking and t - t_speech > max_seconds:
                return self._captured(blocks, probs)

    def _captured(self, blocks: list[np.ndarray], probs: list[float]) -> np.ndarray:
        """The capture's audio; its blocks' speech probabilities are kept for last_capture_vad()."""
        self._capture_vad = np.asarray(probs, dtype=np.float32)
        return np.concatenate(blocks)

    def last_capture_vad(self) -> np.ndarray:
        """The VAD's speech probability for each VAD_BLOCK of the audio the last record() returned:
        element i covers samples [i * VAD_BLOCK, (i + 1) * VAD_BLOCK). Raises when the last
        record() returned no audio (TIMEOUT, an error)."""
        if self._capture_vad is None:
            raise RuntimeError("the last record() returned no audio")
        return self._capture_vad

    def _turn_ended(self, turn: EndOfTurn, audio: np.ndarray, quiet: tuple[int, int], speech_at: int,
                    silence_seconds: float) -> bool:
        """The turn model's one score of this silence (design 4.1), recorded as END_OF_TURN_EVENT.
        True: it ends the turn now. A scorer failure propagates (no silent 2 s wait instead)."""
        t0 = time.perf_counter()
        try:
            p = float(turn.score(audio))
        except Exception as e:
            self._event(END_OF_TURN_EVENT, decision="error", error=f"{type(e).__name__}: {e}",
                        beat_ms=round(quiet[1] / VAD_RATE * 1000))
            raise
        infer_ms = round((time.perf_counter() - t0) * 1000, 1)
        end = p >= turn.threshold
        self._event(END_OF_TURN_EVENT, p=round(p, 4), beat_ms=round(quiet[1] / VAD_RATE * 1000),
                    threshold=turn.threshold, decision="end" if end else "wait", infer_ms=infer_ms,
                    speech_ms=round((quiet[0] - speech_at) / VAD_RATE * 1000))
        if end:
            log.info("capture: %.2fs of speech, first speech %.2fs after the ear opened, ended by the turn model "
                     "(p %.3f) after %.2fs of silence (beat %.1f, threshold %.2f, %.0f ms; silence_seconds %.1f)",
                     (quiet[0] - speech_at) / VAD_RATE, speech_at / VAD_RATE, p, quiet[1] / VAD_RATE,
                     turn.beat_seconds, turn.threshold, infer_ms, silence_seconds)
        else:
            log.info("capture: turn model p %.3f after %.2fs of silence, under %.2f: waiting (%.0f ms)",
                     p, quiet[1] / VAD_RATE, turn.threshold, infer_ms)
        return end

    # ------------------------------------------------------------ the net after a turn end (design 4.3)

    def _open_continuation(self, turn: EndOfTurn, rule: str, t_end: float, window: float,
                           recent: collections.deque, max_seconds: float) -> None:
        """A turn capture ended by `rule` (DECISION (Frank, 2026-12-05): one net for every turn end).
        The ear stays open for `window` seconds from `t_end`, and the continuation-watch thread
        reads his frames meanwhile (_net_watch). Frames stop queueing at t_end + window +
        max_seconds, the bound of a continued turn's rest. No net when the call has ended: the words
        are returned for the drop report, as any capture's."""
        c = _Continuation(rule, t_end, window, tuple(recent), to_call_pcm(turn.beep, turn.beep_rate),
                          round(len(turn.beep) / turn.beep_rate * 1000))
        with self._net_lock:
            if self._ended.is_set():   # _end_call ran during the capture or the score
                return
            self._continuation = c
            self._listen_until = t_end + window + max_seconds
        threading.Thread(target=self._net_watch, args=(c,), name="continuation-watch", daemon=True).start()

    def _net_watch(self, c: _Continuation) -> None:
        """The continuation-watch thread: a fresh Silero VAD (on the CPU, the shared model) reads the
        frames queued since the turn end, until the first frame that arrived after c.deadline or
        until the deadline passes. A speech start continues the turn at once (_net_continued: the
        ear-open beep is queued now, not when Claude's next op comes). Else the ear closes
        (_net_close). Stops early when the call ends, another session's op asks (c.stop) or the
        continuation is no longer the link's. A failure is kept for resolve_continuation to raise.
        c.done is set last, after the last VAD call: the shared Silero model is never used by two
        threads at once (record and the watches run only after the continuation is resolved)."""
        continued = False
        try:
            feed = _VadFeed(self._vad_factory(c.window))
            frames: list[tuple[float, bytes]] = []
            while not (self._ended.is_set() or c.stop.is_set() or self._continuation is not c):
                try:
                    t, raw = self._incoming.get(timeout=0.05)
                except queue.Empty:
                    if time.monotonic() > c.deadline:
                        break
                    continue
                if t > c.deadline:
                    break
                frames.append((t, raw))
                for _block, event in feed.blocks(raw):
                    if event and "start" in event:
                        continued = self._net_continued(c, t, feed.vad.prob(), frames)
                        break
                else:
                    continue
                break
        except BaseException as e:
            c.error = e
            log.exception("end of turn: the continuation watch failed")
        finally:
            if not continued:
                self._net_close(c)
            c.done.set()

    def _net_continued(self, c: _Continuation, t: float, start_p: float, frames: list[tuple[float, bytes]]) -> bool:
        """His speech started in a frame that arrived at `t`, within the window: the turn continued.
        The ear-open beep is queued at once (DECISION (Frank, 2026-12-05), design 4.4), the frames
        read so far wait in _carried (the capture's pre-roll first) and TURN_CONTINUED_EVENT records
        the times. False when the call ended or the continuation was resolved first (nothing carried)."""
        detected = time.monotonic()
        with self._net_lock:
            if self._continuation is not c or self._ended.is_set():
                return False
            c.state = _Continuation.CONTINUED
            self._carried = [*c.pre_roll, *frames]
            fut = asyncio.run_coroutine_threadsafe(self._queue_cue(c.beep_pcm), self._loop)
            queued = time.monotonic()
        try:
            self._result(fut, STREAM_STEP_TIMEOUT, "queueing the ear-open beep")
        except CallEnded:
            log.info("end of turn: the call ended as his speech continued")   # _end_call recorded the drop
            return True
        chime = None if c.chime_at is None else round((c.chime_at - c.t_end) * 1000)
        self._event(TURN_CONTINUED_EVENT, rule=c.rule, gap_ms=round((t - c.t_end) * 1000),
                    detected_ms=round((detected - c.t_end) * 1000), beep_queued_ms=round((queued - c.t_end) * 1000),
                    ear_open_beep_ms=c.beep_ms, chime_queued_ms=chime, start_p=round(start_p, 3))
        log.info("end of turn (%s rule): his speech continued %.2fs after the turn end; detected at %.2fs, the "
                 "ear-open beep (%d ms) queued at %.2fs (chime queued at %s)", c.rule, t - c.t_end,
                 detected - c.t_end, c.beep_ms, queued - c.t_end,
                 "none" if c.chime_at is None else f"{c.chime_at - c.t_end:.2f}s")
        return True

    def _net_close(self, c: _Continuation) -> None:
        """The window passed with no speech (or the watch stopped or failed): the ear closes and the
        queue is emptied, as the silence rule's end did before the net. Nothing when the call ended
        or the continuation is no longer the link's."""
        with self._net_lock:
            if self._continuation is not c:
                return
            c.state = _Continuation.CLOSED
            self._listen_until = None
            self._listening = False
            while not self._incoming.empty():
                self._incoming.get_nowait()
        if not c.stop.is_set() and c.error is None and not self._ended.is_set():
            log.info("end of turn (%s rule): no speech within %.1fs of the turn end; the ear closed",
                     c.rule, c.window)

    def resolve_continuation(self, op: str, *, own: bool) -> bool:
        """Before `op` plays anything or opens the ear (docs/DESIGN_TURN_TAKING.md 4.3), and in the
        reply whose turn continued before it returned (op SAME_REPLY, path A). No open continuation:
        False at once. Otherwise it waits until the watch is done (the window passed, or his speech
        already continued) and takes the outcome. `own` and continued: True, TURN_RESUMED_EVENT, and
        the next record(resume=True) starts on the carried frames; the op plays nothing of its own
        (the watch already queued the ear-open beep). `own` False (another session's op: his words
        were for the session that listened) stops the watch and drops the turn unread. Else False and
        CONTINUATION_DROPPED_EVENT; the watch has closed the ear. Raises CallEnded, or the watch's
        failure."""
        if self._carried is not None and self._continuation is None:
            # a previous op resolved a continued turn and failed before it heard the rest: its
            # frames are not this op's turn; recorded and dropped, never replayed
            with self._net_lock:
                self._carried = None
                self._listen_until = None
                self._listening = False
                while not self._incoming.empty():
                    self._incoming.get_nowait()
            self._event(CONTINUATION_DROPPED_EVENT, waited_ms=0, op=op, own=own, reason="op_failed", rule=None)
            log.warning("end of turn: a continued turn was never heard (the op that resolved it failed); "
                        "%s drops it", op)
        c = self._continuation
        if c is None:
            return False
        t_wait = time.monotonic()
        if not own:
            c.stop.set()
        while not c.done.wait(0.05):
            if self._ended.is_set():
                # the watch sees _ended within one 50 ms read; wait for it, so its VAD is not
                # running when the next call's capture starts (one shared Silero model)
                c.done.wait(STREAM_STEP_TIMEOUT)
                break
        with self._net_lock:
            if self._continuation is not c or self._ended.is_set():
                raise CallEnded(f"the Telegram call ended before {op}")
            self._continuation = None
            waited_ms = round((time.monotonic() - t_wait) * 1000)
            if c.error is not None or not own:   # the turn is dropped: the ear closes if still open
                self._carried = None
                self._listen_until = None
                self._listening = False
                while not self._incoming.empty():
                    self._incoming.get_nowait()
            elif c.state == _Continuation.CONTINUED:
                self._event(TURN_RESUMED_EVENT, op=op, rule=c.rule, waited_ms=waited_ms)
                log.info("end of turn: %s hears the rest of his turn (waited %d ms)", op, waited_ms)
                return True
        if c.error is not None:
            self._event(CONTINUATION_DROPPED_EVENT, waited_ms=waited_ms, op=op, own=own, reason="watch_failed",
                        rule=c.rule, error=f"{type(c.error).__name__}: {c.error}")
            raise RuntimeError(f"the end-of-turn continuation watch failed: {type(c.error).__name__}: "
                               f"{c.error}") from c.error
        reason = "no_speech" if own else "other_session"
        self._event(CONTINUATION_DROPPED_EVENT, waited_ms=waited_ms, op=op, own=own, reason=reason, rule=c.rule,
                    continued=c.state == _Continuation.CONTINUED)
        log.info("end of turn: %s; %s runs (waited %d ms)", f"no speech within {c.window:.1f}s of the turn end"
                 if own else "another session's op", op, waited_ms)
        return False
