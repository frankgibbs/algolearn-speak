"""The speak daemon (docs/DESIGN_REMOTE_DAEMON.md): one per LAN, on patrick, in a
container on GPU0.

`speak-telegram` (this module's `main`) owns the algolearn.ai Telegram login and
the call (speak_telegram.TelegramLink), Kokoro and Whisper (speak_engines), the
one audio lock, and all of the tool logic. It listens on TCP 0.0.0.0:8765. Every
Claude Code session on every LAN computer runs the thin MCP client
(speak_server.py), which sends one request per tool call over the framing in
speak_protocol.py. Only text crosses the wire; audio never leaves this process.

Tool ops (`speak`, `listen`, `converse`, `call`, `hang_up`) wait in a FIFO for the
audio lock, get `{"ok": true, "phase": "started"}` the moment they hold it, then
their final reply. Quick ops (`ping`, `status`, `debug`, `set_debug`, and the
persona ops) never touch the lock, so they answer while a call is ringing or connected.

Personas (docs/DESIGN_PERSONAS.md, owner decisions 2026-10-22): every project speaks as
a persona (a name, a voice blend, a speed, a pulse colour and a personality) kept in the PersonaStore
(speak_personas.py, the file SPEAK_PERSONAS_FILE on the speak_state volume). Before the
lock, a project with no persona is assigned to the house persona, and a speak, converse
or call whose persona_seen is stale (the project moved to another persona, or its
persona's name or personality changed) is refused with the persona block, so nothing is
spoken or dialed in words written for another persona. A voice or speed change never
refuses a turn: it is applied per sentence.

Missed calls (owner decision 2026-11-02): every call comes from one Telegram account, so
each call's events and log lines name the caller (persona, project, session id), and a call
that was not answered, was busy, or that the owner hung up during the greeting puts its
session on the MissedCalls list (the file SPEAK_MISSED_CALLS_FILE on the speak_state volume),
"who is still waiting on the owner". The session leaves it the next time it talks with the
owner on a connected call. The list is the quick op `missed_calls` and GET /missed-calls on
port 9000.

A second listener on HTTP 0.0.0.0:9000 replaces the retired whisper-service with
its API (owner decision 2026-10-16): `POST /` takes raw 16 kHz mono int16 PCM and
returns `{"text": ...}`, `GET /health` returns `{"status": "ok", "model", "device"}`.
It reuses the loaded Whisper engine, and every transcription waits in the same FIFO
audio lock as the tool ops (status shows it as `transcribe (<ip>)`), so inference
never overlaps call audio.

Single instance: the TCP bind is the guard (a second daemon gets EADDRINUSE),
and compose's fixed container_name refuses a second container.

A call that was answered but whose media connection failed ends that call
attempt only: the caller gets `answered but audio failed to connect: <error>`,
the call is torn down (leave_call, phone.discardCall) and the daemon keeps
running for the next call (2026-12-03; it used to exit 1 and wait out a full
model reload under compose's restart policy).

A native crash (SIGSEGV, SIGABRT, ...) in ntgcalls, torch or ctranslate2 dumps every
Python thread's stack to stderr before the process dies with the signal (exit
139 for SIGSEGV), so `docker logs speak-telegram` shows what each thread was
doing: the telegram-loop thread (pump, record, play) or a request thread inside
Engines.synthesize_segments/synthesize/transcribe or the Silero VAD.

No fallbacks: every setting is required, a model or login failure stops the
daemon before the port is bound, and every failure raises.
"""

from __future__ import annotations

import dataclasses
import datetime
import faulthandler
import io
import json
import logging
import math
import os
import re
import secrets
import select
import signal
import socket
import socketserver
import sys
import threading
import time
import warnings
import zoneinfo
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable
from urllib.parse import urlsplit

import numpy as np
from scipy.io import wavfile

import speak_mood as mood
import speak_protocol as proto
import speak_speakers as spk
import speak_telegram as tg
from speak_engines import (SPEAKER_MODEL, SPEAKER_REVISION, STT_RATE, TTS_RATE, WHISPER_DEVICE, Engines, Voice,
                           parse_turn_model, split_sentences)
from speak_personas import PersonaStore
from speak_tone import chime_pcm, cue_pcm, switch_pcm


def ear_open_pcm() -> np.ndarray:
    """The ear-open beep (TTS_RATE): before every capture, and when a turn the model ended
    continues (DECISION (Frank, 2026-12-05), docs/DESIGN_TURN_TAKING.md 4.4)."""
    return cue_pcm(880.0, 0.5, 0.5, 0.2)

log = logging.getLogger("speak.daemon")

LOG_FORMAT = "%(asctime)s %(name)s %(levelname)s %(message)s"
LOG_RING_SIZE = 2000
MAX_DEBUG_LINES = 1000
DEBUG_LOGGERS = ("speak", "pytgcalls", "ntgcalls", "telethon")   # ntgcalls' native C++ log has no Python hook
REQUIRED_TELEGRAM_ENV = ("TELEGRAM_API_ID", "TELEGRAM_API_HASH", "TELEGRAM_SESSION", "TELEGRAM_CALL_TARGET")
REQUIRED_SPEAK_ENV = ("SPEAK_KOKORO_MODEL", "SPEAK_VOICE", "SPEAK_SPEED", "SPEAK_WHISPER_MODEL",
                      "SPEAK_LANGUAGE", "SPEAK_QUIET_HOURS", "SPEAK_HOLD_PHRASE", "SPEAK_RESUME_PHRASES",
                      "SPEAK_INTERRUPT_PHRASE",
                      "SPEAK_PERSONAS_FILE", "SPEAK_MISSED_CALLS_FILE", "SPEAK_VOICEPRINT_FILE", "SPEAK_PULSE_TARGET",
                      "SPEAK_REPLY_CLIPS_DIR", "SPEAK_REPLY_CLIPS_MAX_MB", "SPEAK_MOOD_BASELINE_FILE",
                      "SPEAK_MOOD_TURNS_FILE", "SPEAK_END_OF_TURN_MODEL", "SPEAK_END_OF_TURN_BEAT",
                      "SPEAK_END_OF_TURN_THRESHOLD", "TZ")
END_OF_TURN_MIN_BEAT = 0.1   # seconds: the turn model needs some silence to judge (design 4.1)
BIND_HOST = "0.0.0.0"   # open to the LAN by design (owner decision 4); no auth, no TLS
WHISPER_HTTP_PORT = 9000   # the retired whisper-service's port, so its clients need no change
TRANSCRIBE_TOOL = "transcribe"   # how status names an HTTP transcription holding the audio lock
SESSION_SWITCH_EVENT = "session_switch"   # call_debug: a switch of session was announced on the call
PERSONA_REFUSED_EVENT = "persona_refused"   # call_debug: a stale persona_seen was refused before the lock
# call_debug: call() returned or raised without dialing (owner decision 2026-10-23), and its reasons.
CALL_REFUSED_EVENT = "call_refused"
REFUSED_QUIET_HOURS, REFUSED_EMPTY_GREETING, REFUSED_SHORT_GREETING = "quiet_hours", "empty_greeting", "greeting_too_short"
# The floor (docs/DESIGN_FLOOR.md, owner decisions 2026-10-20): call_debug events and the
# floor_release reasons.
FLOOR_TAKE_EVENT, FLOOR_RELEASE_EVENT = "floor_take", "floor_release"
FLOOR_SPEAK, FLOOR_IDLE, FLOOR_HANG_UP = "speak", "idle", "hang_up"
FLOOR_HOLD_EXPIRED, FLOOR_CLIENT_LEFT = "hold_expired", "client_left"
# The daemon ends the call after a sign-off with nobody else queued (owner decision
# 2026-10-28, docs/DESIGN_FLOOR.md): call_debug events.
SIGNOFF_HANGUP_EVENT, SIGNOFF_HANGUP_FAILED_EVENT = "signoff_hangup", "signoff_hangup_failed"
# Missed calls (owner decision 2026-11-02): the call() outcomes that put the calling session on
# the list. HUNG_UP (another session's hang_up ended the ring) and an audio failure (the owner
# answered) are not misses.
MISSED_OUTCOMES = frozenset({tg.NOT_ANSWERED, tg.BUSY, tg.HUNG_UP_DURING_GREETING})
MISSED_FILE_VERSION = 1
MISSED_FIELDS = ("session_id", "project", "persona", "time", "first_time", "outcome", "missed")
# A switch caused by a bare listen says this after the project name (owner decision 2026-10-20):
# the ear opens right after, so a name alone would give the owner no context.
SWITCH_LISTEN_SUFFIX = ", still listening"
MAX_TRANSCRIBE_SECONDS = 15 * 60   # owner decision 2026-10-16: the longest audio port 9000 accepts
MAX_BODY_BYTES = MAX_TRANSCRIBE_SECONDS * STT_RATE * np.dtype(np.int16).itemsize   # 28,800,000: mono int16 PCM
# Port 9000's per-recv socket timeout. A LAN upload's gaps are milliseconds, and the
# known client (httpx) drops an idle pooled connection after 5 s, so it always closes
# first; an idle keep-alive or slowloris connection is closed after this.
HTTP_TIMEOUT_SECONDS = 30


# ------------------------------------------------------------------ errors

class NoSpeech(TimeoutError):
    """listen: nobody spoke within start_timeout_seconds. The only error sent as KIND_TIMEOUT,
    so the client never mistakes any other timeout for "no speech"."""


class CallEndedError(RuntimeError):
    """The call this session was using is no longer connected: call back. Sent as KIND_CALL_ENDED."""


class PersonaRefused(ValueError):
    """speak, converse or call from a session that has not seen its project's current persona,
    name and personality (the key "<id>:<words_revision>", docs/DESIGN_PERSONAS.md 4.7):
    refused before the lock, nothing spoken or dialed. Sent as
    KIND_VALUE with the persona block (REPLY_PERSONA)."""

    def __init__(self, message: str, block: dict) -> None:
        super().__init__(message)
        self.block = block


# ------------------------------------------------------------------ settings

_QUIET_RE = re.compile(r"^(\d{2}):(\d{2})-(\d{2}):(\d{2})$")


def parse_quiet_hours(window: str) -> tuple[int, int]:
    """`HH:MM-HH:MM` -> (start, end) in minutes after midnight. May wrap midnight."""
    m = _QUIET_RE.match(window)
    if not m:
        raise RuntimeError(f"SPEAK_QUIET_HOURS={window!r} is not HH:MM-HH:MM")
    sh, sm, eh, em = (int(g) for g in m.groups())
    if sh > 23 or eh > 23 or sm > 59 or em > 59:
        raise RuntimeError(f"SPEAK_QUIET_HOURS={window!r} has an out-of-range time")
    start, end = sh * 60 + sm, eh * 60 + em
    if start == end:
        raise RuntimeError(f"SPEAK_QUIET_HOURS={window!r} is an empty window")
    return start, end


def in_quiet_hours(window: tuple[int, int], now: datetime.time) -> bool:
    start, end = window
    t = now.hour * 60 + now.minute
    if start < end:
        return start <= t < end
    return t >= start or t < end  # wraps midnight


def normalize_phrase(text: str) -> str:
    """For the hold/resume match (docs/DESIGN_INTERRUPT.md section 4.2): lowercase, every
    character but letters, digits and apostrophes becomes a space, spaces collapse. Whisper's
    "Hold on." and the setting "hold on" both become "hold on"."""
    return " ".join(re.sub(r"[^a-z0-9']+", " ", text.lower()).split())


def parse_phrases(hold: str, resume: str, interrupt: str) -> dict[str, str]:
    """SPEAK_HOLD_PHRASE, SPEAK_RESUME_PHRASES (comma-separated, any number) and
    SPEAK_INTERRUPT_PHRASE -> {normalized phrase: command} (docs/DESIGN_REMOTE_DAEMON.md
    section 15). Every phrase must still say something once normalized, and no two may
    normalize alike, whatever their commands."""
    entries = [("SPEAK_HOLD_PHRASE", hold, proto.CMD_HOLD)]
    entries += [("SPEAK_RESUME_PHRASES", raw, proto.CMD_RESUME) for raw in resume.split(",")]
    entries.append(("SPEAK_INTERRUPT_PHRASE", interrupt, proto.CMD_INTERRUPT))
    phrases: dict[str, str] = {}
    names: dict[str, str] = {}
    for name, raw, command in entries:
        value = normalize_phrase(raw)
        if not value:
            raise RuntimeError(f"{name} has a phrase with no letters or digits ({raw!r})")
        if value in phrases:
            raise RuntimeError(f"{names[value]} and {name} both have the phrase {value!r}")
        phrases[value], names[value] = command, name
    return phrases


def _require_env(names: tuple[str, ...]) -> dict[str, str]:
    env = {name: os.environ.get(name, "") for name in names}
    missing = [name for name, value in env.items() if not value]
    if missing:
        raise RuntimeError(f"required environment variables are not set: {', '.join(missing)}")
    return env


def load_settings() -> dict:
    """SPEAK_* and TZ from the compose environment block. All required, no defaults. TZ must
    name a zone in the image's tzdata: glibc would silently run a TZ it cannot find as UTC,
    which would move quiet hours by seven or eight hours."""
    env = _require_env(REQUIRED_SPEAK_ENV)
    try:
        tz = zoneinfo.ZoneInfo(env["TZ"])
    except (zoneinfo.ZoneInfoNotFoundError, ValueError) as e:
        raise RuntimeError(f"TZ={env['TZ']!r} is not a zone in this image's tzdata: {e}") from None
    try:
        speed = float(env["SPEAK_SPEED"])
    except ValueError:
        raise RuntimeError(f"SPEAK_SPEED={env['SPEAK_SPEED']!r} is not a number") from None
    if not proto.PERSONA_SPEED_MIN <= speed <= proto.PERSONA_SPEED_MAX:   # the speed every new persona starts with
        raise RuntimeError(f"SPEAK_SPEED={speed} must be from {proto.PERSONA_SPEED_MIN} to {proto.PERSONA_SPEED_MAX}")
    try:
        clips_max_mb = int(env["SPEAK_REPLY_CLIPS_MAX_MB"])
    except ValueError:
        raise RuntimeError(f"SPEAK_REPLY_CLIPS_MAX_MB={env['SPEAK_REPLY_CLIPS_MAX_MB']!r} is not a whole number") from None
    try:
        parse_turn_model(env["SPEAK_END_OF_TURN_MODEL"])
    except ValueError as e:
        raise RuntimeError(f"SPEAK_END_OF_TURN_MODEL: {e}") from None
    try:
        beat = float(env["SPEAK_END_OF_TURN_BEAT"])
        threshold = float(env["SPEAK_END_OF_TURN_THRESHOLD"])
    except ValueError:
        raise RuntimeError(f"SPEAK_END_OF_TURN_BEAT={env['SPEAK_END_OF_TURN_BEAT']!r} and SPEAK_END_OF_TURN_THRESHOLD="
                           f"{env['SPEAK_END_OF_TURN_THRESHOLD']!r} must be numbers") from None
    # The model scores inside the silence the 2 s rule waits out (design 4.1): a beat at or past it never scores.
    # At or over the pre-roll (0.5 s): the frames a continued turn carries from before the end are
    # then all silence, so path A's joined audio never holds a word twice (design 4.3).
    if not max(END_OF_TURN_MIN_BEAT, tg.PRE_ROLL_SECONDS) <= beat < proto.LISTEN_SILENCE_SECONDS:
        raise RuntimeError(f"SPEAK_END_OF_TURN_BEAT={beat} must be at least "
                           f"{max(END_OF_TURN_MIN_BEAT, tg.PRE_ROLL_SECONDS)} s (the pre-roll) and under "
                           f"the {proto.LISTEN_SILENCE_SECONDS} s silence rule")
    if not 0.0 < threshold <= 1.0:
        raise RuntimeError(f"SPEAK_END_OF_TURN_THRESHOLD={threshold} must be above 0 and at most 1")
    return {**env, "SPEAK_SPEED": speed, "SPEAK_END_OF_TURN_BEAT": beat, "SPEAK_END_OF_TURN_THRESHOLD": threshold, "SPEAK_REPLY_CLIPS_MAX_MB": clips_max_mb, "tz": tz, "quiet_window": parse_quiet_hours(env["SPEAK_QUIET_HOURS"]),
            "phrases": parse_phrases(env["SPEAK_HOLD_PHRASE"], env["SPEAK_RESUME_PHRASES"],
                                     env["SPEAK_INTERRUPT_PHRASE"]),
            "pulse_target": tg.parse_pulse_target(env["SPEAK_PULSE_TARGET"])}


def load_env() -> dict[str, str]:
    """TELEGRAM_* from the environment (compose `env_file: .env`); a missing one stops the daemon."""
    return _require_env(REQUIRED_TELEGRAM_ENV)


# ------------------------------------------------------------------ debug support

class LogRing(logging.Handler):
    """Keeps the last LOG_RING_SIZE formatted log lines in memory for the `debug` op."""

    def __init__(self, size: int = LOG_RING_SIZE) -> None:
        super().__init__()
        self.setFormatter(logging.Formatter(LOG_FORMAT))
        self._lines: deque[str] = deque(maxlen=size)

    def emit(self, record: logging.LogRecord) -> None:
        self._lines.append(self.format(record))

    def tail(self, n: int) -> list[str]:
        return list(self._lines)[-n:]


class DebugControl:
    """Runtime switch for DEBUG logging of this daemon and the call libraries, plus the log ring.
    Setting a named logger's level (NOTSET to undo) is all it takes: the handlers on the root
    logger have no level of their own, so no restart is needed."""

    def __init__(self) -> None:
        self.ring = LogRing()
        self.enabled = False
        self._previous: dict[str, int] = {}

    def install(self) -> None:
        logging.getLogger().addHandler(self.ring)

    def set(self, enabled: bool) -> None:
        for name in DEBUG_LOGGERS:
            lg = logging.getLogger(name)
            if enabled:
                if not self.enabled:
                    self._previous[name] = lg.level
                lg.setLevel(logging.DEBUG)
            elif name in self._previous:
                lg.setLevel(self._previous.pop(name))
        self.enabled = enabled
        log.warning("debug logging %s", "ON" if enabled else "OFF")


# ------------------------------------------------------------------ the audio lock

class _Ticket:
    """One queued acquire: the session id of its op, or None for an HTTP transcription, and
    `client_left`, the non-blocking probe of its client's socket (None: no probe, the op
    counts as present). Compared by identity (deque.remove)."""

    __slots__ = ("session_id", "client_left")

    def __init__(self, session_id: str | None, client_left: Callable[[], bool] | None) -> None:
        self.session_id = session_id
        self.client_left = client_left


class AudioLock:
    """Ticket lock (design section 4.3): every tool op from every session on every computer
    queues here and never gets rejected, with the floor (docs/DESIGN_FLOOR.md, owner
    decisions 2026-10-20). The session that last played audio on the call holds the floor;
    while the floor is live, the free lock goes only to its ops (and to HTTP transcriptions,
    which carry no session), in arrival order; every other session keeps waiting. Without a
    live floor: plain FIFO. The floor lapses `idle_seconds` after the holder's last op
    released the lock; no timer thread: a waiter that is not eligible waits until that
    deadline, and the first thread that finds it past records the lapse and wakes the rest.
    `record_event` is the call's event log (link.record_event): FLOOR_TAKE_EVENT and
    FLOOR_RELEASE_EVENT."""

    def __init__(self, record_event: Callable[..., None], idle_seconds: float = proto.FLOOR_IDLE_SECONDS) -> None:
        self._cond = threading.Condition()
        self._queue: deque[_Ticket] = deque()
        self._held = False
        self._current: str | None = None
        self._record_event = record_event
        self._idle_seconds = idle_seconds
        self._floor: Speaker | None = None
        self._floor_since = 0.0
        self._idle_deadline: float | None = None   # None while the holder's op runs
        self._current_session: str | None = None   # the session of the op holding the lock
        self._closed = False   # close(): the daemon is going away, plain FIFO from then on

    def acquire(self, tool: str, peer: str, speaker: Speaker | None,
                client_left: Callable[[], bool] | None = None) -> None:
        """`speaker` is the tool op's validated identity; None only for an HTTP transcription
        (owner decision 8: it skips the floor and waits only for the op holding the lock).
        `client_left` is a non-blocking probe of the op's client socket (the handler passes
        _peer_left on its socket); yield_floor calls it under the condition to skip queued
        ops whose client has gone (owner decision 2026-10-28). None: no probe."""
        ticket = _Ticket(None if speaker is None else speaker.session_id, client_left)
        with self._cond:
            self._lapse_if_due()
            self._queue.append(ticket)
            if self._floor is not None and ticket.session_id == self._floor.session_id:
                # The holder is active from the moment its op arrives, not when it gets the
                # lock: an op holding the lock past the deadline (a long transcription) must
                # not let the floor lapse under the holder's queued op.
                self._idle_deadline = None
            try:
                while True:
                    self._lapse_if_due()
                    if not self._held and self._first_eligible() is ticket:
                        break
                    if self._floor is not None and self._idle_deadline is not None:
                        self._cond.wait(self._idle_deadline - time.monotonic())
                    else:
                        self._cond.wait()
            except BaseException:
                self._queue.remove(ticket)   # never strand a ticket that would block the queue
                floor = self._floor
                if (floor is not None and ticket.session_id == floor.session_id
                        and self._current_session != floor.session_id
                        and not any(t.session_id == floor.session_id for t in self._queue)):
                    # Its arrival stopped the idle count; with no other op of the holder's
                    # queued or running, nothing would restart it and the floor would stick.
                    self._idle_deadline = time.monotonic() + self._idle_seconds
                self._cond.notify_all()
                raise
            self._queue.remove(ticket)
            self._held = True
            self._current = f"{tool} ({peer})"
            self._current_session = ticket.session_id
            if self._floor is not None and ticket.session_id == self._floor.session_id:
                self._idle_deadline = None   # the holder is active again

    def release(self) -> None:
        """The holder's op releasing starts the idle count; a transcription's (no session)
        or another session's leaves the deadline as it was."""
        with self._cond:
            if not self._held:
                raise RuntimeError("audio lock released while not held")
            if self._floor is not None and self._current_session == self._floor.session_id:
                self._idle_deadline = time.monotonic() + self._idle_seconds
            self._held = False
            self._current = None
            self._current_session = None
            self._cond.notify_all()

    def take_floor(self, speaker: Speaker) -> None:
        """The session that just played audio on the call (SpeakService._take_turn, an
        answered call) holds the floor. By the current holder: no change, no event. Only the
        op holding the lock may take it, as `speaker`."""
        with self._cond:
            if not self._held or self._current_session != speaker.session_id:
                raise RuntimeError(f"take_floor by {speaker.project!r} without holding the audio lock as that session")
            self._lapse_if_due()
            if self._floor is not None and self._floor.session_id == speaker.session_id:
                return
            previous = self._floor
            self._floor = speaker
            self._floor_since = time.monotonic()
            self._idle_deadline = None
            self._record_event(FLOOR_TAKE_EVENT, project=speaker.project,
                               from_project=None if previous is None else previous.project)
            log.info("floor: %r takes it (from %r)", speaker.project, None if previous is None else previous.project)

    def yield_floor(self, speaker: Speaker, reason: str) -> int | None:
        """Clears the floor when `speaker` holds it; the release() that follows then wakes
        the queue in plain FIFO order. Not the holder (or no floor): nothing to yield, None.
        After a yield, returns how many tool ops (tickets with a session) are queued at that
        moment whose client is still there; HTTP transcriptions (no session) are not counted,
        and neither is a ticket whose `client_left` probe says its client has gone (owner
        decision 2026-10-28: such an op would only be skipped once it reached the lock). The
        probe (_peer_left: select with a zero timeout, then a MSG_PEEK) never blocks. The
        count and the clear happen under one hold of the condition while the caller's op
        still holds the audio lock, so no queued op can take the lock between them
        (SpeakService.speak's sign-off hang-up relies on it, owner decision 2026-10-28)."""
        with self._cond:
            if self._floor is None or self._floor.session_id != speaker.session_id:
                return None
            self._clear_floor(reason)
            return sum(1 for t in self._queue
                       if t.session_id is not None and not (t.client_left is not None and t.client_left()))

    def close(self) -> None:
        """The daemon is restarting or stopping: the floor no longer orders the queue, so
        every queued op reaches the lock in arrival order and gets the "restarting" refusal
        at once instead of waiting out the idle time. No floor event: nothing yields it."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def snapshot(self) -> tuple[bool, str | None, int]:
        with self._cond:
            return self._held, self._current, len(self._queue)

    # -- under self._cond

    def _first_eligible(self) -> _Ticket | None:
        """The first ticket that may take the free lock: with a live floor, the holder's own
        and every transcription's; without one, or once closed, the head of the queue."""
        for ticket in self._queue:
            if self._closed or self._floor is None or ticket.session_id is None or ticket.session_id == self._floor.session_id:
                return ticket
        return None

    def _lapse_if_due(self) -> None:
        """A floor past its idle deadline lapses here, observed by whichever thread looks
        first (a waiter woken by its timed wait, a later acquire or take_floor)."""
        if (self._floor is not None and self._idle_deadline is not None
                and time.monotonic() >= self._idle_deadline):
            self._clear_floor(FLOOR_IDLE)
            self._cond.notify_all()

    def _clear_floor(self, reason: str) -> None:
        floor = self._floor
        self._floor = None
        self._idle_deadline = None
        self._record_event(FLOOR_RELEASE_EVENT, project=floor.project, reason=reason,
                           held_s=round(time.monotonic() - self._floor_since, 1), waiting=len(self._queue))
        log.info("floor: %r releases it (%s), %d waiting", floor.project, reason, len(self._queue))


# ------------------------------------------------------------------ missed calls

class MissedCalls:
    """The unreturned missed calls (owner decision 2026-11-02): one entry per client session
    whose call was not answered, was busy, or was hung up during the greeting, kept until
    that session next talks with the owner on a connected call. No time window: the list is
    "who is still waiting on the owner".

    Keyed by session id, not project: several sessions share a project (one folder), so a
    project key would let one session's conversation clear another's missed call. The id
    is generated once per client process (speak_server.init_identity), so it survives a
    context summary but not a client restart; an entry from a session that has since gone
    stays until removed by hand from the file.

    Entry: {"session_id", "project", "persona" (the name the call was placed as), "time" (the
    latest miss, local ISO), "first_time", "outcome" (the latest call() outcome), "missed"
    (misses since the session last talked with the owner)}. Persisted as JSON
    {"version": 1, "missed": [entries]} with the persona store's atomic write (<file>.tmp,
    fsync, os.replace, directory fsync); a missing file starts the list empty and is
    created, an unreadable or malformed one stops the daemon. Thread-safe: tool ops write
    it under the audio lock, quick ops and the HTTP API read it without."""

    def __init__(self, path: str, tz: datetime.tzinfo, entries: dict[str, dict]) -> None:
        self.path = path
        self.tz = tz
        self._entries = entries
        self._lock = threading.Lock()

    @classmethod
    def open(cls, path: str, tz: datetime.tzinfo) -> "MissedCalls":
        directory = os.path.dirname(path) or "."
        if not os.path.isdir(directory):
            raise RuntimeError(f"SPEAK_MISSED_CALLS_FILE {path!r}: directory {directory!r} does not exist")
        if not os.path.exists(path):
            store = cls(path, tz, {})
            store._write({})
            log.info("missed calls: %s did not exist; created empty", path)
            return store
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or data.get("version") != MISSED_FILE_VERSION or not isinstance(
                data.get("missed"), list):
            raise RuntimeError(f"missed calls file {path!r} is not version {MISSED_FILE_VERSION} "
                               f"{{\"version\", \"missed\": [...]}}: {data!r}")
        entries: dict[str, dict] = {}
        for entry in data["missed"]:
            if not isinstance(entry, dict) or set(entry) != set(MISSED_FIELDS):
                raise RuntimeError(f"missed calls file {path!r}: bad entry {entry!r} (fields {MISSED_FIELDS})")
            if entry["session_id"] in entries:
                raise RuntimeError(f"missed calls file {path!r}: session {entry['session_id']!r} appears twice")
            entries[entry["session_id"]] = entry
        log.info("missed calls: %d unreturned in %s", len(entries), path)
        return cls(path, tz, entries)

    def _write(self, entries: dict[str, dict]) -> None:
        """Atomic write, then the swap: memory changes only once the file has."""
        tmp = self.path + ".tmp"
        body = {"version": MISSED_FILE_VERSION, "missed": sorted(entries.values(), key=lambda e: e["time"])}
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(body, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)
        self._entries = entries
        fd = os.open(os.path.dirname(self.path) or ".", os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def record(self, caller: tg.Caller, outcome: str) -> dict:
        """The session's call was missed: add it, or update its entry (latest time and outcome,
        one more miss). Returns the entry."""
        if outcome not in MISSED_OUTCOMES:
            raise ValueError(f"{outcome!r} is not a missed-call outcome")
        now = datetime.datetime.now(self.tz).isoformat(timespec="seconds")
        with self._lock:
            entries = {k: dict(v) for k, v in self._entries.items()}
            previous = entries.get(caller.session_id)
            entry = {"session_id": caller.session_id, "project": caller.project, "persona": caller.persona,
                     "time": now, "first_time": previous["first_time"] if previous else now,
                     "outcome": outcome, "missed": previous["missed"] + 1 if previous else 1}
            entries[caller.session_id] = entry
            self._write(entries)
        log.info("missed call recorded for %s: %s (%d unreturned for this session)", caller, outcome,
                 entry["missed"])
        return entry

    def clear(self, speaker: "Speaker", why: str) -> dict | None:
        """The session talked with the owner on a connected call: its entry (if any) is removed
        and returned. No entry: nothing is written."""
        with self._lock:
            if speaker.session_id not in self._entries:
                return None
            entries = {k: dict(v) for k, v in self._entries.items()}
            entry = entries.pop(speaker.session_id)
            self._write(entries)
        log.info("missed call returned for %s (%s, session %s): %s", entry["persona"], speaker.project,
                 speaker.session_id, why)
        return entry

    def list(self) -> list[dict]:
        """The unreturned missed calls, oldest latest-miss first."""
        with self._lock:
            return sorted((dict(e) for e in self._entries.values()), key=lambda e: e["time"])


# ------------------------------------------------------------------ the tools

@dataclasses.dataclass(frozen=True)
class Speaker:
    """The client session a tool op comes from (protocol 3, owner decision 2026-10-20): a
    session id the client generates once per process, and its project, the basename of the
    client's working folder."""
    session_id: str
    project: str


class Session:
    """One request's view of the client session's call expectation (design section 4.4).
    `generation` is the call the session expects, as "<boot>:<link generation>" (None: no
    expectation); the boot id makes a key from before a daemon restart never match a call
    placed after it. `changed` says whether the reply must carry the new value back.
    `speaker` is who sent the request; `switched_from` is set to the previous session's
    project once a switch of session has been announced (the reply then carries it)."""

    def __init__(self, generation: str | None, speaker: Speaker) -> None:
        self.generation = generation
        self.changed = False
        self.speaker = speaker
        self.switched_from: str | None = None
        self.call_ended: str | None = None   # proto.CALL_ENDED_SIGNOFF once the daemon ended the call after a sign-off

    def expect(self, generation: str | None) -> None:
        self.generation = generation
        self.changed = True


CLIP_ACCEPT = frozenset({proto.CMD_INTERRUPT})   # play_clip acts on "let me interrupt" only; "hold on" plays on
CLIP_MIN_RATE, CLIP_MAX_RATE = proto.CLIP_MIN_RATE, proto.CLIP_MAX_RATE


def decode_clip(data: bytes) -> tuple[np.ndarray, int]:
    """A play_clip payload (a WAV file) -> (mono float32 in [-1, 1], its sample rate). PCM
    8/16/24/32-bit or float WAV; mono, or stereo mixed down to mono; CLIP_MIN_RATE..CLIP_MAX_RATE;
    up to proto.MAX_CLIP_SECONDS. Anything else raises ValueError saying what it is."""
    if not data:
        raise ValueError("play_clip carried no WAV file (empty payload)")
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rate, samples = wavfile.read(io.BytesIO(data))
    except Exception as e:   # scipy raises ValueError, or struct/EOF errors on a truncated file
        raise ValueError(f"play_clip payload is not a readable WAV file: {type(e).__name__}: {e}") from e
    for w in caught:   # a data chunk longer than the file: scipy only warns and returns what is there
        if "EOF" in str(w.message):
            raise ValueError(f"play_clip WAV is truncated: {w.message}")
    if not CLIP_MIN_RATE <= rate <= CLIP_MAX_RATE:
        raise ValueError(f"play_clip WAV is {rate} Hz; it must be {CLIP_MIN_RATE} to {CLIP_MAX_RATE} Hz")
    if samples.ndim == 2:
        if samples.shape[1] not in (1, 2):
            raise ValueError(f"play_clip WAV has {samples.shape[1]} channels; it must be mono or stereo")
    elif samples.ndim != 1:
        raise ValueError(f"play_clip WAV has an unexpected shape {samples.shape}")
    kind = samples.dtype
    if kind == np.uint8:
        audio = (samples.astype(np.float32) - 128.0) / 128.0
    elif kind == np.int16:
        audio = samples.astype(np.float32) / 32768.0
    elif kind == np.int32:
        audio = (samples.astype(np.float64) / 2147483648.0).astype(np.float32)
    elif kind in (np.float32, np.float64):
        audio = samples.astype(np.float32)
    else:
        raise ValueError(f"play_clip WAV sample type {kind} is not supported")
    if audio.ndim == 2:
        audio = audio.mean(axis=1, dtype=np.float32)
    if len(audio) == 0:
        raise ValueError("play_clip WAV has no samples")
    if not np.isfinite(audio).all():
        raise ValueError("play_clip WAV has non-finite samples")
    seconds = len(audio) / rate
    if seconds > proto.MAX_CLIP_SECONDS:
        raise ValueError(f"play_clip WAV is {seconds:.1f}s; the limit is {proto.MAX_CLIP_SECONDS:g}s")
    return audio, int(rate)


def _was_interrupted(spoken: "Spoken") -> bool:
    """The owner said "let me interrupt" during this speech (section 15)."""
    return spoken.interruption is not None and spoken.interruption["command"] == proto.INTERRUPTION_INTERRUPTED


@dataclasses.dataclass
class Spoken:
    """What _speak did: the seconds of speech sent, the seconds the owner held it, and,
    when a hold expired or the owner interrupted, the interruption for the reply
    (REPLY_INTERRUPTION; its "command" says which)."""
    seconds: float
    held_seconds: float
    interruption: dict | None = None


class _Segments:
    """Kokoro's (sentence index, audio) segments for one speech, pulled lazily and kept, so
    resuming after a hold replays the cut sentence and anything already made without
    synthesizing it again."""

    def __init__(self, segments) -> None:
        self._it = iter(segments)
        self._cache: list[tuple[int, np.ndarray]] = []
        self._done = False

    def _pull(self) -> tuple[int, np.ndarray] | None:
        if self._done:
            return None
        item = next(self._it, None)
        if item is None:
            self._done = True
            return None
        self._cache.append(item)
        return item

    def from_sentence(self, start: int):
        """Every segment of sentence `start` and after, cached ones first."""
        i = 0
        while True:
            if i < len(self._cache):
                item = self._cache[i]
            else:
                item = self._pull()
                if item is None:
                    return
            i += 1
            if item[0] >= start:
                yield item

    def next_index(self) -> int | None:
        """The sentence of the first segment not yet played after a cut that fell between
        segments (everything queued had played): pulled now. None: nothing is left."""
        item = self._pull()
        return None if item is None else item[0]


class SpeakService:
    """The tool logic moved from speak_server.py, now calling TelegramLink directly.
    Every method runs with the audio lock held; `lock` is that AudioLock, for the floor
    (take_floor where the turn moves, yield_floor where an op gives the floor up)."""

    def __init__(self, link, engines: Engines, personas: PersonaStore, missed: MissedCalls,
                 voiceprints: spk.VoiceprintStore, clips: spk.ReplyClips, mood_tagger: mood.Tagger, settings: dict,
                 lock: AudioLock) -> None:
        self.link = link
        self.engines = engines
        self.personas = personas
        self.missed = missed
        self.voiceprints = voiceprints
        self.clips = clips   # every labelled reply's audio, for recalibration (design 12.8)
        self.mood = mood_tagger   # Frank's baseline and the turn log, for the input mood line (design 13.3)
        self._authenticated_call: str | None = None   # the call key with a verified Frank reply (12.7)
        self.lock = lock
        self.quiet_hours = settings["SPEAK_QUIET_HOURS"]
        self.quiet_window = settings["quiet_window"]
        self.tz = settings["tz"]
        self.phrases: dict[str, str] = settings["phrases"]   # normalized phrase -> CMD_HOLD / CMD_RESUME
        self.boot = secrets.token_hex(4)   # per process: generations restart at 0 after a restart
        # Who played audio to the owner last, and on which call: (call key, Speaker), or None
        # before the first call. Owner decision 2026-10-20: tied to the call, so a new call
        # starts from the session that placed it (its greeting introduced it) and a session's
        # turn on an earlier call is never compared with one on the current call.
        self._turn: tuple[str, Speaker] | None = None
        # The model end of turn (DECISION (Frank, 2026-12-05), docs/DESIGN_TURN_TAKING.md 4.1, 4.3):
        # every turn's capture asks the turn model once its silence reaches the beat; a turn end by
        # either rule opens the net, whose ear-open beep is the one every ear opening plays (4.4).
        self.end_of_turn = tg.EndOfTurn(engines.turn_end, settings["SPEAK_END_OF_TURN_BEAT"],
                                        settings["SPEAK_END_OF_TURN_THRESHOLD"], ear_open_pcm(), TTS_RATE)

    def key(self, generation: int) -> str:
        return f"{self.boot}:{generation}"

    # -- call checks

    def _call_ended(self, sess: Session, tool: str, detail: str) -> CallEndedError:
        """Clears the expectation: the drop is reported once, then the session calls back."""
        sess.expect(None)
        return CallEndedError(f"Telegram call ended during {tool}; call back with the call tool ({detail})")

    def require_call(self, sess: Session, tool: str) -> None:
        """Raise unless a call is connected. Any session that talks on the call expects it
        from then on (the call is shared), so a later drop raises "call ended ... call back"
        in every such session. A call ended by hang_up, from any session, on the owner's
        request, is not a drop."""
        info = self.link.info()
        state = info["state"]
        if state == tg.CONNECTED:
            sess.expect(self.key(info["generation"]))
            return
        if (sess.generation is not None and info["end_reason"] == tg.END_HUNG_UP
                and self.key(info["generation"]) == sess.generation):
            sess.expect(None)   # hung up on request: no call-back
        if sess.generation is not None:
            raise self._call_ended(sess, tool, f"call state is {state}")
        raise RuntimeError(f"{tool} needs a connected Telegram call (call state is {state}); "
                           "place one with the call tool")

    def guard_call(self, sess: Session, tool: str, fn: Callable):
        """A call that is no longer connected when `fn` finishes (or fails) makes the tool
        raise. A transcript captured before the drop is included in the message."""
        try:
            result = fn()
        except Exception as e:
            if self.link.state() != tg.CONNECTED:
                raise self._call_ended(sess, tool, str(e)) from e
            raise
        if self.link.state() != tg.CONNECTED:
            partial = f"transcript before the drop: {result!r}" if isinstance(result, str) else "no transcript"
            raise self._call_ended(sess, tool, f"call state is {self.link.state()}; {partial}")
        return result

    def _after_capture(self, play: Callable[[], object]):
        """A cue played after the owner's words are captured; returns what `play` returns. A call
        that has just ended (the owner said their piece and hung up) makes it fail; the words must
        still be returned, so that failure is skipped here (None) and guard_call then raises "call
        ended" WITH the transcript. Any failure while the call is connected raises."""
        try:
            return play()
        except RuntimeError:
            if self.link.state() != tg.CONNECTED:
                log.info("call ended right after the capture; keeping the words for the drop report")
                return None
            raise

    # -- personas (docs/DESIGN_PERSONAS.md)

    def _voice(self, project: str) -> Voice:
        """The project's persona's voice now: read for each sentence of a speech, so a persona
        change lands on the next sentence synthesized (owner decision 7)."""
        persona = self.personas.persona_of(project)
        return Voice(self.engines.voice_pack(persona.voice), persona.speed)

    # -- the net after a turn end (docs/DESIGN_TURN_TAKING.md 4.3)

    def _continued(self, sess: Session, tool: str) -> bool:
        """Before a voiced op plays anything: did the owner's last turn, ended by either rule,
        continue (his speech started again within the window after the end) after its reply was
        returned? Only the session whose listen it was can continue it; for any other session it
        is dropped unread. True: the link's watch has already queued the ear-open beep (design
        4.4), the op plays nothing of its own, and it hears the rest of his turn with resume=True."""
        key = self.key(self.link.info()["generation"])
        own = (self._turn is not None and self._turn[0] == key
               and self._turn[1].session_id == sess.speaker.session_id)
        return self.guard_call(sess, tool, lambda: self.link.resolve_continuation(tool, own=own))

    def _continued_reply(self, sess: Session, tool: str, text: str, max_seconds: float, silence_seconds: float,
                         start_timeout_seconds: float, reply: dict) -> dict:
        """His turn continued before `text` was played (design 4.3): nothing of it is spoken, the
        reply carries it whole as unspoken (an "interrupted" interruption, during
        DURING_BEFORE_PLAYING) and his continued words, heard with these listen parameters."""
        pieces = split_sentences(self._spoken_text(text))
        box = {"spoken": Spoken(0.0, 0.0, self._interrupted(pieces, 0, proto.DURING_BEFORE_PLAYING))}
        heard = self._keep_unspoken(box, lambda: self.guard_call(
            sess, tool, lambda: self._listen_after_interrupt(max_seconds, silence_seconds, start_timeout_seconds,
                                                             resume=True)))
        return self._interrupt_reply(box["spoken"], heard, reply)

    def _continued_clip(self, sess: Session, tool: str, clip_seconds: float, max_seconds: float,
                        silence_seconds: float, start_timeout_seconds: float, reply: dict) -> dict:
        """His turn continued before a clip was played (design 4.3): the clip is not played and
        the reply carries his continued words, as an interrupt at 0 s marked "continued"."""
        heard = self.guard_call(sess, tool, lambda: self._listen_after_interrupt(
            max_seconds, silence_seconds, start_timeout_seconds, resume=True))
        out = {**reply, "clip_seconds": round(clip_seconds, 2), "played_seconds": 0.0, "interrupted": True,
               proto.REPLY_CONTINUED: True}
        if heard is not None:
            out["text"] = heard
        return out

    # -- session switch (owner decisions 2026-10-20)

    def _take_turn(self, sess: Session, tool: str) -> None:
        """Before a speak/listen/converse plays anything: when the previous audio on this call
        came from another session, announce the switch (the switch cue, then "<persona name>,
        <project name>" in the incoming persona's voice, owner decisions 6 and 13 of
        docs/DESIGN_PERSONAS.md; for a bare listen "..., still listening"), record
        SESSION_SWITCH_EVENT and set sess.switched_from to the previous session's project. The
        first audio on a call from the session that placed it is not a switch (call() makes it
        the call's first turn). The announcement is one plain play, like the greeting and the
        cues: it cannot be held. A call that drops during it
        raises "call ended" and leaves the turn unchanged."""
        key = self.key(self.link.info()["generation"])
        previous = self._turn
        if previous is not None and previous[0] == key and previous[1].session_id != sess.speaker.session_id:
            persona = self.personas.persona_of(sess.speaker.project)
            spoken = f"{persona.name}, {proto.speakable_name(sess.speaker.project)}"
            if tool == "listen":
                spoken += SWITCH_LISTEN_SUFFIX
            voice = Voice(self.engines.voice_pack(persona.voice), persona.speed)
            cue = switch_pcm()
            audio = np.concatenate([cue, self.engines.synthesize(spoken, voice)])
            # The spoken part pulses the case lights; the cue in front of it does not.
            self.guard_call(sess, tool, lambda: self.link.play(audio, TTS_RATE, speech_from=len(cue),
                                                               pulse_colour=persona.pulse_colour))
            self.link.record_event(SESSION_SWITCH_EVENT, tool=tool, from_project=previous[1].project,
                                   to_project=sess.speaker.project, to_persona=persona.name, spoken=spoken,
                                   announce_s=round(len(audio) / TTS_RATE, 2))
            log.info("%s: session switch on call %s, %r -> %r announced", tool, key, previous[1].project,
                     sess.speaker.project)
            sess.switched_from = previous[1].project
        self._turn = (key, sess.speaker)
        self.lock.take_floor(sess.speaker)   # the floor moves with the turn
        self.missed.clear(sess.speaker, f"{tool} on call {key}")   # talking with the owner: no longer waiting

    # -- audio

    def _cue(self, freq_hz: float, seconds: float = 0.12, volume: float = 0.2, lead_silence: float = 0.0) -> None:
        self.link.play(cue_pcm(freq_hz, seconds, volume, lead_silence), TTS_RATE)

    @staticmethod
    def plain(text: str) -> str:
        """Strip the markdown that would otherwise be read aloud."""
        text = re.sub(r"```.*?```", " code block omitted ", text, flags=re.S)
        text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
        text = re.sub(r"[`*_#>|]", "", text)
        return re.sub(r"[ \t]+", " ", text).strip()

    def classify(self, audio: np.ndarray) -> tg.Classified:
        """One watch candidate: Whisper, then an exact match of the WHOLE normalized
        transcript against the command phrases (no names, no fuzzy match, no speaker check;
        docs/DESIGN_INTERRUPT.md section 4.2, docs/DESIGN_REMOTE_DAEMON.md section 15)."""
        text = self.engines.transcribe(audio)
        return tg.Classified(self.phrases.get(normalize_phrase(text)), text)

    def _speak(self, speaker: Speaker, text: str, client_left: Callable[[], bool]) -> Spoken:
        """Stream it: the first Kokoro segment starts playing as soon as it is synthesized,
        and the rest are synthesized while earlier ones play (owner decision 2026-10-16,
        docs/DESIGN_STREAMED_SPEECH.md). While it plays, the owner's audio is watched for
        the hold phrase (docs/DESIGN_INTERRUPT.md, Release 2): "hold on" cuts the speech at
        once and holds (silence out) until "continue", which restarts the cut sentence from
        its beginning. The holds of one speech may add up to HOLD_MAX_SECONDS; then the hold
        has expired and the result carries the interruption (the caller ends the call). A
        hold whose client goes away (`client_left`) ends at once and raises
        (_client_left_during_hold). "let me interrupt", while it plays or is held, ends the
        speech for good (DECISION (Frank, 2026-12-02), docs/DESIGN_REMOTE_DAEMON.md section
        15): the result carries an "interrupted" interruption with what was not said, and the
        caller listens. Returns once all of it has played (or the hold expired, or he
        interrupted), so the listen that follows never overlaps outgoing speech."""
        text = self._spoken_text(text)
        pieces = split_sentences(text)
        # The voice is asked per sentence: a persona change lands on the next sentence, and a
        # sentence replayed after "continue" comes from the cache in the voice it was made in.
        segments = _Segments(self.engines.synthesize_segments(text, lambda: self._voice(speaker.project)))
        start, seconds, held = 0, 0.0, 0.0
        while True:
            # The case lights take the persona's colour at the start of each utterance.
            colour = self.personas.persona_of(speaker.project).pulse_colour
            out = self.link.play_watched(segments.from_sentence(start), TTS_RATE, self.classify,
                                         proto.ACCEPT_PLAYING, colour)
            seconds += out.seconds
            if out.command is None:
                return Spoken(seconds, held)
            cut = out.cut_tag if out.cut_tag is not None else segments.next_index()
            if out.command == proto.CMD_INTERRUPT:
                return Spoken(seconds, held, self._interrupted(pieces, cut, proto.DURING_PLAYING))
            if cut is None:   # held after the last sentence had all been sent: nothing is left to say
                log.info("hold after the whole speech had played; nothing to resume")
                return Spoken(seconds, held)
            t0 = time.monotonic()
            got = self.link.watch_for(proto.HOLD_MAX_SECONDS - held, self.classify, proto.ACCEPT_HELD, client_left)
            held += time.monotonic() - t0
            if got is tg.CLIENT_LEFT:
                self._client_left_during_hold(speaker, held)
            if got is tg.TIMEOUT:
                return Spoken(seconds, held, {
                    "command": proto.INTERRUPTION_HOLD_EXPIRED, "cut_index": cut + 1,
                    "sentence_count": len(pieces), "cut_sentence": pieces[cut],
                    "unspoken": " ".join(pieces[cut:])})
            if got == proto.CMD_INTERRUPT:
                return Spoken(seconds, held, self._interrupted(pieces, cut, proto.DURING_HELD))
            log.info("resumed after %.1fs on hold, at sentence %d of %d", held, cut + 1, len(pieces))
            start = cut

    @staticmethod
    def _interrupted(pieces: list[str], cut: int | None, during: str) -> dict:
        """The "interrupted" interruption: what was not said, from the start of the sentence
        the speech was cut in (`cut`, 0-based; None when every sentence had been sent), and
        whether it came while the speech played or while it was held (`during`)."""
        log.info("interrupted (%s) at sentence %s of %d", during, None if cut is None else cut + 1, len(pieces))
        return {"command": proto.INTERRUPTION_INTERRUPTED, "during": during,
                "cut_index": None if cut is None else cut + 1,
                "sentence_count": len(pieces), "cut_sentence": None if cut is None else pieces[cut],
                "unspoken": "" if cut is None else " ".join(pieces[cut:])}

    def _listen_after_interrupt(self, max_seconds: float, silence_seconds: float,
                                start_timeout_seconds: float, resume: bool = False) -> str | None:
        """The owner said "let me interrupt", or his turn continued (resume, design 4.3): he has
        the turn (section 15). His words, labelled as any reply; None when he said nothing within
        the start timeout (the reply still carries the interruption, so the unsaid text is not lost)."""
        try:
            return self._listen(max_seconds, silence_seconds, start_timeout_seconds, resume=resume)
        except NoSpeech:
            log.info("interrupted, then no speech within %.0fs", start_timeout_seconds)
            return None

    @staticmethod
    def _keep_unspoken(box: dict, fn: Callable):
        """Runs an op's guarded round trip. When it fails after the owner interrupted, the
        unsaid text goes into the error, so the session still has it (section 15)."""
        try:
            return fn()
        except Exception as e:
            spoken = box.get("spoken")
            if spoken is None or not _was_interrupted(spoken):
                raise
            note = f"; the owner had interrupted, not spoken: \"{spoken.interruption['unspoken']}\""
            # The kinds the wire tells apart keep their class (CallEndedError, ValueError,
            # TimeoutError, RuntimeError); any other error becomes a RuntimeError naming it.
            for kind in (CallEndedError, ValueError, TimeoutError, RuntimeError):
                if isinstance(e, kind):
                    raise kind(f"{e}{note}") from e
            raise RuntimeError(f"{type(e).__name__}: {e}{note}") from e

    def _interrupt_reply(self, spoken: Spoken, heard: str | None, reply: dict) -> dict:
        """The reply after "let me interrupt": REPLY_INTERRUPTION, and "text" when he spoke."""
        out = {**reply, proto.REPLY_HELD_SECONDS: round(spoken.held_seconds, 1),
               proto.REPLY_INTERRUPTION: spoken.interruption}
        if heard is not None:
            out["text"] = heard
        return out

    def _spoken_text(self, text: str) -> str:
        """`text` without markdown; raises ValueError when nothing is left to say. Checked
        before a switch announcement too, so an empty speak announces nothing."""
        text = self.plain(text)
        if not text:
            raise ValueError("speak() called with empty text")
        return text

    def _client_left_during_hold(self, speaker: Speaker, held: float) -> None:
        """The request's client went away while the speech was held (its tool call was cancelled
        or its session closed): nobody waits for the reply, so the hold ends now and the lock
        goes to the next request (the handler releases it when this raises). Owner decision
        2026-10-16: the call is NOT hung up; it stays connected. Owner decision 2026-10-20:
        the floor is released at once (FLOOR_CLIENT_LEFT), so the head of the queue goes."""
        self.lock.yield_floor(speaker, FLOOR_CLIENT_LEFT)
        log.warning("the client left during a hold (held %.1fs); ending the hold, the call stays up", held)
        raise RuntimeError(f"the client left during a hold after {held:.0f}s; the hold was ended")

    def _hold_expired(self, sess: Session, tool: str, spoken: Spoken, reply: dict) -> dict:
        """Owner decision 2026-10-16: a hold that reaches HOLD_MAX_SECONDS ends the call. The
        reply says so and carries the unspoken text; the session expects no call afterwards
        (this is not a drop to call back on). If the hang-up itself fails, that failure is
        recorded (hold_expire_hangup_failed) and raised, and the call may still be up. Either
        way the floor is released (FLOOR_HOLD_EXPIRED, owner decision 2026-10-20)."""
        log.info("%s: hold expired after %.0fs; hanging up", tool, spoken.held_seconds)
        try:
            self.link.hang_up()
        except Exception as e:
            self.link.record_event("hold_expire_hangup_failed", tool=tool, error=tg.describe(e))
            raise
        finally:
            sess.expect(None)
            self.lock.yield_floor(sess.speaker, FLOOR_HOLD_EXPIRED)
        return {**reply, proto.REPLY_HELD_SECONDS: round(spoken.held_seconds, 1),
                proto.REPLY_INTERRUPTION: spoken.interruption}

    def _capture(self, max_seconds: float, silence_seconds: float, start_timeout_seconds: float, *,
                 turn: tg.EndOfTurn | None, resume: bool = False) -> tuple[np.ndarray, list[spk.Segment], str]:
        """The ear-open beep, the capture and Whisper: (audio, Whisper's segments, the words).
        Nobody spoke: the low cue and NoSpeech. Speech with no words raises. `turn`: the model
        end of turn, None for a capture that is not a turn (the enrolment); `resume`: the rest of
        a continued turn, whose beep the link's watch queued (design 4.3, 4.4)."""
        audio = self.link.record(max_seconds, silence_seconds, start_timeout_seconds,
                                 None if resume else ear_open_pcm(), TTS_RATE,
                                 turn=turn, resume=resume)
        if audio is tg.TIMEOUT:
            self._cue(330.0)
            raise NoSpeech(f"no speech detected within {start_timeout_seconds:.0f}s")
        segments, text = self._transcribe(audio)
        return audio, segments, text

    def _transcribe(self, audio: np.ndarray) -> tuple[list[spk.Segment], str]:
        """Whisper's segments and words for a capture; speech with no words raises."""
        t0 = time.time()
        segments = [spk.Segment(start, end, text) for start, end, text in self.engines.transcribe_timed(audio)]
        text = "".join(seg.text for seg in segments).strip()
        log.info("listen: %.1fs of audio transcribed in %.1fs: %r", len(audio) / STT_RATE, time.time() - t0, text)
        if not text:
            raise RuntimeError(f"speech was detected ({len(audio) / STT_RATE:.1f}s) but Whisper returned no text")
        return segments, text

    def _rest_of_turn(self, audio: np.ndarray, vad_probs: np.ndarray, max_seconds: float, silence_seconds: float,
                      start_timeout_seconds: float) -> tuple[np.ndarray, np.ndarray] | None:
        """Path A of the net (DECISION (Frank, 2026-12-05), docs/DESIGN_TURN_TAKING.md 4.3): his turn
        continued before this reply was returned. The rest is captured (resume: the watch queued the
        ear-open beep) and appended to the first capture, so Whisper, the label, the mood and the
        clip see one turn: (the whole audio, its per-block VAD probabilities). None when the resumed
        capture heard no speech start (the reply is the first capture alone)."""
        try:
            if not self.link.resolve_continuation(tg.SAME_REPLY, own=True):
                raise RuntimeError("queue_chime found the turn continued, but resolve_continuation did not")
            rest = self.link.record(max_seconds, silence_seconds, start_timeout_seconds, None, TTS_RATE,
                                    turn=self.end_of_turn, resume=True)
        except tg.CallEnded:
            # the words so far are kept for the drop report, as any capture's (_after_capture)
            log.info("call ended during the rest of a continued turn; keeping the first capture's words")
            return None
        if rest is tg.TIMEOUT:
            log.warning("listen: his turn continued, but the resumed capture heard no speech within %.0fs; "
                        "the reply is the first capture", start_timeout_seconds)
            return None
        log.info("listen: his turn continued before the reply returned: %.1fs more, transcribed with the first "
                 "%.1fs as one turn", len(rest) / STT_RATE, len(audio) / STT_RATE)
        return np.concatenate([audio, rest]), np.concatenate([vad_probs, self.link.last_capture_vad()])

    def _listen(self, max_seconds: float, silence_seconds: float, start_timeout_seconds: float,
                resume: bool = False) -> str:
        """The ear-open beep, the capture, Whisper, the rising two-note chime, then the speaker
        label (docs/DESIGN_REMOTE_DAEMON.md section 12): the returned transcript starts with
        "[speaker: ...]" (speak_speakers.label_transcript).

        Owner decisions 2026-10-16: no ear-closed beep and no spoken ack; the rising chime
        is back, played once Whisper has the transcript, so the owner hears "you're done, I
        heard you" (it is distinct from the ear-open beep). record() returns only after its
        ear-open beep has played and the capture is done, and the chime is queued only after
        Whisper. One sound can overlap Whisper: the net's ear-open beep, queued by the link's
        watch the moment his speech resumes after the turn end (design 4.3, 4.4).
        The chime is queued, not waited for (design 14.8), so the speaker check runs while it plays. A call that ends right after the
        capture still has its words transcribed and labelled: the chime's failure on that
        dropped call is skipped (_after_capture) and guard_call then raises "call ended" with
        the transcript. Every listen is a turn: the model end of turn applies (design 4.1);
        `resume` hears the rest of a continued one (4.3)."""
        audio, segments, text = self._capture(max_seconds, silence_seconds, start_timeout_seconds,
                                              turn=self.end_of_turn, resume=resume)
        vad_probs = self.link.last_capture_vad()   # per VAD block of `audio`: the tail diagnostic (design 4.5)
        try:
            # The chime is queued, not waited for (design 14.8): the speaker check runs while it plays.
            # When his turn has already continued (the net, design 4.3 path A) no chime is queued:
            # the rest is heard and the whole turn transcribed again, until a capture ends for good.
            while self._after_capture(lambda: self.link.queue_chime(chime_pcm(), TTS_RATE)):
                whole = self._rest_of_turn(audio, vad_probs, max_seconds, silence_seconds, start_timeout_seconds)
                if whole is not None:
                    audio, vad_probs = whole
                    segments, text = self._transcribe(audio)
            t0 = time.time()
            voiceprints, why = self.voiceprints.current()
            call = self.key(self.link.info()["generation"])
            authenticated = voiceprints is not None and self._authenticated_call == call
            labelled = spk.label_transcript(audio, segments, text, self.engines.embed, voiceprints, why, authenticated)
            # A reply scored as Frank (the label he is shown) authenticates the call (DECISION (Frank,
            # 2026-12-02), design 12.7). Before authentication, labelled Frank means every chunk at
            # ACCEPT; a segment under its own ACCEPT does not withhold it (2026-12-02: that gap left a
            # Frank-labelled reply unauthenticated and the rest of the call unverified). Later replies
            # are still scored: grey-zone and too-short ones read Frank, a chunk or sentence under
            # REJECT reads "not Frank" (DECISION (Frank, 2026-12-02, about 14:45 PT)).
            scored_owner = labelled.label == spk.OWNER and bool(labelled.checks)
            if scored_owner and not authenticated:
                self._authenticated_call = call
                log.info("speaker: call %s authenticated by a Frank reply", call)
            # Verified (stricter): Frank with every check, segments included, at ACCEPT, on an
            # authenticated call too. Recorded with the label and the clip; nothing refines a print
            # (design 12.11).
            verified = scored_owner and all(c["passed"] for c in labelled.checks)
            log.info("listen: speaker %s in %.2fs (authenticated call %s, checks %s)", labelled.label, time.time() - t0,
                     authenticated, list(labelled.checks))
            text, mood_fields = self._read_mood(call, audio, segments, labelled.text, labelled.label)
            self.link.record_event(spk.LABEL_EVENT, label=labelled.label, authenticated=authenticated,
                                   verified=verified, checks=list(labelled.checks), **mood_fields)
            self._keep_clip(call, audio, vad_probs, segments, text, labelled, authenticated, verified, mood_fields)
            self._learn_voice(call, audio, segments)
            return text
        finally:
            # After each reply's processing: hand PyTorch's cached GPU memory back (DECISION
            # (Frank, 2026-12-05)), on a failed label or mood too.
            self.engines.release_reply_memory("reply")

    def _read_mood(self, call: str, audio: np.ndarray, segments: list[spk.Segment], text: str,
                   speaker: str) -> tuple[str, dict]:
        """The reply's mood (DECISION (Frank, 2026-12-02), design 13.3), on the same captured
        audio as the speaker label, and its fields for LABEL_EVENT and the clip: mood, arousal,
        valence, dominance (z-scores) and mood_ms. The mood line is display-only decoration: a
        failure here is logged as a warning and recorded as MOOD_FAILED_EVENT, the line is
        dropped (mood None in the fields) and `text` (the labelled transcript) is returned
        without it; on success it is returned with the line under the speaker line. A scored
        reply is appended to the turn log with `speaker` (design 13.6); a failed write there is
        logged and recorded as MOOD_TURN_FAILED_EVENT and the line is kept."""
        t0 = time.time()
        try:
            reply_mood = mood.read_mood(audio, segments, tg.PRE_ROLL_SECONDS, self.engines.mood_scores,
                                        self.mood.baseline)
            with_line = mood.with_mood(text, reply_mood)
        except Exception as e:
            log.warning("mood: scoring this reply failed; the mood line is dropped: %s: %s", type(e).__name__, e,
                        exc_info=True)
            self.link.record_event(mood.MOOD_FAILED_EVENT, call=call, error=f"{type(e).__name__}: {e}")
            return text, {"mood": None, **{k: None for k in mood.DIMENSIONS}, "mood_ms": None}
        mood_ms = round((time.time() - t0) * 1000, 1)
        log.info("listen: mood %s in %.0f ms (raw %s)", reply_mood.line(), mood_ms, reply_mood.raw)
        if reply_mood.raw is not None:
            try:
                self.mood.turns.record(call, speaker, reply_mood, self.mood.baseline)
            except Exception as e:
                log.exception("mood: logging this reply to the turn log failed")
                self.link.record_event(mood.MOOD_TURN_FAILED_EVENT, call=call, error=f"{type(e).__name__}: {e}")
        return with_line, {**reply_mood.fields(), "mood_ms": mood_ms}

    def _keep_clip(self, call: str, audio: np.ndarray, vad_probs: np.ndarray, segments: list[spk.Segment], text: str,
                   labelled: spk.Labelled, authenticated: bool, verified: bool, mood_fields: dict) -> None:
        """The reply's audio and its scores, kept for recalibrating ACCEPT (DECISION (Frank,
        2026-12-02), design 12.8), with the capture's tail after his last word and the VAD's
        timeline over it (docs/DESIGN_TURN_TAKING.md 4.5). The label is already decided: a
        failed write is logged and recorded as CLIP_FAILED_EVENT, and the transcript is returned
        as labelled."""
        try:
            kept = self.clips.save(audio, segments, skip_seconds=tg.PRE_ROLL_SECONDS, call=call, label=labelled.label, authenticated=authenticated,
                                   verified=verified, checks=labelled.checks, text=text, mood=mood_fields,
                                   vad=spk.VadTrace(vad_probs, tg.VAD_BLOCK, tg.VAD_THRESHOLD, tg.VAD_END_THRESHOLD))
        except Exception as e:
            log.exception("reply clips: keeping this reply's audio failed")
            self.link.record_event(spk.CLIP_FAILED_EVENT, call=call, error=f"{type(e).__name__}: {e}")
            return
        if kept is not None:
            tail = kept.pop("tail_vad")
            log.info("reply clips: kept %s", kept)
            log.info("reply tail: %.2fs after his last word, VAD %s", kept["tail_seconds"], spk.timeline_text(tail))
            self.link.record_event(spk.CLIP_EVENT, call=call, **kept, tail_vad=tail)

    def _learn_voice(self, call: str, audio: np.ndarray, segments: list[spk.Segment]) -> None:
        """Passive enrolment (owner decision 2026-12-02, docs/DESIGN_REMOTE_DAEMON.md 12.6): every
        reply on a call is offered to the voiceprint store, keyed by this call. Before enrolment
        its windows join the pool (and may promote it); after, the store does not use it (no
        print is refined: 12.11). The words and their label are already decided: a failure here (the model, the write)
        is logged and recorded as LEARN_FAILED_EVENT, the reply is not used, and the transcript is
        returned as labelled."""
        t0 = time.time()
        try:
            learned = self.voiceprints.learn(call, lambda: spk.reply_windows(audio, segments, self.engines.embed))
        except Exception as e:
            log.exception("voiceprint: learning from this reply failed; the reply was not used")
            self.link.record_event(spk.LEARN_FAILED_EVENT, call=call, error=f"{type(e).__name__}: {e}")
            return
        if learned is None:
            return
        log.info("voiceprint: %s in %.2fs: %s", learned["action"], time.time() - t0, learned)
        self.link.record_event(spk.LEARN_EVENT, call=call, **learned)
        if learned["action"] == "promoted":
            self.link.record_event(spk.ENROL_EVENT, project=None, source=spk.SOURCE_PASSIVE,
                                   speech_seconds=learned["speech_seconds"], windows=learned["windows"],
                                   calls=learned["calls"], self_scores=learned["self_scores"])

    # -- tool ops (lock held)

    def speak(self, sess: Session, text: str, client_left: Callable[[], bool]) -> dict:
        self.require_call(sess, "speak")
        self._spoken_text(text)
        if self._continued(sess, "speak"):   # his turn went on: nothing is said, he has the turn (design 4.3)
            self._take_turn(sess, "speak")
            return self._continued_reply(sess, "speak", text, proto.LISTEN_MAX_SECONDS, proto.LISTEN_SILENCE_SECONDS,
                                         proto.LISTEN_START_TIMEOUT_SECONDS, {"seconds": 0.0})
        self._take_turn(sess, "speak")
        # Owner decision 2026-10-20: a speak gives up the floor when it ends, however it ends,
        # except when the call ended under it: then the floor stays with this session for the
        # idle window, so it can call back first. A hold that expired or whose client left has
        # already released the floor (FLOOR_HOLD_EXPIRED, FLOOR_CLIENT_LEFT), so the yield
        # below finds nothing to yield.
        # Owner decisions 2026-10-28: when a speak that played through (fully, or held and
        # resumed) releases the floor here (reason FLOOR_SPEAK) and no tool op with a client
        # still there is queued, the daemon ends the call at once (_sign_off_hang_up), still
        # under the audio lock (the handler releases it only after run_locked returns). A
        # speak that raised while the call is up releases the floor and leaves the call up,
        # so the agent can send its sign-off again. The hang-up runs outside any exception
        # handler, so it can never mask or replace a speak error.
        # DECISION (Frank, 2026-12-02), design section 15: "let me interrupt" gives him the turn,
        # so the speak listens with listen's defaults and keeps the floor (no yield, no sign-off
        # hang-up): the session answers him.
        box: dict[str, Spoken] = {}

        def round_trip() -> str | None:
            box["spoken"] = spoken = self._speak(sess.speaker, text, client_left)
            if not _was_interrupted(spoken):
                return None
            return self._listen_after_interrupt(proto.LISTEN_MAX_SECONDS, proto.LISTEN_SILENCE_SECONDS,
                                                proto.LISTEN_START_TIMEOUT_SECONDS)

        try:
            heard = self._keep_unspoken(box, lambda: self.guard_call(sess, "speak", round_trip))
        except CallEndedError:
            raise
        except BaseException:
            if "spoken" not in box or not _was_interrupted(box["spoken"]):
                self.lock.yield_floor(sess.speaker, FLOOR_SPEAK)
            # else: he had the turn (section 15); the floor stays so this session answers him
            raise
        spoken = box["spoken"]
        reply = {"seconds": round(spoken.seconds, 3)}
        if _was_interrupted(spoken):
            return self._interrupt_reply(spoken, heard, reply)   # the floor stays with this session
        if spoken.interruption is not None:
            return self._hold_expired(sess, "speak", spoken, reply)   # yields FLOOR_HOLD_EXPIRED
        waiting = self.lock.yield_floor(sess.speaker, FLOOR_SPEAK)
        if waiting == 0:
            self._sign_off_hang_up(sess)
        return {**reply, proto.REPLY_HELD_SECONDS: round(spoken.held_seconds, 1)}

    def _sign_off_hang_up(self, sess: Session) -> None:
        """Owner decisions 2026-10-28: the speak played through and gave up the floor with no
        other tool op queued, so the daemon ends the call, as a deliberate end like hang_up():
        the session's expectation is cleared (nobody calls back) and the reply carries
        REPLY_CALL_ENDED (run_locked). A queued HTTP transcription does not keep the call up;
        it runs after the hang-up, once the lock is released. Called only after a speak that
        did not raise, so no exception is in flight. If the hang-up fails,
        SIGNOFF_HANGUP_FAILED_EVENT is recorded and that error is the tool's result (the
        call may still be up); the expectation is cleared either way."""
        log.info("speak: sign-off by %r with nobody queued; ending the call", sess.speaker.project)
        try:
            outcome = self.link.hang_up()
        except Exception as e:
            self.link.record_event(SIGNOFF_HANGUP_FAILED_EVENT, project=sess.speaker.project, error=tg.describe(e))
            raise
        finally:
            sess.expect(None)
        sess.call_ended = proto.CALL_ENDED_SIGNOFF
        self.link.record_event(SIGNOFF_HANGUP_EVENT, project=sess.speaker.project, waiting=0, outcome=outcome)

    def listen(self, sess: Session, max_seconds: float, silence_seconds: float, start_timeout_seconds: float) -> dict:
        self.require_call(sess, "listen")
        resume = self._continued(sess, "listen")   # the rest of his turn; resolving it queued the ear-open beep (design 4.4)
        self._take_turn(sess, "listen")
        return {"text": self.guard_call(sess, "listen", lambda: self._listen(
            max_seconds, silence_seconds, start_timeout_seconds, resume=resume))}

    def converse(self, sess: Session, text: str, max_seconds: float, silence_seconds: float,
                 start_timeout_seconds: float, client_left: Callable[[], bool]) -> dict:
        self.require_call(sess, "converse")
        self._spoken_text(text)
        if self._continued(sess, "converse"):   # design 4.3
            self._take_turn(sess, "converse")
            return self._continued_reply(sess, "converse", text, max_seconds, silence_seconds,
                                         start_timeout_seconds, {})
        self._take_turn(sess, "converse")

        box: dict[str, Spoken] = {}

        def round_trip() -> str | None:
            box["spoken"] = spoken = self._speak(sess.speaker, text, client_left)
            if _was_interrupted(spoken):   # he has the turn (section 15)
                return self._listen_after_interrupt(max_seconds, silence_seconds, start_timeout_seconds)
            if spoken.interruption is not None:
                return None   # owner decision 2026-10-16: no listen after an expired hold
            return self._listen(max_seconds, silence_seconds, start_timeout_seconds)

        heard = self._keep_unspoken(box, lambda: self.guard_call(sess, "converse", round_trip))
        spoken = box["spoken"]
        if _was_interrupted(spoken):
            return self._interrupt_reply(spoken, heard, {})
        if spoken.interruption is not None:
            return self._hold_expired(sess, "converse", spoken, {})
        return {"text": heard, proto.REPLY_HELD_SECONDS: round(spoken.held_seconds, 1)}

    def play_clip(self, sess: Session, clip: np.ndarray, rate: int, max_seconds: float, silence_seconds: float,
                  start_timeout_seconds: float) -> dict:
        """A recorded clip (decode_clip's output) played down the call, then the reply heard as
        converse hears it (DECISION Frank, 2026-12-03: to hear TTS samples on the call). Takes
        the turn and keeps the floor as converse does. The clip pulses the case lights in the
        session's persona colour. While it plays only "let me interrupt" is acted on: it cuts the
        clip and he has the turn (his words are heard with this op's listen parameters; none
        within the start timeout leaves "text" out). "hold on" is not acted on: a clip is short,
        and it has no sentences to resume at. Reply {"text", "clip_seconds", "played_seconds",
        "interrupted"}. No speech after a clip that played through raises NoSpeech, as converse."""
        self.require_call(sess, "play_clip")
        clip_seconds = len(clip) / rate
        if self._continued(sess, "play_clip"):   # design 4.3: the clip is not played
            self._take_turn(sess, "play_clip")
            return self._continued_clip(sess, "play_clip", clip_seconds, max_seconds, silence_seconds,
                                        start_timeout_seconds, {})
        self._take_turn(sess, "play_clip")
        box: dict[str, tg.PlayOutcome] = {}

        def round_trip() -> str | None:
            colour = self.personas.persona_of(sess.speaker.project).pulse_colour
            box["out"] = out = self.link.play_watched(iter([("clip", clip)]), rate, self.classify, CLIP_ACCEPT, colour)
            if out.command == proto.CMD_INTERRUPT:
                log.info("play_clip: interrupted after %.1fs of %.1fs", out.seconds, clip_seconds)
                return self._listen_after_interrupt(max_seconds, silence_seconds, start_timeout_seconds)
            if out.command is not None:
                raise RuntimeError(f"play_clip: the watch returned {out.command!r}, which it does not accept")
            return self._listen(max_seconds, silence_seconds, start_timeout_seconds)

        heard = self.guard_call(sess, "play_clip", round_trip)
        out = box["out"]
        reply = {"clip_seconds": round(clip_seconds, 2), "played_seconds": round(out.seconds, 2),
                 "interrupted": out.command == proto.CMD_INTERRUPT}
        if heard is not None:
            reply["text"] = heard
        return reply

    def play_set_item(self, sess: Session, clip: np.ndarray, rate: int, intro: str | None, final: bool,
                      max_seconds: float, silence_seconds: float, start_timeout_seconds: float,
                      client_left: Callable[[], bool]) -> dict:
        """One item of a set of clips played without stopping (DECISION Frank, 2026-12-04,
        docs/DESIGN_REMOTE_DAEMON.md section 17): `intro` (or None) spoken as converse speaks it
        (the persona's voice, "hold on" and "let me interrupt" acted on), then proto.SET_GAP_SECONDS
        of silence and the clip, watched as play_clip watches it (interrupt only). Only the `final`
        item listens, as converse does; every item takes the turn and keeps the floor, so no other
        session's op runs between two items of the set. "let me interrupt" in the intro or the clip
        gives him the turn: the rest of this item is not played and his words are heard with this
        request's listen parameters, final or not. An intro whose hold expires ends the call as
        converse's does; its clip does not play. Reply {"clip_seconds", "played_seconds" (of the clip,
        without the gap), "interrupted" (during the clip), "held_seconds"}, "text" when he was heard,
        REPLY_INTERRUPTION when the intro was cut."""
        self.require_call(sess, "play_set")
        if intro is not None:
            intro = self._spoken_text(intro)
        clip_seconds = len(clip) / rate
        if self._continued(sess, "play_set"):   # design 4.3: nothing of this item is played
            self._take_turn(sess, "play_set")
            if intro is not None:
                return self._continued_reply(sess, "play_set", intro, max_seconds, silence_seconds,
                                             start_timeout_seconds, {"clip_seconds": round(clip_seconds, 2),
                                                                     "played_seconds": 0.0, "interrupted": False})
            return self._continued_clip(sess, "play_set", clip_seconds, max_seconds, silence_seconds,
                                        start_timeout_seconds, {proto.REPLY_HELD_SECONDS: 0.0})
        self._take_turn(sess, "play_set")
        gap = np.zeros(int(round(proto.SET_GAP_SECONDS * rate)), dtype=np.float32)
        box: dict = {}

        def round_trip() -> str | None:
            if intro is not None:
                box["spoken"] = spoken = self._speak(sess.speaker, intro, client_left)
                if _was_interrupted(spoken):   # he has the turn (section 15)
                    return self._listen_after_interrupt(max_seconds, silence_seconds, start_timeout_seconds)
                if spoken.interruption is not None:
                    return None   # the hold expired: no clip, no listen; the call is ended below
            colour = self.personas.persona_of(sess.speaker.project).pulse_colour
            box["out"] = out = self.link.play_watched(iter([("clip", np.concatenate([gap, clip]))]), rate,
                                                      self.classify, CLIP_ACCEPT, colour)
            if out.command == proto.CMD_INTERRUPT:
                log.info("play_set: interrupted after %.1fs of the %.1fs clip", out.seconds, clip_seconds)
                return self._listen_after_interrupt(max_seconds, silence_seconds, start_timeout_seconds)
            if out.command is not None:
                raise RuntimeError(f"play_set: the watch returned {out.command!r}, which it does not accept")
            if not final:
                return None
            return self._listen(max_seconds, silence_seconds, start_timeout_seconds)

        heard = self._keep_unspoken(box, lambda: self.guard_call(sess, "play_set", round_trip))
        spoken: Spoken | None = box.get("spoken")
        out = box.get("out")
        reply = {"clip_seconds": round(clip_seconds, 2),
                 "played_seconds": 0.0 if out is None else round(max(0.0, out.seconds - len(gap) / rate), 2),
                 "interrupted": out is not None and out.command == proto.CMD_INTERRUPT}
        if spoken is not None and _was_interrupted(spoken):
            return self._interrupt_reply(spoken, heard, reply)
        if spoken is not None and spoken.interruption is not None:
            return self._hold_expired(sess, "play_set", spoken, reply)
        reply[proto.REPLY_HELD_SECONDS] = 0.0 if spoken is None else round(spoken.held_seconds, 1)
        if heard is not None:
            reply["text"] = heard
        return reply

    def enrol_voice(self, sess: Session, text: str, client_left: Callable[[], bool]) -> dict:
        """The owner's voiceprint (docs/DESIGN_REMOTE_DAEMON.md 12.3): `text` (asking him to talk
        alone for about half a minute) is spoken as converse speaks, then one long capture
        (proto.ENROL_* limits), Whisper, and speak_speakers.enrol over its speech. A good one
        replaces every stored print with this one, named SOURCE_ACTIVE (design 12.11: ACCEPT is
        then no longer calibrated on the set, so a new calibration follows); a refused one (too little speech, not one consistent
        voice) stores nothing and raises ValueError saying why. The chime plays either way:
        the words were heard. Reply {"voiceprint": the stored fields but the embedding, "text":
        the words, unlabelled}. A hold that expired during `text` ends as converse's does.
        "let me interrupt" during `text` (section 15) enrols nothing: his next words are
        heard as a listen with listen's defaults and returned with the interruption."""
        self.require_call(sess, "enrol_voice")
        self._spoken_text(text)
        if self._continued(sess, "enrol_voice"):   # design 4.3: nothing enrolled, his words returned
            self._take_turn(sess, "enrol_voice")
            return self._continued_reply(sess, "enrol_voice", text, proto.LISTEN_MAX_SECONDS,
                                         proto.LISTEN_SILENCE_SECONDS, proto.LISTEN_START_TIMEOUT_SECONDS, {})
        self._take_turn(sess, "enrol_voice")
        box: dict[str, Spoken] = {}

        def round_trip():
            box["spoken"] = spoken = self._speak(sess.speaker, text, client_left)
            if _was_interrupted(spoken):
                return self._listen_after_interrupt(proto.LISTEN_MAX_SECONDS, proto.LISTEN_SILENCE_SECONDS,
                                                    proto.LISTEN_START_TIMEOUT_SECONDS)
            if spoken.interruption is not None:
                return None
            # Not a turn: the enrolment's long silence rule is its own (no model end, design 4.1).
            captured = self._capture(proto.ENROL_MAX_SECONDS, proto.ENROL_SILENCE_SECONDS,
                                     proto.ENROL_START_TIMEOUT_SECONDS, turn=None)
            self._after_capture(lambda: self.link.play(chime_pcm(), TTS_RATE))
            return captured

        captured = self._keep_unspoken(box, lambda: self.guard_call(sess, "enrol_voice", round_trip))
        spoken = box["spoken"]
        if _was_interrupted(spoken):
            return self._interrupt_reply(spoken, captured, {})
        if spoken.interruption is not None:
            return self._hold_expired(sess, "enrol_voice", spoken, {})
        audio, segments, words = captured
        enrolment = spk.enrol(audio, segments, self.engines.embed)   # ValueError: nothing stored
        stored = self.voiceprints.save(enrolment, spk.SOURCE_ACTIVE)
        self._authenticated_call = None   # a new voiceprint: the call is verified again against it (12.7)
        log.info("voiceprint enrolled by %r: %s", sess.speaker.project, stored)
        self.link.record_event(spk.ENROL_EVENT, project=sess.speaker.project, source=spk.SOURCE_ACTIVE,
                               speech_seconds=stored["speech_seconds"], windows=stored["windows"],
                               calls=stored["calls"], self_scores=stored["self_scores"])
        return {"voiceprint": stored, "text": words, proto.REPLY_HELD_SECONDS: round(spoken.held_seconds, 1)}

    def call(self, sess: Session, greeting: str, override_quiet_hours: bool, max_seconds: float,
             silence_seconds: float, start_timeout_seconds: float) -> dict:
        # Checked under the lock: a call queued behind a long converse is judged when it would dial.
        # A connected call first (owner decision 2026-10-23): the owner is on the line, so a
        # session coming back with a result gets "already connected" whatever the time.
        info = self.link.info()
        if info["state"] == tg.CONNECTED:
            sess.expect(self.key(info["generation"]))
            return {"outcome": tg.ALREADY_CONNECTED}
        # Local time in the required TZ (America/Los_Angeles, compose environment).
        now = datetime.datetime.now(self.tz).time()
        if not override_quiet_hours and in_quiet_hours(self.quiet_window, now):
            # Refusals belong to no call: recorded unbound, never with the last call's id.
            self.link.record_unbound_event(CALL_REFUSED_EVENT, project=sess.speaker.project,
                                           reason=REFUSED_QUIET_HOURS, local_time=now.strftime("%H:%M"))
            return {"outcome": f"not called: quiet hours ({self.quiet_hours})"}
        # Last of the pre-dial checks, so already connected / quiet hours keep their outcomes.
        # Measured on the synthesized audio, not guessed from word count.
        text = self.plain(greeting)
        if not text:
            self.link.record_unbound_event(CALL_REFUSED_EVENT, project=sess.speaker.project,
                                           reason=REFUSED_EMPTY_GREETING)
            raise ValueError("call() needs a non-empty greeting")
        audio = self.engines.synthesize(text, self._voice(sess.speaker.project))   # the caller's persona
        seconds = len(audio) / TTS_RATE
        if seconds < tg.OPENER_MIN_SECONDS:
            self.link.record_unbound_event(CALL_REFUSED_EVENT, project=sess.speaker.project,
                                           reason=REFUSED_SHORT_GREETING, greeting_s=round(seconds, 1))
            raise ValueError(
                f"call() greeting is only {seconds:.1f}s when spoken; it must be at least {tg.OPENER_MIN_SECONDS:g}s. "
                "Nothing was dialed. The greeting is the whole opening: say who is calling, why, and the context, "
                "and end with a question. Lengthen it with the context of why you are calling. If this is a fresh "
                "conversation with nothing to report, open with something playful instead: a joke, something "
                "funny or flirty.")
        persona = self.personas.persona_of(sess.speaker.project)
        caller = tg.Caller(persona.name, sess.speaker.project, sess.speaker.session_id)
        outcome = self.link.call(audio, TTS_RATE, caller, persona.pulse_colour)
        if outcome in (tg.ANSWERED, tg.ALREADY_CONNECTED):
            sess.expect(self.key(self.link.info()["generation"]))
        else:
            sess.expect(None)
        if outcome in MISSED_OUTCOMES:
            try:
                self.missed.record(caller, outcome)
            except Exception as e:   # never hides the outcome: the agent must still know the call was missed
                raise RuntimeError(f"call outcome: {outcome}; recording the missed call failed: "
                                   f"{type(e).__name__}: {e}") from e
        if outcome != tg.ANSWERED:
            return {"outcome": outcome}
        # The greeting is this call's first turn: the caller's next speak is not a switch.
        self._turn = (self.key(self.link.info()["generation"]), sess.speaker)
        self.lock.take_floor(sess.speaker)   # owner decision 2026-10-20: an answered call gives the caller the floor
        # The owner picked up the greeting: this session is no longer waiting on him.
        self.missed.clear(sess.speaker, f"call {self.key(self.link.info()['generation'])} answered")
        # Answered: the greeting has played; listen for the owner's reply under the same lock
        # hold (as converse does) so no other session slips in between. A listen timeout or a
        # drop raises, exactly as in listen; on a timeout the call stays connected.
        self.require_call(sess, "call")
        text = self.guard_call(sess, "call", lambda: self._listen(max_seconds, silence_seconds, start_timeout_seconds))
        return {"outcome": tg.ANSWERED, "text": text}

    def hang_up(self, sess: Session) -> dict:
        try:
            return {"outcome": self.link.hang_up()}
        finally:
            sess.expect(None)   # a deliberate end (the owner asked): never a call-back, even if this raised
            self.lock.yield_floor(sess.speaker, FLOOR_HANG_UP)   # a deliberate end (owner decision 2026-10-20)


# ------------------------------------------------------------------ request validation

def _number(req: dict, key: str) -> float:
    value = req.get(key)
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            or not value > 0):
        raise ValueError(f"{key} must be a finite positive number, got {value!r}")
    return float(value)


def _text(req: dict, key: str) -> str:
    value = req.get(key)
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string, got {value!r}")
    return value


def _optional_text(req: dict, key: str) -> str | None:
    value = req.get(key)
    if value is not None and not isinstance(value, str):
        raise ValueError(f"{key} must be a string or null, got {value!r}")
    return value


def _flag(req: dict, key: str) -> bool:
    value = req.get(key)
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be a boolean, got {value!r}")
    return value


def _generation(req: dict) -> str | None:
    if "expect_generation" not in req:
        raise ValueError("expect_generation is required (a string from an earlier reply, or null)")
    value = req["expect_generation"]
    if value is not None and not isinstance(value, str):
        raise ValueError(f"expect_generation must be a string or null, got {value!r}")
    return value


def _speaker(req: dict) -> Speaker:
    """The client's identity on a tool op (protocol 3). Missing, not a string or empty is
    refused like a missing protocol version; so is a project with no letter or digit (it
    would announce nothing)."""
    values = {}
    for key in (proto.FIELD_SESSION_ID, proto.FIELD_PROJECT):
        value = req.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"speak client sent no {key} (got {value!r}); every tool op of protocol "
                             f"{proto.PROTOCOL_VERSION} carries a non-empty {proto.FIELD_SESSION_ID} and "
                             f"{proto.FIELD_PROJECT}; update the client (git pull) and reconnect /mcp")
        values[key] = value
    if not proto.speakable_name(values[proto.FIELD_PROJECT]):
        raise ValueError(f"{proto.FIELD_PROJECT} {values[proto.FIELD_PROJECT]!r} has no letters or digits to speak")
    return Speaker(values[proto.FIELD_SESSION_ID], values[proto.FIELD_PROJECT])


def _persona_seen(req: dict) -> str | None:
    """FIELD_PERSONA_SEEN on a tool op (protocol 4): required, null or a string."""
    if proto.FIELD_PERSONA_SEEN not in req:
        raise ValueError(f"speak client sent no {proto.FIELD_PERSONA_SEEN}; every tool op of protocol "
                         f"{proto.PROTOCOL_VERSION} carries it; update the client (git pull) and reconnect /mcp")
    value = req[proto.FIELD_PERSONA_SEEN]
    if value is not None and not isinstance(value, str):
        raise ValueError(f"{proto.FIELD_PERSONA_SEEN} must be a string or null, got {value!r}")
    return value


def _debug_lines(req: dict) -> int:
    lines = req.get("lines")
    if not isinstance(lines, int) or isinstance(lines, bool) or not 1 <= lines <= MAX_DEBUG_LINES:
        raise ValueError(f"lines must be an integer from 1 to {MAX_DEBUG_LINES}, got {lines!r}")
    return lines


def _listen_args(req: dict) -> tuple[float, float, float]:
    return _number(req, "max_seconds"), _number(req, "silence_seconds"), _number(req, "start_timeout_seconds")


def _error_reply(e: BaseException) -> dict:
    if isinstance(e, NoSpeech):
        kind = proto.KIND_TIMEOUT
    elif isinstance(e, ValueError):
        kind = proto.KIND_VALUE
    elif isinstance(e, CallEndedError):
        kind = proto.KIND_CALL_ENDED
    else:
        kind = proto.KIND_RUNTIME
    if isinstance(e, (RuntimeError, ValueError, TimeoutError)):
        message = str(e) or type(e).__name__
    else:   # reported to the caller with its type, never swallowed
        log.error("request failed", exc_info=e)
        message = f"{type(e).__name__}: {e}"
    reply = {"ok": False, "error": message, "kind": kind}
    if isinstance(e, PersonaRefused):
        reply[proto.REPLY_PERSONA] = e.block
    return reply


# ------------------------------------------------------------------ TCP server

class _Handler(socketserver.BaseRequestHandler):
    def setup(self) -> None:
        proto.enable_keepalive(self.request)

    def handle(self) -> None:
        daemon: SpeakDaemon = self.server.daemon  # type: ignore[attr-defined]
        peer = self.client_address[0]
        try:
            req, payload = proto.recv_msg(self.request)
        except (ConnectionError, OSError, ValueError) as e:
            log.warning("request from %s could not be read: %s", peer, e)
            return
        op = req.get("op")
        if payload and op not in proto.CLIP_OPS:
            self._send(peer, _error_reply(ValueError(f"{op!r} carries no payload; only "
                                                     f"{sorted(proto.CLIP_OPS)} do ({len(payload)} bytes sent)")))
            return
        if op not in proto.VERSIONLESS_OPS and (op in proto.QUICK_OPS or op in proto.LOCKED_OPS):
            try:
                daemon.admit(op, req)
            except Exception as e:   # a refusal, or a failed persona write: sent, never swallowed
                log.warning("%s from %s refused: %s", op, peer, e)
                self._send(peer, _error_reply(e))
                return
        clip: tuple[np.ndarray, int] | None = None
        if op in proto.CLIP_OPS:
            try:   # refused before the lock, as admit refuses: a bad file never waits in the queue
                clip = decode_clip(payload)
            except ValueError as e:
                log.warning("%s from %s refused: %s", op, peer, e)
                self._send(peer, _error_reply(e))
                return
            del payload   # only the decoded clip is kept while the request queues
        if op in proto.QUICK_OPS:
            try:
                reply = {"ok": True, proto.FIELD_PROTOCOL: proto.PROTOCOL_VERSION, **daemon.quick(op, req)}
            except Exception as e:
                reply = _error_reply(e)
            self._send(peer, reply)
            return
        if op not in proto.LOCKED_OPS:
            self._send(peer, _error_reply(ValueError(f"unknown op {op!r}")))
            return
        t_started: float | None = None
        # validated above; the floor orders the queue by it; the probe lets a sign-off skip a departed client
        daemon.lock.acquire(op, peer, _speaker(req), lambda: _peer_left(self.request))
        try:
            if _peer_left(self.request):
                log.warning("%s from %s: the client left while queued; skipped", op, peer)
                return
            if daemon.closing.is_set():
                # A restart or stop is under way: never touch the link (no dial into a dying daemon).
                reply = _error_reply(RuntimeError("speak daemon is restarting; try again in a minute"))
            else:
                try:
                    proto.send_msg(self.request, {"ok": True, "phase": proto.PHASE_STARTED})
                except OSError as e:
                    log.warning("%s from %s: the client left while queued (%s); skipped", op, peer, e)
                    return
                log.info("%s from %s: started", op, peer)
                t_started = time.time()
                reply = daemon.run_locked(op, req, lambda: _peer_left(self.request), clip)
        finally:
            daemon.lock.release()
        if self._send(peer, reply) and t_started is not None:
            log.info("%s from %s: reply sent, %.2fs after started", op, peer, time.time() - t_started)

    def _send(self, peer: str, reply: dict) -> bool:
        """Send `reply`; True once a reply (it, or the error saying it could not be encoded) went out."""
        try:
            proto.send_msg(self.request, reply)
            return True
        except (TypeError, ValueError) as e:   # a reply that is not JSON: report it, never a bare close
            log.exception("reply to %s could not be encoded", peer)
            return self._send(peer, _error_reply(RuntimeError(f"daemon reply could not be encoded: {e}")))
        except OSError as e:
            log.warning("could not send the reply to %s: %s", peer, e)
            return False


def _check_protocol(req: dict) -> None:
    """Raises ValueError unless the request carries this daemon's PROTOCOL_VERSION: an older
    or newer client would misread the replies (docs: CLAUDE.md "Deploying a protocol change")."""
    if proto.FIELD_PROTOCOL not in req:
        raise ValueError(f"speak client sent no protocol version (a client older than protocol "
                         f"{proto.PROTOCOL_VERSION}); update the client (git pull) and reconnect /mcp")
    version = req[proto.FIELD_PROTOCOL]
    if version != proto.PROTOCOL_VERSION:
        raise ValueError(f"speak client protocol {version} does not match daemon protocol "
                         f"{proto.PROTOCOL_VERSION}; update the client (git pull) and reconnect /mcp")


def _peer_left(sock: socket.socket) -> bool:
    """True when the client closed its end while its request was queued or held. A client sends one
    request and then only reads, so a readable socket here means EOF, a reset, or a socket
    error such as keepalive's ETIMEDOUT or EHOSTUNREACH: in every case the peer is gone."""
    readable, _, _ = select.select([sock], [], [], 0)
    if not readable:
        return False
    try:
        return sock.recv(1, socket.MSG_PEEK) == b""
    except OSError:
        return True


class _TCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True   # TIME_WAIT only; a live listener still refuses a second bind (EADDRINUSE)


# ------------------------------------------------------------------ HTTP whisper API (port 9000)

def _json_bytes(obj: dict) -> bytes:
    """Encoded exactly as the old service's Starlette JSONResponse: compact, UTF-8, no NaN."""
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=None, separators=(",", ":")).encode("utf-8")


class _BadRequest(ValueError):
    """The request's framing could not be read (bad Content-Length or chunk size)."""


class _TooLarge(ValueError):
    """The request body is larger than MAX_BODY_BYTES; raised before the excess is read."""


class ClientLeft(Exception):
    """transcribe_pcm: the HTTP client closed its connection while the request was queued
    for the audio lock; inference was skipped."""


class DaemonClosing(RuntimeError):
    """transcribe_pcm: a restart or stop is under way; inference was skipped."""


class _WhisperHandler(BaseHTTPRequestHandler):
    """The retired whisper-service's API (scratch/whisper-service/server.py, FastAPI under
    uvicorn), reproduced: the same routes, status codes, bodies and content types, including
    FastAPI's 404/405 `{"detail": ...}` replies and its redirect of a trailing slash."""

    protocol_version = "HTTP/1.1"   # keep-alive, as uvicorn; every reply carries Content-Length
    ROUTES = {"/": "POST", "/health": "GET", "/missed-calls": "GET"}
    timeout = HTTP_TIMEOUT_SECONDS   # StreamRequestHandler.setup applies it as the socket timeout

    def setup(self) -> None:
        super().setup()
        proto.enable_keepalive(self.request)   # a dead peer is detected while its request waits for the lock

    def do_GET(self) -> None:
        self._route()

    do_POST = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = do_HEAD = do_GET

    def log_message(self, fmt: str, *args) -> None:   # access log through logging (stderr), not raw stderr
        log.info("http %s: %s", self.client_address[0], fmt % args)

    def log_error(self, fmt: str, *args) -> None:   # e.g. "Request timed out" on an idle connection
        log.warning("http %s: %s", self.client_address[0], fmt % args)

    def _route(self) -> None:
        try:
            body = self._read_body()   # always read, so a kept-alive connection stays in step
        except _BadRequest as e:
            log.warning("http %s: %s", self.client_address[0], e)
            self.close_connection = True
            self._reply(400, b"Invalid HTTP request received.", "text/plain; charset=utf-8")
            return
        except _TooLarge as e:   # the rest of the body is never read, so the connection cannot stay in step
            log.warning("http %s: %s", self.client_address[0], e)
            self.close_connection = True
            self._reply(413, _json_bytes({"detail": str(e)}), "application/json", {"Connection": "close"})
            return
        except TimeoutError as e:   # the body stalled for HTTP_TIMEOUT_SECONDS
            log.warning("http %s: body read timed out after %ss: %s", self.client_address[0], self.timeout, e)
            self.close_connection = True
            self._reply(408, _json_bytes({"detail": "Request Timeout"}), "application/json", {"Connection": "close"})
            return
        path = urlsplit(self.path).path
        method = self.command
        if path in self.ROUTES:
            if self.ROUTES[path] != method:
                self._reply(405, _json_bytes({"detail": "Method Not Allowed"}), "application/json",
                            {"Allow": self.ROUTES[path]})
            elif path == "/health":
                self._health()
            elif path == "/missed-calls":
                self._missed_calls()
            else:
                self._transcribe(body)
            return
        if path != "/":
            other = path[:-1] if path.endswith("/") else path + "/"
            if other in self.ROUTES:   # Starlette's redirect_slashes: 307 to the other spelling
                query = urlsplit(self.path).query
                host = self.headers.get("Host", f"{self.server.server_address[0]}:{self.server.server_address[1]}")
                self._reply(307, b"", None, {"Location": f"http://{host}{other}" + (f"?{query}" if query else "")})
                return
        self._reply(404, _json_bytes({"detail": "Not Found"}), "application/json")

    @staticmethod
    def _too_large(size: int) -> _TooLarge:
        return _TooLarge(f"request body of {size} bytes exceeds the limit of {MAX_BODY_BYTES} bytes "
                         f"({MAX_TRANSCRIBE_SECONDS // 60} minutes of 16 kHz mono int16 PCM)")

    def _read_body(self) -> bytes:
        """The whole body, never more than MAX_BODY_BYTES: a larger declared size raises
        _TooLarge before the body (or the chunk that passes the limit) is read."""
        if "chunked" in self.headers.get("Transfer-Encoding", "").lower():
            chunks = []
            total = 0
            while True:
                line = self.rfile.readline(65537)
                try:
                    size = int(line.split(b";", 1)[0].strip(), 16)
                except ValueError:
                    raise _BadRequest(f"bad chunk size line {line[:40]!r}") from None
                if size < 0:   # int() accepts "-1", and read(-1) would read to EOF past the limit
                    raise _BadRequest(f"bad chunk size line {line[:40]!r}")
                if size == 0:
                    while self.rfile.readline(65537) not in (b"\r\n", b"\n", b""):
                        pass   # trailers
                    return b"".join(chunks)
                total += size
                if total > MAX_BODY_BYTES:
                    raise self._too_large(total)
                chunks.append(self.rfile.read(size))
                self.rfile.readline()   # the CRLF after the chunk
        length = self.headers.get("Content-Length")
        if length is None:
            return b""
        if not length.strip().isdigit():
            raise _BadRequest(f"bad Content-Length {length!r}")
        if int(length) > MAX_BODY_BYTES:
            raise self._too_large(int(length))
        return self.rfile.read(int(length))

    def _health(self) -> None:
        daemon: SpeakDaemon = self.server.daemon  # type: ignore[attr-defined]
        self._reply(200, _json_bytes({"status": "ok", "model": daemon.service.engines.whisper_model,
                                      "device": WHISPER_DEVICE}), "application/json")

    def _missed_calls(self) -> None:
        """GET /missed-calls: the unreturned missed calls (MissedCalls.list), as the quick op returns them."""
        daemon: SpeakDaemon = self.server.daemon  # type: ignore[attr-defined]
        self._reply(200, _json_bytes({"missed_calls": daemon.missed.list()}), "application/json")

    def _transcribe(self, body: bytes) -> None:
        daemon: SpeakDaemon = self.server.daemon  # type: ignore[attr-defined]
        peer = self.client_address[0]
        try:
            text = daemon.transcribe_pcm(body, peer, self.request)
        except ClientLeft:
            log.warning("http transcribe from %s: the client left while queued; skipped", peer)
            self.close_connection = True   # nobody to reply to
            return
        except DaemonClosing as e:
            log.warning("http transcribe from %s: refused, %s", peer, e)
            self.close_connection = True
            self._reply(503, _json_bytes({"detail": str(e)}), "application/json", {"Connection": "close"})
            return
        except Exception:   # the old service's unhandled exception: uvicorn's plain 500
            log.exception("http %s: transcription failed", self.client_address[0])
            self._reply(500, b"Internal Server Error", "text/plain; charset=utf-8")
            return
        self._reply(200, _json_bytes({"text": text}), "application/json")

    def _reply(self, status: int, body: bytes, content_type: str | None, headers: dict | None = None) -> None:
        try:
            self.send_response(status)
            if content_type is not None:
                self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        except OSError as e:
            self.close_connection = True
            log.warning("http %s: could not send the reply: %s", self.client_address[0], e)


class _WhisperHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True   # TIME_WAIT only; a live listener still refuses a second bind (EADDRINUSE)


class SpeakDaemon:
    """Owns the link, the engines, the audio lock, the TCP server and the HTTP whisper API."""

    def __init__(self, link, engines: Engines, personas: PersonaStore, missed: MissedCalls,
                 voiceprints: spk.VoiceprintStore, clips: spk.ReplyClips, mood_tagger: mood.Tagger, settings: dict,
                 debug: DebugControl,
                 port: int = proto.DAEMON_PORT,
                 http_port: int = WHISPER_HTTP_PORT) -> None:
        self.link = link
        self.personas = personas
        self.missed = missed
        self.lock = AudioLock(link.record_event)
        self.service = SpeakService(link, engines, personas, missed, voiceprints, clips, mood_tagger, settings,
                                    self.lock)
        self.port = port
        self.http_port = http_port
        self.debug = debug   # installed on the root logger by main()
        self.closing = threading.Event()   # set on stop: queued tool ops are refused
        self.started_at = time.monotonic()
        self._server: _TCPServer | None = None
        self._http: _WhisperHTTPServer | None = None

    def start(self) -> None:
        """Telegram (Silero preload, login) first, then the binds: a refused connection on
        either port always means "not ready or not running", never "running without models
        or a login". Both ports bind before either serves, so a failed bind serves nothing."""
        self.link.start()
        server = _TCPServer((BIND_HOST, self.port), _Handler)
        try:
            http = _WhisperHTTPServer((BIND_HOST, self.http_port), _WhisperHandler)
        except BaseException:
            server.server_close()
            raise
        server.daemon = self  # type: ignore[attr-defined]
        http.daemon = self  # type: ignore[attr-defined]
        self._server, self._http = server, http
        threading.Thread(target=server.serve_forever, name="speak-tcp", daemon=True).start()
        threading.Thread(target=http.serve_forever, name="speak-http", daemon=True).start()
        log.info("speak daemon: listening on %s:%d (tools) and http %s:%d (whisper API)",
                 BIND_HOST, server.server_address[1], BIND_HOST, http.server_address[1])

    def transcribe_pcm(self, body: bytes, peer: str, sock: socket.socket) -> str:
        """POST / on port 9000: raw 16 kHz mono int16 PCM -> text, converted as the retired
        whisper-service did (an odd byte count raises, which the handler sends as a 500).
        Inference waits in the audio lock, FIFO with the tool ops, so it never overlaps call
        audio. No "no text" error here, unlike listen: the old API returned an empty text.
        Once the lock is held, as for the tool ops: a client that left while queued (`sock`
        at EOF; httpx does not pipeline, so nothing else is readable) raises ClientLeft, and
        a restart or stop under way raises DaemonClosing; neither runs inference."""
        audio = np.frombuffer(body, dtype=np.int16).astype(np.float32) / 32768.0
        self.lock.acquire(TRANSCRIBE_TOOL, peer, None)   # no session: skips the floor (owner decision 8)
        try:
            if _peer_left(sock):
                raise ClientLeft(f"http transcribe from {peer}: the client left while queued")
            if self.closing.is_set():
                raise DaemonClosing("speak daemon is restarting")
            t0 = time.time()
            text = self.service.engines.transcribe(audio)
        finally:
            self.lock.release()
        log.info("http transcribe from %s: %.1fs of audio in %.1fs: %r", peer, len(audio) / STT_RATE,
                 time.time() - t0, text)
        return text

    def admit(self, op: str, req: dict) -> None:
        """Before the lock, for every versioned op: the protocol version; the identity (tool
        ops and persona ops); persona_seen (tool ops); the automatic assignment of a new
        project to the house persona (owner decision 12); and the refusal of a voiced request
        (proto.is_voiced: speak, converse, call, enrol_voice, a play_set item with an intro) whose persona_seen is not the project's current "<id>:<words_revision>"
        (PersonaRefused: nothing is spoken or dialed). A voice or speed change does not change
        that key, so it refuses nobody (Design 2026-10-22). listen and hang_up carry no words and are never refused
        for it. Raises; the handler sends the error."""
        _check_protocol(req)
        if op not in proto.LOCKED_OPS and op not in proto.PERSONA_OPS:
            return
        speaker = _speaker(req)
        seen = _persona_seen(req) if op in proto.LOCKED_OPS else None
        self.personas.ensure(speaker.project)
        if not proto.is_voiced(op, req):
            return
        current = self.personas.key(speaker.project)
        if seen != current:
            block = self.personas.block(speaker.project)
            self.link.record_event(PERSONA_REFUSED_EVENT, tool=op, project=speaker.project, seen=seen,
                                   current=current)
            raise PersonaRefused(f"your persona is {block['name']} and you have not seen it yet "
                                 f"(persona_seen {seen!r}, current {current!r})", block)

    def quick(self, op: str, req: dict) -> dict:
        link = self.link
        if op in proto.PERSONA_OPS:
            project = _speaker(req).project   # validated in admit
            if op == proto.OP_PERSONA:
                return self.personas.overview(project)
            if op == proto.OP_PERSONA_NEW:
                return {proto.REPLY_PERSONA: self.personas.new(project, req.get("pulse_colour"))}
            if op == proto.OP_PERSONA_SET:
                return {proto.REPLY_PERSONA: self.personas.set(
                    project, name=req.get("name"), voice=req.get("voice"), speed=req.get("speed"),
                    personality=req.get("personality"), pulse_colour=req.get("pulse_colour"))}
            return {proto.REPLY_PERSONA: self.personas.add(project, req.get("note"))}
        if op == proto.OP_PING:
            return {}
        if op == proto.OP_MISSED_CALLS:
            return {"missed_calls": self.missed.list()}
        if op == proto.OP_STATUS:
            busy, current_tool, waiting = self.lock.snapshot()
            return {"busy": busy, "current_tool": current_tool, "waiting": waiting, "call": link.info(),
                    "voiceprint": self.service.voiceprints.info()}
        if op == proto.OP_DEBUG:
            n = _debug_lines(req)
            return {"daemon": "running", "pid": os.getpid(),
                    "uptime_seconds": round(time.monotonic() - self.started_at, 1),
                    "debug": self.debug.enabled, "call": link.info(),
                    "events": link.events.recent(n), "log": self.debug.ring.tail(n)}
        if op == proto.OP_SET_DEBUG:
            enabled = _flag(req, "enabled")
            self.debug.set(enabled)
            link.audio_stats = enabled   # audio-level events only while debugging
            return {"daemon": "running", "debug": self.debug.enabled}
        raise ValueError(f"unknown op {op!r}")

    def run_locked(self, op: str, req: dict, client_left: Callable[[], bool],
                   clip: tuple[np.ndarray, int] | None = None) -> dict:
        """One tool op with the lock held. The reply carries "expect" when the session's
        call expectation changed (an int, or null to clear), REPLY_SWITCHED_FROM when a
        switch of session was announced before the op's audio, REPLY_CALL_ENDED when the
        daemon ended the call after a sign-off speak (owner decision 2026-10-28), and REPLY_PERSONA when the
        project's "<id>:<words_revision>" is not the one the request's persona_seen names
        (another persona, or its name or personality changed while the op was queued or
        playing). `client_left` says whether
        the request's client has gone away; a hold polls it (speak, converse). `clip` is play_clip's
        decoded WAV (decode_clip, run by the handler before the lock); None for every op but the CLIP_OPS."""
        svc = self.service
        sess: Session | None = None
        try:
            if op == proto.OP_HANG_UP:
                sess = Session(None, _speaker(req))
                result = svc.hang_up(sess)
            else:
                sess = Session(_generation(req), _speaker(req))
                if op == proto.OP_SPEAK:
                    result = svc.speak(sess, _text(req, "text"), client_left)
                elif op == proto.OP_LISTEN:
                    result = svc.listen(sess, *_listen_args(req))
                elif op == proto.OP_CONVERSE:
                    result = svc.converse(sess, _text(req, "text"), *_listen_args(req), client_left)
                elif op == proto.OP_PLAY_CLIP:
                    if clip is None:
                        raise RuntimeError("play_clip reached run_locked without its decoded clip")
                    result = svc.play_clip(sess, *clip, *_listen_args(req))
                elif op == proto.OP_PLAY_SET:
                    if clip is None:
                        raise RuntimeError("play_set reached run_locked without its decoded clip")
                    result = svc.play_set_item(sess, *clip, _optional_text(req, "intro"), _flag(req, "final"),
                                               *_listen_args(req), client_left)
                elif op == proto.OP_ENROL_VOICE:
                    result = svc.enrol_voice(sess, _text(req, "text"), client_left)
                elif op == proto.OP_CALL:
                    result = svc.call(sess, _text(req, "greeting"), _flag(req, "override_quiet_hours"),
                                      *_listen_args(req))
                else:
                    raise ValueError(f"unknown op {op!r}")
            reply = {"ok": True, **result}
        except Exception as e:
            reply = _error_reply(e)
        if sess is not None and sess.changed:
            reply["expect"] = sess.generation
        if sess is not None and sess.switched_from is not None:
            reply[proto.REPLY_SWITCHED_FROM] = sess.switched_from   # on a failure too: the owner heard it
        if sess is not None and sess.call_ended is not None:
            reply[proto.REPLY_CALL_ENDED] = sess.call_ended   # set only by a sign-off that succeeded
        project = _speaker(req).project   # validated in admit, as is persona_seen
        if _persona_seen(req) != self.personas.key(project):
            reply[proto.REPLY_PERSONA] = self.personas.block(project)
        return reply

    def stop(self) -> None:
        self.closing.set()
        self.lock.close()
        for server in (self._server, self._http):
            if server is not None:
                server.shutdown()
                server.server_close()
        self._server = self._http = None
        self.link.stop()


# ------------------------------------------------------------------ entry point

def build_link(env: dict[str, str], pulse: tg.PulseSender) -> tg.TelegramLink:
    from pytgcalls import PyTgCalls
    from telethon import TelegramClient as TelethonClient
    from telethon.sessions import StringSession

    return tg.TelegramLink(
        env["TELEGRAM_CALL_TARGET"],
        client_factory=lambda: TelethonClient(StringSession(env["TELEGRAM_SESSION"]),
                                              int(env["TELEGRAM_API_ID"]), env["TELEGRAM_API_HASH"]),
        calls_factory=PyTgCalls,
        pulse=pulse,
    )


def enable_crash_dumps() -> None:
    """On a fatal signal, write every Python thread's stack to stderr, then die by that
    signal as before (compose still sees exit 139 for SIGSEGV and restarts the daemon).
    The SIGSEGV of 2026-10-16 09:17 left no trace in the log; the kernel log named only
    ntgcalls and its native thread."""
    faulthandler.enable(file=sys.stderr, all_threads=True)


def main() -> None:
    enable_crash_dumps()   # first: a crash while the engines load is dumped too
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format=LOG_FORMAT)
    code = 0
    try:
        stop = threading.Event()
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
        signal.signal(signal.SIGINT, lambda *_: stop.set())
        debug = DebugControl()
        debug.install()
        settings = load_settings()
        log.info("quiet hours %s in %s (local time now %s)", settings["SPEAK_QUIET_HOURS"], settings["TZ"],
                 datetime.datetime.now(settings["tz"]).strftime("%Y-%m-%d %H:%M %Z"))
        telegram_env = load_env()
        # Startup order (docs/DESIGN_REMOTE_DAEMON.md 6.2, docs/DESIGN_PERSONAS.md 4.2): the personas directory, engines (with the voice
        # list), the persona file (validated against that list), then Silero + Telegram
        # (link.start), then the binds.
        PersonaStore.check_dir(settings["SPEAK_PERSONAS_FILE"])
        # Before the engines load: a missing or invalid baseline stops the daemon at once (design 13.3).
        mood_baseline = mood.Baseline.load(settings["SPEAK_MOOD_BASELINE_FILE"])   # missing or invalid: the daemon stops
        log.info("mood baseline: %d turns (%d corrected), made %s, %s, thresholds %s", mood_baseline.turns,
                 mood_baseline.corrections, mood_baseline.made_at,
                 {k: (round(mood_baseline.median[k], 3), round(mood_baseline.spread[k], 3)) for k in mood.DIMENSIONS},
                 {k: round(v, 2) for k, v in mood_baseline.thresholds.items()})
        mood_turns = mood.TurnLog.open(settings["SPEAK_MOOD_TURNS_FILE"], settings["tz"])   # not appendable: the daemon stops
        engines = Engines(settings["SPEAK_KOKORO_MODEL"], settings["SPEAK_WHISPER_MODEL"], settings["SPEAK_LANGUAGE"])
        engines.load(settings["SPEAK_VOICE"], settings["SPEAK_SPEED"], settings["SPEAK_END_OF_TURN_MODEL"])
        pulse = tg.PulseSender(*settings["pulse_target"])   # resolved once; a bad name stops the daemon here
        log.info("voice pulse: case-light datagrams to %s:%d", *pulse.address)
        link = build_link(telegram_env, pulse)
        personas = PersonaStore.open(settings["SPEAK_PERSONAS_FILE"], engines.voices, settings["SPEAK_VOICE"],
                                     settings["SPEAK_SPEED"], settings["tz"], link.record_event)
        missed = MissedCalls.open(settings["SPEAK_MISSED_CALLS_FILE"], settings["tz"])
        voiceprints = spk.VoiceprintStore.open(settings["SPEAK_VOICEPRINT_FILE"], settings["tz"], SPEAKER_MODEL,
                                               SPEAKER_REVISION)
        clips = spk.ReplyClips.open(settings["SPEAK_REPLY_CLIPS_DIR"], settings["SPEAK_REPLY_CLIPS_MAX_MB"] * 1024 * 1024,
                                    settings["tz"])
        daemon = SpeakDaemon(link, engines, personas, missed, voiceprints, clips, mood.Tagger(mood_baseline, mood_turns),
                             settings, debug)
        daemon.start()
        stop.wait()
        daemon.stop()
    except BaseException:
        log.exception("speak daemon failed")
        code = 1
    finally:
        # Every exit path skips the interpreter's teardown: ntgcalls' C++ global destructors
        # abort() while its WebRTC thread is alive (macOS crash report 2026-10-09).
        sys.stderr.flush()
        os._exit(code)


if __name__ == "__main__":
    main()
