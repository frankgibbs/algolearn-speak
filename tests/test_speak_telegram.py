"""Tests for speak_telegram.TelegramLink (docs/DESIGN_TELEGRAM_CALL.md section 12).

Telegram is never contacted: Telethon and py-tgcalls are replaced by fakes that
script the call (answer, decline, busy, ring-out, remote hang-up) and the
owner's incoming audio. py-tgcalls' real update/frame/exception types are used
so the link's dispatch is exercised as it runs against the library.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import sys
import re
import tempfile
import threading
import time
import unittest
import wave
from types import SimpleNamespace
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import ntgcalls
import numpy as np
from pytgcalls.exceptions import CallBusy, CallDeclined, CallDiscarded, TimedOutAnswer
from pytgcalls.types import ChatUpdate, Device, Direction, Frame, RawCallUpdate, StreamFrames

import speak_telegram as tg

CALLER = tg.Caller("Angie", "algolearn-speak", "feedc0de")   # who places the test calls

USER_ID = 4242


class FakeTelethon:
    """Telethon's connection surface: `disconnected` is a fresh future per successful connect(),
    resolved by disconnect() or, with an error, by give_up() (Telethon's failed auto-reconnect)."""
    authorized = True

    def __init__(self):
        self.connects = 0
        self.disconnects = 0
        self.fail_connects: list[BaseException] = []   # raised by the next connect() calls, in order
        self._gone: asyncio.Future | None = None

    async def connect(self):
        self.connects += 1
        if self.fail_connects:
            raise self.fail_connects.pop(0)
        self._gone = asyncio.get_running_loop().create_future()

    async def is_user_authorized(self):
        return self.authorized

    async def get_entity(self, target):
        return SimpleNamespace(id=USER_ID)

    def is_connected(self):
        return self._gone is not None and not self._gone.done()

    @property
    def disconnected(self):
        return asyncio.shield(self._gone)

    def give_up(self, error: BaseException) -> None:
        """On the loop: Telethon's sender failing its reconnects (mtprotosender._reconnect)."""
        self._gone.set_exception(error)

    async def disconnect(self):
        self.disconnects += 1
        if self._gone is not None and not self._gone.done():
            self._gone.set_result(None)


class FakeApp:
    """py-tgcalls' Telethon bridge (PyTgCalls._app): its input-call cache and phone.discardCall."""

    def __init__(self):
        self.input_call = None
        self.discards: list = []
        self.discard_error: BaseException | None = None

    async def get_input_call(self, chat_id):
        return self.input_call

    async def discard_call(self, chat_id, is_missed):
        self.discards.append((chat_id, is_missed))
        if self.discard_error:
            raise self.discard_error
        self.input_call = None   # like the library: drop_cache after the request


class FakeBinding:
    """py-tgcalls' ntgcalls binding (PyTgCalls._binding): the chats ntgcalls holds a connection to."""

    def __init__(self):
        self.held: set = set()

    async def calls(self):
        return {chat_id: object() for chat_id in self.held}


class FakeCalls:
    """Scripted stand-in for PyTgCalls. `ring` is "answer", or an exception to raise from play()."""

    def __init__(self, client, ring="answer"):
        self._app = FakeApp()
        self._binding = FakeBinding()
        self._wait_connect: dict = {}
        self.cleared: list = []
        self.library_connection_changes: list = []
        self.ring = ring
        self.ring_forever = False
        self.fail_record: BaseException | None = None
        self.fail_send: BaseException | None = None
        self.stall_send = 0.0   # > 0: every send_frame takes this long (the pump falls behind)
        self.accept_before_ring_error = False   # emit the callee's ACCEPTED update before play() raises
        self.mtproto_handler = None
        self.handler = None
        self.plays: list = []
        self.records: list = []
        self.frames: list[bytes] = []
        self.left = 0

    def on_update(self, *_filters):
        def deco(fn):
            self.handler = fn
            return fn
        return deco

    async def _handle_mtproto_updates(self, update):
        pass

    async def _handle_connection_changed(self, chat_id, net_state):
        self.library_connection_changes.append((chat_id, net_state.state))

    def _clear_cache(self, chat_id):
        self.cleared.append(chat_id)

    async def start(self):
        self.mtproto_handler = self._handle_mtproto_updates   # as py-tgcalls' start() registers it

    async def play(self, chat_id, stream, config=None):
        self.plays.append((chat_id, stream, config))
        if config is not None:   # the ringing play()
            self._app.input_call = ("input-call", len(self.plays))   # Telethon caches it on PhoneCallRequested
            await asyncio.sleep(0.01)
            while self.ring_forever:
                await asyncio.sleep(0.01)
            if isinstance(self.ring, BaseException):
                if self.accept_before_ring_error:
                    await self.mtproto_handler(RawCallUpdate(chat_id, RawCallUpdate.Type.ACCEPTED))
                raise self.ring

    async def record(self, chat_id, stream):
        self.records.append((chat_id, stream))
        if self.fail_record:
            raise self.fail_record

    async def send_frame(self, chat_id, device, data):
        assert device == Device.MICROPHONE and len(data) == tg.FRAME_BYTES
        if self.fail_send:
            raise self.fail_send
        if self.stall_send:
            await asyncio.sleep(self.stall_send)
        self.frames.append(data)

    async def leave_call(self, chat_id):
        self.left += 1
        self._app.input_call = None   # leave_call's own discard_call drops the cache


class FakePulse:
    """Stands in for PulseSender: keeps every datagram; `fail` makes send raise it."""

    def __init__(self):
        self.sent: list[bytes] = []
        self.fail: OSError | None = None

    def send(self, payload: bytes) -> None:
        if self.fail is not None:
            raise self.fail
        self.sent.append(payload)


class StubVAD:
    """Energy VAD with Silero's event shape: start on the first loud block, end after `silence`
    quiet seconds; silence() as _SileroVad's (the quiet run's first sample and its samples)."""

    def __init__(self, silence_seconds: float):
        self.need = max(1, int(silence_seconds * tg.VAD_RATE / tg.VAD_BLOCK))
        self.speaking = False
        self.quiet = 0
        self.sample = 0
        self.loud = None

    def __call__(self, block):
        self.sample += len(block)
        loud = self.loud = float(np.sqrt(np.mean(block ** 2))) > 0.02
        if loud and not self.speaking:
            self.speaking = True
            self.quiet = 0
            return {"start": 0}
        if self.speaking:
            self.quiet = 0 if loud else self.quiet + 1
            if self.quiet > self.need:
                self.speaking = False
                self.quiet = 0
                return {"end": 0}
        return None

    def prob(self):
        return 1.0 if self.loud else 0.0

    def silence(self):
        if not self.speaking or not self.quiet:
            return None
        began = self.sample - (self.quiet - 1) * tg.VAD_BLOCK   # Silero: the first quiet block counts 0
        return began, self.sample - began


def speech_frames(seconds: float, loud: bool = True) -> list[bytes]:
    """10 ms 48 kHz stereo s16 frames: a 220 Hz tone, or silence."""
    out = []
    t = np.arange(tg.CALL_RATE // 100) / tg.CALL_RATE
    for i in range(int(seconds * 100)):
        mono = (0.3 * np.sin(2 * np.pi * 220 * (t + i * 0.01))) if loud else np.zeros_like(t)
        out.append(np.repeat((mono * 32767).astype(np.int16), 2).tobytes())
    return out


BEEP = (0.5 * np.sin(2 * np.pi * 880 * np.arange(4800) / 24000)).astype(np.float32)   # 0.2 s, at 24 kHz


class LinkCase(unittest.TestCase):
    ring = "answer"

    def setUp(self):
        for name, value in (("OPENER_MIN_SECONDS", 0.004), ("OPENER_TAIL_SECONDS", 0.02),
                            ("REDIAL_SETTLE_SECONDS", 0.0)):
            p = mock.patch.object(tg, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.calls = None

        def calls_factory(client):
            self.calls = FakeCalls(client, self.ring)
            return self.calls

        self.pulse = FakePulse()
        self.link = tg.TelegramLink("owner", FakeTelethon, calls_factory, vad_factory=StubVAD, vad_preload=lambda: None,
                                    pulse=self.pulse)
        self.link.start()
        self.addCleanup(self.link.stop)

    def emit(self, update):
        asyncio.run_coroutine_threadsafe(self.calls.handler(self.calls, update), self.link._loop).result(5)

    def remote_hang_up(self):
        self.emit(ChatUpdate(USER_ID, ChatUpdate.Status.DISCARDED_CALL))

    def push_incoming(self, frames: list[bytes], pace: float = 0.0):
        for f in frames:
            self.emit(StreamFrames(USER_ID, Direction.INCOMING, Device.MICROPHONE, [Frame(1, f, Frame.Info())]))
            if pace:
                time.sleep(pace)

    def wait_until(self, predicate, timeout=5.0):
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() > deadline:
                self.fail("condition not met in time")
            time.sleep(0.01)


def net(state):
    """ntgcalls' ConnectionInfo as the connection-change callback receives it."""
    return SimpleNamespace(state=state, kind=ntgcalls.ConnectionKind.NORMAL)


class TestLibraryDropDiscards(LinkCase):
    """py-tgcalls 3.0.0 drops a connected call without telling Telegram (its handler's
    discard_call TypeError is swallowed); the link sends phone.discardCall itself, once."""

    def connection(self, state, chat_id=USER_ID):
        asyncio.run_coroutine_threadsafe(self.calls._handle_connection_changed(chat_id, net(state)),
                                         self.link._loop).result(5)

    def answered(self):
        self.assertEqual(self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00"), tg.ANSWERED)

    def named(self, name):
        return events_named(self.link, name)

    def test_a_drop_ends_the_call_and_discards_it(self):
        self.answered()
        with self.assertLogs("speak.telegram", "INFO") as logs:
            self.connection(ntgcalls.ConnectionState.FAILED)
        self.assertEqual((self.link.state(), self.link.info()["end_reason"]), (tg.NONE, tg.END_REMOTE))
        self.assertEqual(self.calls._app.discards, [(USER_ID, False)])
        self.assertEqual(self.calls.cleared, [USER_ID])
        self.assertEqual(self.calls.library_connection_changes, [])   # its broken branch never runs
        (drop,) = [e for e in self.named("connection_state") if e.get("library_drop")]
        self.assertEqual((drop["connection"], drop["caller"]["session_id"]), ("FAILED", "feedc0de"))
        self.assertEqual(self.named("discard_sent")[0]["why"], "ntgcalls connection FAILED")
        self.assertTrue(any("ntgcalls connection state for chat 4242: FAILED" in m for m in logs.output))
        time.sleep(0.05)
        self.assertEqual(len(self.calls._app.discards), 1)

    def test_the_pump_seeing_the_drop_first_discards_once(self):
        from pytgcalls.exceptions import NotInCallError
        self.answered()
        self.calls.fail_send = NotInCallError()
        self.wait_until(lambda: self.calls._app.discards)
        self.connection(ntgcalls.ConnectionState.CLOSED)   # the library's callback, late
        self.assertEqual(self.calls._app.discards, [(USER_ID, False)])
        self.assertEqual(self.named("discard_sent")[0]["why"], "the pump found the call gone from ntgcalls")
        self.assertEqual(self.calls.cleared, [USER_ID])

    def test_hang_up_after_a_silent_drop_sends_the_discard(self):
        from pytgcalls.exceptions import NotInCallError
        self.answered()

        async def gone(chat_id):   # leave_call raises before its own discard_call (leave_call.py:33)
            raise NotInCallError()
        self.calls.leave_call = gone
        self.assertEqual(self.link.hang_up(), tg.HUNG_UP)
        self.assertEqual(self.calls._app.discards, [(USER_ID, False)])
        self.assertEqual(len(self.named("leave_not_in_call")), 1)

    def test_a_normal_hang_up_leaves_the_discard_to_leave_call(self):
        self.answered()
        self.assertEqual(self.link.hang_up(), tg.HUNG_UP)
        self.connection(ntgcalls.ConnectionState.CLOSED)   # leaving closes the connection
        self.assertEqual((self.calls.left, self.calls._app.discards), (1, []))
        self.assertEqual(self.named("discard_sent"), [])

    def test_a_failed_discard_is_logged_loudly_and_not_retried(self):
        self.answered()
        self.calls._app.discard_error = RuntimeError("CALL_PEER_INVALID")
        with self.assertLogs("speak.telegram", "ERROR") as logs:
            self.connection(ntgcalls.ConnectionState.TIMEOUT)
        self.assertIn("phone.discardCall FAILED (ntgcalls connection TIMEOUT): RuntimeError: CALL_PEER_INVALID",
                      "\n".join(logs.output))
        self.assertEqual(self.named("discard_failed")[0]["error"], "RuntimeError: CALL_PEER_INVALID")
        self.assertEqual(len(self.calls._app.discards), 1)
        self.assertEqual(self.link.state(), tg.NONE)

    def test_an_error_in_the_observer_is_logged_not_lost(self):
        self.answered()
        with mock.patch.object(self.link, "_end_call", side_effect=RuntimeError("boom")), \
                self.assertLogs("speak.telegram", "ERROR") as logs:
            self.connection(ntgcalls.ConnectionState.FAILED)
        self.assertIn("connection-change handling failed for chat 4242: RuntimeError: boom", "\n".join(logs.output))
        self.assertEqual(self.named("connection_handler_failed")[0]["error"], "RuntimeError: boom")

    def test_a_failed_input_call_lookup_is_a_failed_discard(self):
        self.answered()

        async def lookup_fails(chat_id):
            raise RuntimeError("lookup failed")
        with mock.patch.object(self.link, "_get_input_call", lookup_fails), \
                self.assertLogs("speak.telegram", "ERROR") as logs:
            self.connection(ntgcalls.ConnectionState.FAILED)
        self.assertIn("phone.discardCall FAILED (ntgcalls connection FAILED): RuntimeError: lookup failed",
                      "\n".join(logs.output))
        self.assertEqual(self.calls._app.discards, [])

    def test_no_cached_input_call_is_reported(self):
        self.answered()
        self.calls._app.input_call = None   # Telegram's PhoneCallDiscarded already dropped it
        self.connection(ntgcalls.ConnectionState.CLOSED)
        self.assertEqual(self.calls._app.discards, [])
        self.assertEqual(self.named("discard_not_sent")[0]["reason"], "no input call cached")

    def test_connecting_states_go_to_the_library(self):
        self.calls._wait_connect[USER_ID] = object()
        for state in (ntgcalls.ConnectionState.CONNECTING, ntgcalls.ConnectionState.CONNECTED,
                      ntgcalls.ConnectionState.FAILED):
            self.connection(state)
        self.connection(ntgcalls.ConnectionState.FAILED, chat_id=-100)   # another chat
        self.assertEqual(self.calls.library_connection_changes,
                         [(USER_ID, ntgcalls.ConnectionState.CONNECTING), (USER_ID, ntgcalls.ConnectionState.CONNECTED),
                          (USER_ID, ntgcalls.ConnectionState.FAILED), (-100, ntgcalls.ConnectionState.FAILED)])
        self.assertEqual(len(self.named("connection_state")), 4)
        self.assertEqual(self.calls._app.discards, [])

    def test_a_late_drop_while_the_next_call_rings_is_ignored(self):
        self.calls.ring_forever = True
        t = threading.Thread(target=lambda: self._call_quietly())
        t.start()
        self.wait_until(lambda: self.link.state() == tg.RINGING)
        self.connection(ntgcalls.ConnectionState.CLOSED)
        self.assertEqual((self.link.state(), self.calls._app.discards, self.calls.cleared), (tg.RINGING, [], []))
        self.link.hang_up()
        t.join(5)

    def _call_quietly(self):
        try:
            self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        except BaseException:
            pass


class TestCallAnswered(LinkCase):
    def test_answer_flow_matches_the_spike(self):
        outcome = self.link.call(np.zeros(2400, dtype=np.float32), 24000, CALLER, "80FF00")
        self.assertEqual(outcome, tg.ANSWERED)
        self.assertEqual(self.link.state(), tg.CONNECTED)
        (uid1, opener, config), (uid2, raw, no_config) = self.calls.plays
        self.assertEqual((uid1, uid2), (USER_ID, USER_ID))
        self.assertIsNotNone(config)                      # ringing play() carries the CallConfig
        self.assertIsNone(no_config)                      # the switch to raw frames does not
        self.assertEqual(len(self.calls.records), 1)      # recording starts before the switch
        self.wait_until(lambda: len(self.calls.frames) >= 5)   # the pump is feeding silence
        self.assertEqual(self.calls.frames[0], bytes(tg.FRAME_BYTES))

    def test_already_connected(self):
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        self.assertEqual(self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00"), tg.ALREADY_CONNECTED)
        self.assertEqual(len(self.calls.plays), 2)   # no second dial

    def test_play_sends_the_audio_paced_and_returns(self):
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        n_before = len(self.calls.frames)
        tone = (0.3 * np.sin(2 * np.pi * 440 * np.arange(12000) / 24000)).astype(np.float32)  # 0.5 s
        t0 = time.monotonic()
        self.link.play(tone, 24000)
        elapsed = time.monotonic() - t0
        self.assertGreater(elapsed, 0.4)   # paced at real time, not dumped
        loud = [f for f in self.calls.frames[n_before:] if f != bytes(tg.FRAME_BYTES)]
        self.assertEqual(len(loud), 50)    # 0.5 s = 50 frames of 10 ms

    def test_remote_hang_up_ends_everything(self):
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        self.remote_hang_up()
        self.assertEqual(self.link.state(), tg.NONE)
        n = len(self.calls.frames)
        time.sleep(0.1)
        self.assertLessEqual(len(self.calls.frames) - n, 1)   # pump stopped
        with self.assertRaisesRegex(tg.CallEnded, "no connected"):
            self.link.play(np.zeros(100, dtype=np.float32), 24000)

    def test_hang_up_during_play_raises_call_ended(self):
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        threading.Timer(0.1, self.remote_hang_up).start()
        with self.assertRaisesRegex(tg.CallEnded, "during playback"):
            self.link.play(np.zeros(48000, dtype=np.float32), 24000)   # 2 s

    def test_other_chats_are_ignored(self):
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        self.emit(ChatUpdate(USER_ID + 1, ChatUpdate.Status.DISCARDED_CALL))
        self.assertEqual(self.link.state(), tg.CONNECTED)

    def test_hang_up(self):
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        self.assertEqual(self.link.hang_up(), tg.HUNG_UP)
        self.assertEqual(self.calls.left, 1)
        self.assertEqual(self.link.state(), tg.NONE)
        self.assertEqual(self.link.hang_up(), tg.NO_ACTIVE_CALL)


class TestReviewFindings(LinkCase):
    def test_a_dead_pump_ends_the_call(self):
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        self.calls.fail_send = RuntimeError("ntgcalls exploded")
        self.wait_until(lambda: self.link.state() == tg.NONE)
        self.assertEqual(self.link.info()["end_reason"], tg.END_FAILED)
        self.wait_until(lambda: self.calls.left >= 1)
        with self.assertRaisesRegex(tg.CallEnded, "no connected"):
            self.link.play(np.zeros(100, dtype=np.float32), 24000)

    def test_library_dropping_the_call_is_a_remote_end(self):
        from pytgcalls.exceptions import NotInCallError
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        self.calls.fail_send = NotInCallError()   # the owner hung up; the pump notices first
        self.wait_until(lambda: self.link.state() == tg.NONE)
        self.assertEqual(self.link.info()["end_reason"], tg.END_REMOTE)

    def test_our_hang_up_is_recorded_even_when_the_pump_notices_first(self):
        from pytgcalls.exceptions import NotInCallError
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        calls = self.calls

        async def leave(chat_id):   # like the library: leaving makes send_frame fail
            calls.fail_send = NotInCallError()
            await asyncio.sleep(0.05)
            calls.left += 1
        calls.leave_call = leave
        self.assertEqual(self.link.hang_up(), tg.HUNG_UP)
        time.sleep(0.1)
        self.assertEqual(self.link.info()["end_reason"], tg.END_HUNG_UP)

    def test_failure_after_answer_tears_the_call_down(self):
        self.calls.fail_record = RuntimeError("TelegramServerError")
        with self.assertRaisesRegex(RuntimeError, "TelegramServerError"):
            self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        self.assertEqual(self.link.state(), tg.NONE)
        self.assertEqual(self.calls.left, 1)

    def test_hang_up_during_the_greeting_is_its_own_outcome(self):
        with mock.patch.object(tg, "OPENER_TAIL_SECONDS", 0.5):
            threading.Timer(0.2, self.remote_hang_up).start()
            self.assertEqual(self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00"), tg.HUNG_UP_DURING_GREETING)
        self.assertEqual(len(self.calls.plays), 1)   # never switched to raw frames
        self.assertEqual(self.link.state(), tg.NONE)
        self.assertIn("hung_up_during_greeting", [e["event"] for e in self.link.events.recent(50)])

    def test_hang_up_from_another_session_during_the_greeting_is_hung_up(self):
        with mock.patch.object(tg, "OPENER_TAIL_SECONDS", 0.5):
            threading.Timer(0.2, self.link.hang_up).start()
            self.assertEqual(self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00"), tg.HUNG_UP)
        self.assertEqual(self.link.state(), tg.NONE)
        self.assertEqual(self.link.info()["end_reason"], tg.END_HUNG_UP)

    def test_hang_up_when_the_library_already_dropped_it(self):
        from pytgcalls.exceptions import NotInCallError
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")

        async def gone(chat_id):
            raise NotInCallError()
        self.calls.leave_call = gone
        self.assertEqual(self.link.hang_up(), tg.HUNG_UP)
        self.assertEqual(self.link.info()["end_reason"], tg.END_HUNG_UP)

    def test_hang_up_while_ringing_cancels_the_ring(self):
        self.calls.ring_forever = True
        result = {}
        t = threading.Thread(target=lambda: result.setdefault("r", self._call_catching()))
        t.start()
        self.wait_until(lambda: self.link.state() == tg.RINGING)
        self.assertEqual(self.link.hang_up(), tg.HUNG_UP)
        t.join(5)
        self.assertEqual(self.link.state(), tg.NONE)
        self.assertEqual(self.link.info()["end_reason"], tg.END_HUNG_UP)
        self.assertIsInstance(result["r"], BaseException)   # the dial was cancelled, not answered

    def _call_catching(self):
        try:
            return self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        except BaseException as e:
            return e

    def test_late_end_update_does_not_end_the_next_call(self):
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        self.link.hang_up()
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        gen = self.link.info()["generation"]
        self.link._state = tg.NONE   # simulate the window where a stale update would arrive
        self.remote_hang_up()        # ignored: nothing is in progress
        self.link._state = tg.CONNECTED
        self.assertEqual(self.link.info(), {"state": tg.CONNECTED, "generation": gen, "end_reason": None})

    def test_a_timed_out_play_does_not_keep_playing(self):
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        with mock.patch.object(self.link, "_run", wraps=self.link._run) as run:
            def short(coro, timeout, what):
                return tg.TelegramLink._run(self.link, coro, 0.1, what)
            run.side_effect = short
            with self.assertRaisesRegex(TimeoutError, "playing audio into the call did not finish within 0s"):
                self.link.play(np.zeros(24000 * 2, dtype=np.float32), 24000)
        time.sleep(0.1)
        self.assertEqual(len(self.link._outgoing), 0)

    def test_generation_and_end_reason(self):
        self.assertEqual(self.link.info()["generation"], 0)
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        self.assertEqual(self.link.info(), {"state": tg.CONNECTED, "generation": 1, "end_reason": None})
        self.remote_hang_up()
        self.assertEqual(self.link.info(), {"state": tg.NONE, "generation": 1, "end_reason": tg.END_REMOTE})


class TestVadPreload(unittest.TestCase):
    def link(self, preload):
        return tg.TelegramLink("owner", FakeTelethon, lambda c: FakeCalls(c), vad_factory=StubVAD,
                               vad_preload=preload, pulse=FakePulse())

    def test_start_loads_the_model_before_connecting(self):
        order = []

        class Client(FakeTelethon):
            async def connect(self):
                order.append("connect")
                await super().connect()

        link = tg.TelegramLink("owner", Client, lambda c: FakeCalls(c), vad_factory=StubVAD,
                               vad_preload=lambda: order.append("preload"), pulse=FakePulse())
        link.start()
        self.addCleanup(link.stop)
        self.assertEqual(order[0], "preload")

    def test_load_failure_fails_start(self):
        def boom():
            raise RuntimeError("silero load failed")
        link = self.link(boom)
        with self.assertRaisesRegex(RuntimeError, "silero load failed"):
            link.start()
        self.assertFalse(link._thread.is_alive())
        self.assertTrue(link._loop.is_closed())

    def test_factory_refuses_when_model_not_preloaded(self):
        with mock.patch.object(tg, "_silero_model", None):
            with self.assertRaisesRegex(RuntimeError, "not loaded"):
                tg.silero_vad_factory(1.0)


class TestRevokedSession(unittest.TestCase):
    def test_refuses_to_start_instead_of_prompting(self):
        class Revoked(FakeTelethon):
            authorized = False
        link = tg.TelegramLink("owner", Revoked, lambda c: FakeCalls(c), vad_factory=StubVAD,
                               vad_preload=lambda: None, pulse=FakePulse())
        with self.assertRaisesRegex(RuntimeError, "not authorized"):
            link.start()
        self.assertFalse(link._thread.is_alive())   # a failed start stops and closes its loop
        self.assertTrue(link._loop.is_closed())


class TestStop(unittest.TestCase):
    def test_stop_hangs_up_and_closes_the_loop(self):
        made = []
        link = tg.TelegramLink("owner", FakeTelethon, lambda c: made.append(FakeCalls(c)) or made[-1],
                               vad_factory=StubVAD, vad_preload=lambda: None, pulse=FakePulse())
        with mock.patch.multiple(tg, OPENER_MIN_SECONDS=0.004, OPENER_TAIL_SECONDS=0.02, REDIAL_SETTLE_SECONDS=0.0):
            link.start()
            link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
            link.stop()
        self.assertEqual(made[0].left, 1)
        self.assertFalse(link._thread.is_alive())
        self.assertTrue(link._loop.is_closed())

    def test_stop_is_not_taken_for_a_lost_link(self):
        link = tg.TelegramLink("owner", FakeTelethon, lambda c: FakeCalls(c), vad_factory=StubVAD,
                               vad_preload=lambda: None, pulse=FakePulse())
        link.start()
        client = link._client
        with self.assertNoLogs("speak.telegram", level="WARNING"):
            link.stop()
        self.assertEqual((client.connects, client.disconnects), (1, 1))


class TestLinkRecovery(LinkCase):
    """2026-12-01: Telegram reset the connection, Telethon's own reconnects failed ("Connection to
    Telegram failed 5 time(s)") and it gave up; nothing reconnected it, so calls failed with
    MTProtoClientNotConnected for 8 hours while the container looked healthy. The link now logs
    the loss at ERROR, reconnects the same client until it is back, and logs "telegram link ready"."""

    def setUp(self):
        super().setUp()
        p = mock.patch.multiple(tg, LINK_RETRY_FIRST_DELAY=0.01, LINK_RETRY_MAX_DELAY=0.02)
        p.start()
        self.addCleanup(p.stop)
        self.client = self.link._client

    def give_up(self, error):
        self.link._loop.call_soon_threadsafe(self.client.give_up, error)

    def test_a_dropped_link_that_telethon_gave_up_on_reconnects_and_logs_an_error(self):
        self.client.fail_connects = [ConnectionError("Connection to Telegram failed 5 time(s)"), TimeoutError()]
        with self.assertLogs("speak.telegram", level="INFO") as logs:
            self.give_up(ConnectionError("Connection to Telegram failed 5 time(s)"))
            self.wait_until(lambda: any("telegram link ready" in m for m in logs.output))
        errors = [m for m in logs.output if m.startswith("ERROR:")]
        self.assertIn("telegram link DOWN: ConnectionError: Connection to Telegram failed 5 time(s)", errors[0])
        self.assertEqual(sum("reconnect attempt" in m and "failed" in m for m in errors), 2)   # every failed retry
        self.assertEqual(sum("WARNING:" in m and "reconnect attempt" in m for m in logs.output), 3)
        self.assertIn("reconnected on attempt 3", next(m for m in logs.output if "telegram link ready" in m))
        self.assertEqual(self.client.connects, 4)   # start + three attempts, on the same client
        self.assertEqual(self.client.disconnects, 3)   # the dead client is cleared before every attempt
        self.assertIsNone(self.link._link_down)
        names = [e["event"] for e in self.link.events.recent(20)]
        self.assertEqual(names.count("telegram_link_down"), 1)
        self.assertEqual(names.count("telegram_link_retry_failed"), 2)
        self.assertEqual(names.count("telegram_link_ready"), 1)
        # Calls work again, and a second loss is supervised as well.
        self.assertEqual(self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00"), tg.ANSWERED)
        self.link.hang_up()
        with self.assertLogs("speak.telegram", level="INFO") as logs:
            self.give_up(ConnectionResetError(104, "Connection reset by peer"))
            self.wait_until(lambda: any("telegram link ready" in m for m in logs.output))
        self.assertTrue(logs.output[0].startswith("ERROR:") and "telegram link DOWN" in logs.output[0])

    def test_a_very_long_outage_keeps_retrying(self):
        # 2 ** 1024 overflows a float: the backoff must not, however many attempts it takes.
        self.client.fail_connects = [ConnectionError("down")] * 1100
        with mock.patch.multiple(tg, LINK_RETRY_FIRST_DELAY=0.0, LINK_RETRY_MAX_DELAY=0.0), \
                self.assertLogs("speak.telegram", level="INFO") as logs:
            self.give_up(ConnectionError("Connection to Telegram failed 5 time(s)"))
            self.wait_until(lambda: any("telegram link ready" in m for m in logs.output), timeout=30)
        self.assertIn("reconnected on attempt 1101", next(m for m in logs.output if "telegram link ready" in m))

    def test_a_cancelled_error_leaking_from_telethon_is_a_failed_attempt(self):
        self.client.fail_connects = [asyncio.CancelledError()]
        with self.assertLogs("speak.telegram", level="INFO") as logs:
            self.give_up(ConnectionError("Connection to Telegram failed 5 time(s)"))
            self.wait_until(lambda: any("telegram link ready" in m for m in logs.output))
        self.assertTrue(any("ERROR:" in m and "attempt 1 failed: CancelledError" in m for m in logs.output))
        self.assertFalse(self.link._link_task.done())

    def test_a_call_refuses_when_supervision_has_stopped(self):
        with self.assertLogs("speak.telegram", level="ERROR") as logs:
            self.link._loop.call_soon_threadsafe(self.link._link_task.cancel)
            self.wait_until(lambda: self.link._link_task.done())
        self.assertIn("telegram link supervision STOPPED", logs.output[0])
        with self.assertRaisesRegex(RuntimeError, "supervision has STOPPED"):
            self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        self.assertEqual(self.calls.plays, [])

    def test_a_call_while_the_link_is_down_says_so_and_dials_nothing(self):
        self.client.fail_connects = [ConnectionError("down")] * 1000
        with mock.patch.multiple(tg, LINK_RETRY_FIRST_DELAY=0.05, LINK_RETRY_MAX_DELAY=0.05):
            self.give_up(ConnectionError("Connection to Telegram failed 5 time(s)"))
            self.wait_until(lambda: self.link._link_down is not None)
            with self.assertRaisesRegex(RuntimeError, "telegram link DOWN .*reconnecting"):
                self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
            self.assertEqual(self.calls.plays, [])
            self.client.fail_connects = []
            self.wait_until(lambda: self.link._link_down is None)
        self.assertEqual(self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00"), tg.ANSWERED)


class TestRecord(LinkCase):
    def test_captures_speech_until_silence_after_the_cue(self):
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        cue = (0.5 * np.sin(2 * np.pi * 880 * np.arange(2400) / 24000)).astype(np.float32)   # 0.1 s
        result = {}
        t = threading.Thread(target=lambda: result.setdefault("audio", self.link.record(10, 0.3, 5, cue, 24000, turn=None)))
        t.start()
        self.wait_until(lambda: self.link._listening)
        loud = [f for f in self.calls.frames if f != bytes(tg.FRAME_BYTES)]
        self.assertEqual(len(loud), 10)   # the 0.1 s cue went out before listening began
        self.push_incoming(speech_frames(1.0) + speech_frames(0.6, loud=False))
        t.join(5)
        audio = result["audio"]
        self.assertEqual(audio.dtype, np.float32)
        self.assertGreater(len(audio) / tg.VAD_RATE, 0.9)   # the speech (plus pre-roll and tail)
        self.assertLess(len(audio) / tg.VAD_RATE, 2.0)

    def test_max_seconds_counts_from_the_start_of_speech(self):
        # Design 12.7: the cap counted from the ear opening plus the start timeout (an enrolment
        # ran 98 s against a 75 s cap). Speech from the start, a 4 s start timeout, a 0.4 s cap:
        # the capture ends about 0.4 s into the speech, not 4.4 s after the ear opened.
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        result = {}
        t = threading.Thread(target=lambda: result.setdefault("audio", self.link.record(0.4, 0.3, 4, None, 24000, turn=None)))
        t.start()
        self.wait_until(lambda: self.link._listening)
        feeder = threading.Thread(target=lambda: self.push_incoming(speech_frames(3.0), pace=0.01))
        feeder.start()
        t.join(5)
        self.assertFalse(t.is_alive())
        self.assertLess(len(result["audio"]) / tg.VAD_RATE, 1.5)
        feeder.join(5)

    def test_nobody_speaks(self):
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        self.assertIs(self.link.record(10, 0.3, 0.3, None, 24000, turn=None), tg.TIMEOUT)

    def test_the_capture_line_reports_speech_and_silence(self):
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        result = {}
        with self.assertLogs("speak.telegram", "INFO") as logs:
            t = threading.Thread(target=lambda: result.setdefault("audio", self.link.record(10, 0.6, 5, None, 24000, turn=None)))
            t.start()
            self.wait_until(lambda: self.link._listening)
            self.push_incoming(speech_frames(0.2, loud=False) + speech_frames(1.0) + speech_frames(1.0, loud=False))
            t.join(5)
            self.assertFalse(t.is_alive())
        line = next(m for m in logs.output if "capture:" in m)
        m = re.search(r"capture: ([\d.]+)s of speech, first speech ([\d.]+)s after the ear opened, "
                      r"ended after ([\d.]+)s of silence \(silence_seconds 0.6\)", line)
        self.assertIsNotNone(m, line)
        speech, first, silence = map(float, m.groups())
        self.assertAlmostEqual(speech, 1.0, delta=0.1)
        self.assertAlmostEqual(first, 0.2, delta=0.1)
        self.assertAlmostEqual(silence, 0.6, delta=0.1)

    def test_silero_silence_reads_the_iterators_quiet_run(self):
        class It:
            triggered, temp_end, current_sample = True, 1024, 4096
        vad = tg._SileroVad(It())
        self.assertEqual(vad.silence(), (1024, 3072))
        It.temp_end = 0
        self.assertIsNone(vad.silence())
        It.temp_end, It.triggered = 1024, False
        self.assertIsNone(vad.silence())

    def test_the_capture_keeps_the_vads_probability_per_block(self):
        # the tail diagnostic (docs/DESIGN_TURN_TAKING.md 4.5): one probability per block of the
        # returned audio, trimmed to the pre-roll with it
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        result = {}
        t = threading.Thread(target=lambda: result.setdefault("audio", self.link.record(10, 0.3, 5, None, 24000, turn=None)))
        t.start()
        self.wait_until(lambda: self.link._listening)
        self.push_incoming(speech_frames(1.0, loud=False) + speech_frames(1.0) + speech_frames(0.6, loud=False))
        t.join(5)
        audio, probs = result["audio"], self.link.last_capture_vad()
        self.assertEqual(len(probs) * tg.VAD_BLOCK, len(audio))
        self.assertLess(len(audio) / tg.VAD_RATE, 2.0)   # the leading quiet was trimmed to the pre-roll
        loud = np.sqrt(np.mean(audio.reshape(-1, tg.VAD_BLOCK) ** 2, axis=1)) > 0.02
        self.assertEqual(list(probs), [1.0 if x else 0.0 for x in loud])
        self.assertEqual(probs[-1], 0.0)

    def test_no_audio_has_no_vad_trace(self):
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        self.assertIs(self.link.record(10, 0.3, 0.3, None, 24000, turn=None), tg.TIMEOUT)
        with self.assertRaisesRegex(RuntimeError, "no audio"):
            self.link.last_capture_vad()

    def test_silero_probe_keeps_the_last_blocks_probability(self):
        class Model:
            resets = 0

            def __call__(self, x, sr):
                return SimpleNamespace(item=lambda: 0.42)

            def reset_states(self, batch_size=1):
                Model.resets += 1
        probe = tg._ProbeModel(Model())
        vad = tg._SileroVad(object(), probe)
        with self.assertRaisesRegex(RuntimeError, "not scored"):
            vad.prob()
        probe(None, tg.VAD_RATE)
        self.assertAlmostEqual(vad.prob(), 0.42)
        probe.reset_states()
        self.assertEqual(Model.resets, 1)

    def test_queue_chime_returns_before_the_chime_has_played(self):
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        cue = np.full(24000, 0.5, dtype=np.float32)   # 1 s
        t0 = time.monotonic()
        self.assertFalse(self.link.queue_chime(cue, 24000))
        self.assertLess(time.monotonic() - t0, 0.5)
        self.wait_until(lambda: sum(f != bytes(tg.FRAME_BYTES) for f in self.calls.frames) >= 90)

    def test_queue_chime_without_a_call_raises(self):
        with self.assertRaises(tg.CallEnded):
            self.link.queue_chime(np.zeros(100, dtype=np.float32), 24000)

    def test_hang_up_during_listen_raises(self):
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        threading.Timer(0.2, self.remote_hang_up).start()
        with self.assertRaisesRegex(tg.CallEnded, "during listen"):
            self.link.record(10, 0.3, 5, None, 24000, turn=None)

    def test_record_without_a_call_raises(self):
        with self.assertRaises(tg.CallEnded):
            self.link.record(10, 0.3, 5, None, 24000, turn=None)



class TestEndOfTurn(LinkCase):
    """The model end of turn and the net after every turn end (docs/DESIGN_TURN_TAKING.md 4.1, 4.3, 4.4)."""

    def setUp(self):
        super().setUp()
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        self.scores: list[int] = []   # the length of each audio the scorer was given

    def turn(self, p):
        def score(audio):
            self.scores.append(len(audio))
            return p
        return tg.EndOfTurn(score, 0.2, 0.95, BEEP, 24000)

    def capture(self, turn, frames, silence=1.0):
        result = {}
        t = threading.Thread(target=lambda: result.setdefault(
            "audio", self.link.record(10, silence, 5, None, 24000, turn=turn)))
        t.start()
        self.wait_until(lambda: self.link._listening)
        self.push_incoming(frames)
        t.join(5)
        self.assertFalse(t.is_alive())
        return result["audio"]

    def model_end(self):
        with self.assertLogs("speak.telegram", "INFO") as logs:
            audio = self.capture(self.turn(0.99), speech_frames(1.0) + speech_frames(0.4, loud=False))
        self.assertTrue(any("ended by the turn model (p 0.990)" in m for m in logs.output), logs.output)
        return audio

    def silence_end(self):
        return self.capture(self.turn(0.5), speech_frames(1.0) + speech_frames(1.4, loud=False))

    def loud(self):
        return sum(f != bytes(tg.FRAME_BYTES) for f in self.calls.frames)

    def continued(self):
        self.wait_until(lambda: events_named(self.link, tg.TURN_CONTINUED_EVENT))
        (e,) = events_named(self.link, tg.TURN_CONTINUED_EVENT)
        return e

    def test_a_high_score_at_the_beat_ends_the_turn_and_keeps_the_ear_open(self):
        audio = self.model_end()
        self.assertLess(len(audio) / tg.VAD_RATE, 1.0 + tg.PRE_ROLL_SECONDS + 0.4)
        self.assertEqual(len(self.scores), 1)   # once per silence
        (e,) = events_named(self.link, tg.END_OF_TURN_EVENT)
        self.assertEqual((e["p"], e["decision"], e["threshold"]), (0.99, "end", 0.95))
        self.assertGreaterEqual(e["beat_ms"], 200)
        self.assertEqual(self.link._continuation.rule, tg.RULE_MODEL)
        self.assertTrue(self.link._listening)
        self.assertIsNotNone(self.link._listen_until)

    def test_a_low_score_leaves_the_end_to_the_silence_rule_and_the_net_opens_the_same(self):
        # DECISION (Frank, 2026-12-05): the end-of-turn rule is unchanged; one net for either end
        with self.assertLogs("speak.telegram", "INFO") as logs:
            audio = self.silence_end()
        self.assertEqual(len(self.scores), 1)   # scored once; the silence rule still ended it
        (e,) = events_named(self.link, tg.END_OF_TURN_EVENT)
        self.assertEqual(e["decision"], "wait")
        self.assertTrue(any("under 0.95: waiting" in m for m in logs.output), logs.output)
        self.assertTrue(any("ended after" in m and "of silence (silence_seconds 1.0)" in m for m in logs.output))
        self.assertGreater(len(audio) / tg.VAD_RATE, 1.9)
        c = self.link._continuation
        self.assertEqual((c.rule, c.window), (tg.RULE_SILENCE, 1.0))
        self.assertTrue(self.link._listening)

    def test_each_silence_is_scored_once(self):
        frames = (speech_frames(0.6) + speech_frames(0.4, loud=False) + speech_frames(0.6)
                  + speech_frames(1.4, loud=False))
        self.capture(self.turn(0.1), frames)
        self.assertEqual([e["decision"] for e in events_named(self.link, tg.END_OF_TURN_EVENT)], ["wait", "wait"])

    def test_no_turn_never_scores_and_opens_no_net(self):
        self.capture(None, speech_frames(1.0) + speech_frames(1.4, loud=False))
        self.assertEqual(events_named(self.link, tg.END_OF_TURN_EVENT), [])
        self.assertIsNone(self.link._continuation)
        self.assertFalse(self.link._listening)

    def test_a_max_seconds_end_opens_no_net(self):
        audio = self.link_record_max()
        self.assertGreater(len(audio) / tg.VAD_RATE, 1.0)
        self.assertIsNone(self.link._continuation)
        self.assertFalse(self.link._listening)

    def link_record_max(self):
        result = {}
        t = threading.Thread(target=lambda: result.setdefault(
            "audio", self.link.record(1.0, 1.0, 5, None, 24000, turn=self.turn(0.1))))
        t.start()
        self.wait_until(lambda: self.link._listening)
        self.push_incoming(speech_frames(1.5))   # still talking at max_seconds
        t.join(5)
        return result["audio"]

    def test_a_scorer_failure_propagates(self):
        def broken(audio):
            raise RuntimeError("onnx failed")
        result = {}

        def run():
            try:
                self.link.record(10, 1.0, 5, None, 24000, turn=tg.EndOfTurn(broken, 0.2, 0.95, BEEP, 24000))
            except RuntimeError as e:
                result["error"] = e
        t = threading.Thread(target=run)
        t.start()
        self.wait_until(lambda: self.link._listening)
        self.push_incoming(speech_frames(1.0) + speech_frames(0.4, loud=False))
        t.join(5)
        self.assertIn("onnx failed", str(result["error"]))
        self.assertIsNone(self.link._continuation)

    def check_continued_at_once(self, rule):
        # The beep is queued when his speech is detected, before any op comes (design 4.4).
        before = self.loud()
        with self.assertLogs("speak.telegram", "INFO") as logs:
            self.push_incoming(speech_frames(0.8) + speech_frames(1.2, loud=False))
            e = self.continued()
        self.assertTrue(any(f"end of turn ({rule} rule): his speech continued" in m
                            and "ear-open beep (200 ms) queued" in m for m in logs.output), logs.output)
        self.assertEqual((e["rule"], e["ear_open_beep_ms"], e["chime_queued_ms"]), (rule, 200, None))
        self.assertLess(e["gap_ms"], 1000)
        self.assertGreaterEqual(e["detected_ms"], e["gap_ms"])
        self.assertGreaterEqual(e["beep_queued_ms"], e["detected_ms"])
        self.assertGreaterEqual(e["start_p"], 0.5)
        self.wait_until(lambda: self.loud() - before >= 20)   # the beep plays with no op waiting
        self.assertTrue(self.link._continuation.done.wait(1))
        self.assertTrue(self.link.resolve_continuation("converse", own=True))
        (r,) = events_named(self.link, tg.TURN_RESUMED_EVENT)
        self.assertEqual((r["op"], r["rule"]), ("converse", rule))
        self.assertLess(r["waited_ms"], 200)   # already continued: no wait
        self.assertIsNone(self.link._continuation)
        with self.assertRaisesRegex(ValueError, "no cue"):
            self.link.record(10, 1.0, 5, np.zeros(10, dtype=np.float32), 24000, turn=None, resume=True)
        sent = len(self.calls.frames)
        audio = self.link.record(10, 1.0, 5, None, 24000, turn=None, resume=True)
        self.assertLess(len(self.calls.frames) - sent, 5)   # record plays no cue: the watch queued the beep
        self.assertGreater(len(audio) / tg.VAD_RATE, 0.7)   # the continued words
        self.assertIsNone(self.link._carried)
        self.assertFalse(self.link._listening)
        self.assertEqual(self.loud() - before, 20)   # one 0.2 s beep

    def test_speech_after_a_model_end_continues_the_turn_and_beeps_at_once(self):
        self.model_end()
        self.check_continued_at_once(tg.RULE_MODEL)

    def test_speech_after_a_silence_rule_end_continues_the_turn_and_beeps_at_once(self):
        # the case from the 2026-12-05 call: p 0.008, the 2 s rule ended it, he went on
        self.silence_end()
        self.check_continued_at_once(tg.RULE_SILENCE)

    def test_his_words_during_the_beep_are_heard(self):
        # DECISION (Frank, 2026-12-05), design 4.4: chime, he keeps talking, beep. Frames arriving
        # while it plays stay queued for the resumed capture.
        self.model_end()
        self.push_incoming(speech_frames(0.3))
        self.continued()
        self.push_incoming(speech_frames(1.0) + speech_frames(1.2, loud=False))   # he talks through the beep
        self.assertTrue(self.link.resolve_continuation("converse", own=True))
        audio = self.link.record(10, 1.0, 5, None, 24000, turn=None, resume=True)
        self.assertGreater(len(audio) / tg.VAD_RATE, 1.2)   # 0.3 s before the beep and 1.0 s during and after it
        self.assertFalse(self.link.resolve_continuation("speak", own=True))
        self.assertEqual(len(events_named(self.link, tg.TURN_CONTINUED_EVENT)), 1)

    def test_the_chime_is_skipped_once_his_turn_continued(self):
        # path A: the reply's chime would tell him the ear closed while he is talking
        self.model_end()
        self.push_incoming(speech_frames(0.3))
        self.continued()
        self.wait_until(lambda: self.link._continuation.done.is_set() and self.loud() >= 20)   # the beep played
        self.assertTrue(self.link.queue_chime(np.full(2400, 0.5, dtype=np.float32), 24000))
        time.sleep(0.2)
        self.assertEqual(self.loud(), 20)   # the beep only, no chime
        self.assertTrue(self.link.resolve_continuation(tg.SAME_REPLY, own=True))
        self.assertEqual(events_named(self.link, tg.TURN_RESUMED_EVENT)[0]["op"], tg.SAME_REPLY)

    def test_the_chime_time_is_kept_for_the_echo_check(self):
        self.silence_end()
        self.assertFalse(self.link.queue_chime(np.full(2400, 0.5, dtype=np.float32), 24000))   # still open: queued
        self.push_incoming(speech_frames(0.5))
        e = self.continued()
        self.assertIsNotNone(e["chime_queued_ms"])
        self.assertLessEqual(e["chime_queued_ms"], e["detected_ms"])

    def test_no_speech_within_the_window_closes_the_ear_on_its_own(self):
        self.model_end()
        self.wait_until(lambda: not self.link._listening, timeout=2.0)   # no op needed to close it
        self.assertTrue(self.link._incoming.empty())
        before = self.loud()
        t0 = time.monotonic()
        self.assertFalse(self.link.resolve_continuation("speak", own=True))
        self.assertLess(time.monotonic() - t0, 0.2)
        (e,) = events_named(self.link, tg.CONTINUATION_DROPPED_EVENT)
        self.assertEqual((e["op"], e["own"], e["reason"], e["rule"]), ("speak", True, "no_speech", tg.RULE_MODEL))
        self.assertIsNone(self.link._continuation)
        self.assertEqual(self.loud(), before)   # no beep
        self.assertFalse(self.link.resolve_continuation("speak", own=True))   # nothing open: False at once
        self.assertEqual(len(events_named(self.link, tg.CONTINUATION_DROPPED_EVENT)), 1)

    def test_an_op_inside_the_window_waits_for_it(self):
        self.model_end()
        t_end = self.link._continuation.t_end
        self.assertFalse(self.link.resolve_continuation("speak", own=True))
        self.assertGreaterEqual(time.monotonic() - t_end, 1.0)   # the window (silence 1.0 here)
        self.assertLess(time.monotonic() - t_end, 1.4)
        (e,) = events_named(self.link, tg.CONTINUATION_DROPPED_EVENT)
        self.assertGreater(e["waited_ms"], 500)

    def test_speech_after_the_window_is_not_a_continuation(self):
        self.model_end()
        self.wait_until(lambda: not self.link._listening, timeout=2.0)
        self.push_incoming(speech_frames(0.5))
        self.assertFalse(self.link.resolve_continuation("speak", own=True))
        self.assertEqual(events_named(self.link, tg.TURN_CONTINUED_EVENT), [])
        self.assertTrue(self.link._incoming.empty())   # not queued: the ear is closed

    def test_another_sessions_op_drops_it_unread(self):
        self.model_end()
        t0 = time.monotonic()
        self.assertFalse(self.link.resolve_continuation("speak", own=False))
        self.assertLess(time.monotonic() - t0, 0.3)
        (e,) = events_named(self.link, tg.CONTINUATION_DROPPED_EVENT)
        self.assertEqual((e["own"], e["reason"], e["continued"]), (False, "other_session", False))
        self.assertTrue(self.link._incoming.empty())
        self.assertFalse(self.link._listening)

    def test_play_and_record_refuse_an_open_continuation(self):
        self.model_end()
        with self.assertRaisesRegex(RuntimeError, "unresolved end-of-turn continuation"):
            self.link.play(np.zeros(100, dtype=np.float32), 24000)
        with self.assertRaisesRegex(RuntimeError, "unresolved end-of-turn continuation"):
            self.link.record(10, 1.0, 5, None, 24000, turn=None)
        self.assertFalse(self.link.queue_chime(np.zeros(100, dtype=np.float32), 24000))   # the chime is allowed

    def test_resume_without_a_continued_turn_raises(self):
        with self.assertRaisesRegex(RuntimeError, "without a continued turn"):
            self.link.record(10, 1.0, 5, None, 24000, turn=None, resume=True)

    def test_the_call_ending_clears_the_continuation_and_stops_the_watch(self):
        self.model_end()
        c = self.link._continuation
        self.link.hang_up()
        self.assertIsNone(self.link._continuation)
        self.assertIsNone(self.link._listen_until)
        self.assertTrue(c.done.wait(1))
        (e,) = events_named(self.link, tg.CONTINUATION_DROPPED_EVENT)
        self.assertEqual((e["reason"], e["rule"]), ("call_ended", tg.RULE_MODEL))   # observed, so it is counted

    def test_a_watch_failure_is_raised_by_the_next_op(self):
        def factory(silence_seconds):
            if threading.current_thread().name == "continuation-watch":
                raise RuntimeError("silero failed")
            return StubVAD(silence_seconds)
        self.link._vad_factory = factory
        with self.assertLogs("speak.telegram", "INFO") as logs:
            self.capture(self.turn(0.99), speech_frames(1.0) + speech_frames(0.4, loud=False))
            self.wait_until(lambda: self.link._continuation.done.is_set())
        self.assertTrue(any(r.levelname == "ERROR" and "continuation watch failed" in r.getMessage()
                            for r in logs.records), logs.output)
        with self.assertRaisesRegex(RuntimeError, "continuation watch failed: RuntimeError: silero failed"):
            self.link.resolve_continuation("speak", own=True)
        self.assertEqual(events_named(self.link, tg.CONTINUATION_DROPPED_EVENT)[-1]["reason"], "watch_failed")
        self.assertIsNone(self.link._continuation)
        self.assertFalse(self.link._listening)
        self.link.play(np.zeros(100, dtype=np.float32), 24000)   # no longer refused

    def test_a_scorer_failure_is_recorded(self):
        def broken(audio):
            raise RuntimeError("onnx failed")
        t = threading.Thread(target=lambda: self.assertRaises(
            RuntimeError, self.link.record, 10, 1.0, 5, None, 24000,
            turn=tg.EndOfTurn(broken, 0.2, 0.95, BEEP, 24000)))
        t.start()
        self.wait_until(lambda: self.link._listening)
        self.push_incoming(speech_frames(1.0) + speech_frames(0.4, loud=False))
        t.join(5)
        (e,) = events_named(self.link, tg.END_OF_TURN_EVENT)
        self.assertEqual(e["decision"], "error")
        self.assertIn("onnx failed", e["error"])

    def test_a_continued_turn_whose_op_failed_is_dropped_by_the_next_op(self):
        self.model_end()
        self.push_incoming(speech_frames(0.8) + speech_frames(1.2, loud=False))
        self.continued()
        self.assertTrue(self.link.resolve_continuation("converse", own=True))
        # the op that resolved it fails before record(resume=True): the next op is not stuck
        with self.assertLogs("speak.telegram", "WARNING") as logs:
            self.assertFalse(self.link.resolve_continuation("speak", own=True))
        self.assertTrue(any("never heard" in m for m in logs.output), logs.output)
        self.assertEqual(events_named(self.link, tg.CONTINUATION_DROPPED_EVENT)[-1]["reason"], "op_failed")
        self.assertIsNone(self.link._carried)
        self.assertFalse(self.link._listening)
        self.link.play(np.zeros(100, dtype=np.float32), 24000)   # no longer refused

    def test_the_shared_vad_is_never_run_by_two_threads_at_once(self):
        # one Silero model is shared: the watch's last VAD call comes before the resumed capture's first
        active, overlaps = set(), []
        lock = threading.Lock()

        class Tracked(StubVAD):
            def __call__(inner, block):
                me = threading.get_ident()
                with lock:
                    if active - {me}:
                        overlaps.append(threading.current_thread().name)
                    active.add(me)
                try:
                    time.sleep(0.001)
                    return StubVAD.__call__(inner, block)
                finally:
                    with lock:
                        active.discard(me)
        self.link._vad_factory = Tracked
        self.model_end()
        self.push_incoming(speech_frames(0.8) + speech_frames(1.2, loud=False))
        self.assertTrue(self.link.resolve_continuation("converse", own=True))
        self.link.record(10, 1.0, 5, None, 24000, turn=None, resume=True)
        self.assertEqual(overlaps, [])

    def test_a_new_call_starts_with_no_continuation(self):
        self.model_end()
        # as if the call ended while the capture was scoring: the state outlived _end_call
        self.link.hang_up()
        self.link._continuation = tg._Continuation(tg.RULE_MODEL, 0.0, 1.0, (), b"", 0)
        self.link._carried = [(0.0, b"")]
        self.link._listening = True
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        self.assertIsNone(self.link._continuation)
        self.assertIsNone(self.link._carried)
        self.assertFalse(self.link._listening)
        self.link.play(np.zeros(100, dtype=np.float32), 24000)


def _not_answered_case(exc):
    class Case(LinkCase):
        ring = exc

        def test_maps_to_not_answered(self):
            self.assertEqual(self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00"), tg.NOT_ANSWERED)
            self.assertEqual(self.link.state(), tg.NONE)
            self.assertEqual(len(self.calls.plays), 1)   # never switched to raw frames
    Case.__name__ = f"TestNotAnswered_{type(exc).__name__}"
    return Case


TestDeclined = _not_answered_case(CallDeclined(USER_ID))
TestRingOut = _not_answered_case(TimedOutAnswer())
TestDiscarded = _not_answered_case(CallDiscarded(USER_ID))


class TestUnexpectedFailure(LinkCase):
    ring = ConnectionError("network down")

    def test_raises_and_resets(self):
        with self.assertRaisesRegex(ConnectionError, "network down"):
            self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        self.assertEqual(self.link.state(), tg.NONE)


class TestPcmHelpers(unittest.TestCase):
    def test_to_call_pcm_is_48k_stereo_s16(self):
        pcm = tg.to_call_pcm(np.zeros(24000, dtype=np.float32), 24000)   # 1 s at 24 kHz
        self.assertEqual(len(pcm), 48000 * 2 * 2)

    def test_short_opener_raises_instead_of_padding(self):
        path = os.path.join(tempfile.mkdtemp(prefix="opener-"), "o.wav")
        self.addCleanup(shutil.rmtree, os.path.dirname(path), True)
        with self.assertRaisesRegex(ValueError, "at least 6s"):
            tg.write_opener(path, np.zeros(12000, dtype=np.float32), 24000)   # 0.5 s of speech
        self.assertFalse(os.path.exists(path))

    def test_opener_at_the_minimum_is_written_as_48k_mono(self):
        path = os.path.join(tempfile.mkdtemp(prefix="opener-"), "o.wav")
        self.addCleanup(shutil.rmtree, os.path.dirname(path), True)
        seconds = tg.write_opener(path, np.zeros(int(tg.OPENER_MIN_SECONDS * 24000), dtype=np.float32), 24000)
        self.assertEqual(seconds, tg.OPENER_MIN_SECONDS)
        with wave.open(path) as w:
            self.assertEqual((w.getframerate(), w.getnchannels()), (48000, 1))

    def test_long_greeting_is_not_cut(self):
        path = os.path.join(tempfile.mkdtemp(prefix="opener-"), "o.wav")
        self.addCleanup(shutil.rmtree, os.path.dirname(path), True)
        self.assertAlmostEqual(tg.write_opener(path, np.zeros(24000 * 8, dtype=np.float32), 24000), 8.0, places=3)


if __name__ == "__main__":
    unittest.main()


class AcceptedCase(LinkCase):
    """The fake callee accepts (a RawCallUpdate reaches the link), then play() raises `ring`."""

    def setUp(self):
        super().setUp()
        self.calls.accept_before_ring_error = True


def _call(link):
    return link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")


class TestAudioFailure(AcceptedCase):
    ring = ntgcalls.TelegramServerError()   # empty message, as seen live

    def test_distinct_result_and_clean_teardown(self):
        out = _call(self.link)
        self.assertEqual(out, tg.AUDIO_FAILED_PREFIX + "TelegramServerError")
        self.assertTrue(tg.is_audio_failure(out))
        self.assertEqual(self.link.state(), tg.NONE)
        self.assertEqual(self.link.info()["end_reason"], tg.END_FAILED)
        self.assertEqual(self.calls.left, 1)

    def test_the_same_link_places_the_next_call(self):
        """The failure ends this call attempt only: the link (no restart) dials and connects again."""
        self.assertTrue(tg.is_audio_failure(_call(self.link)))
        self.calls.ring, self.calls.accept_before_ring_error = "answer", False
        self.assertEqual(_call(self.link), tg.ANSWERED)
        self.assertEqual(self.link.state(), tg.CONNECTED)
        self.assertEqual(self.link.info()["generation"], 2)

    def test_a_connection_ntgcalls_still_holds_refuses_the_next_call(self):
        """A teardown whose leave_call failed leaves ntgcalls holding the chat: the next call
        raises before dialing, never a silent "answered" on the stale connection."""
        self.assertTrue(tg.is_audio_failure(_call(self.link)))
        self.calls._binding.held.add(USER_ID)
        plays = len(self.calls.plays)
        with self.assertRaisesRegex(RuntimeError, "ntgcalls still holds a connection"):
            _call(self.link)
        self.assertEqual(len(self.calls.plays), plays)   # nothing was dialed
        self.assertEqual(self.link.state(), tg.NONE)

    def test_events_tell_the_story(self):
        _call(self.link)
        events = self.link.events.recent(50)
        self.assertEqual([e["event"] for e in events],
                         ["requested", "ringing", "accepted", "audio_failed", "ended"])
        self.assertEqual(len({e["call_id"] for e in events}), 1)
        self.assertEqual(events[3]["error"], "TelegramServerError")
        self.assertEqual(events[4]["reason"], tg.END_FAILED)
        self.assertIn("duration_s", events[4])


class TestServerErrorWithoutAcceptance(LinkCase):
    ring = ntgcalls.TelegramServerError()   # clear_call during ring: the callee never accepted

    def test_is_a_decline_not_an_audio_failure(self):
        out = _call(self.link)
        self.assertEqual(out, tg.NOT_ANSWERED)
        self.assertFalse(tg.is_audio_failure(out))
        self.assertEqual(self.link.state(), tg.NONE)
        self.assertEqual(self.link.info()["end_reason"], tg.END_NOT_ANSWERED)
        self.assertIn("discarded_before_accept", [e["event"] for e in self.link.events.recent(50)])


class TestOtherNtgcallsErrorsRaise(AcceptedCase):
    ring = ntgcalls.FFmpegError("ffprobe not installed")

    def test_raises_loudly_even_after_acceptance(self):
        with self.assertRaises(ntgcalls.FFmpegError):
            _call(self.link)
        self.assertEqual(self.link.state(), tg.NONE)
        self.assertEqual(self.link.info()["end_reason"], tg.END_FAILED)
        self.assertEqual(self.calls.left, 1)
        self.assertNotIn("audio_failed", [e["event"] for e in self.link.events.recent(50)])


class TestOtherNtgcallsErrorWithoutAcceptance(LinkCase):
    ring = ntgcalls.FileError("no such file")

    def test_raises(self):
        with self.assertRaises(ntgcalls.FileError):
            _call(self.link)
        self.assertEqual(self.link.state(), tg.NONE)


class TestAudioFailureOnRawSwitch(LinkCase):
    def _failing_switch(self, error):
        async def failing_play(chat_id, stream, config=None):
            if config is None:
                raise error
        self.calls.play = failing_play

    def test_server_error_after_answer_is_reported(self):
        self._failing_switch(ntgcalls.TelegramServerError())
        out = _call(self.link)
        self.assertEqual(out, tg.AUDIO_FAILED_PREFIX + "TelegramServerError")
        self.assertEqual(self.link.state(), tg.NONE)
        self.assertEqual(self.calls.left, 1)

    def test_other_ntgcalls_error_after_answer_raises(self):
        self._failing_switch(ntgcalls.ConnectionError("rtc down"))
        with self.assertRaises(ntgcalls.ConnectionError):
            _call(self.link)
        self.assertEqual(self.link.state(), tg.NONE)
        self.assertEqual(self.calls.left, 1)


class TestBusy(LinkCase):
    ring = CallBusy(USER_ID)

    def test_busy_is_its_own_outcome(self):
        self.assertEqual(_call(self.link), tg.BUSY)
        self.assertNotEqual(tg.BUSY, tg.NOT_ANSWERED)
        self.assertEqual(self.link.state(), tg.NONE)
        self.assertEqual(self.link.info()["end_reason"], tg.END_BUSY)
        self.assertEqual(len(self.calls.plays), 1)   # never switched to raw frames
        self.assertIn("busy", [e["event"] for e in self.link.events.recent(50)])


class TestEventLog(unittest.TestCase):
    def test_ring_buffer_keeps_the_newest(self):
        log = tg.CallEventLog(size=3)
        for i in range(5):
            log.record("c", "e", i=i)
        self.assertEqual([e["i"] for e in log.recent(10)], [2, 3, 4])
        self.assertEqual([e["i"] for e in log.recent(2)], [3, 4])

    def test_describe(self):
        self.assertEqual(tg.describe(ntgcalls.TelegramServerError()), "TelegramServerError")
        self.assertEqual(tg.describe(ValueError("x")), "ValueError: x")


class TestAnsweredEvents(LinkCase):
    def test_success_path_events(self):
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        names = [e["event"] for e in self.link.events.recent(50)]
        names = [n for n in names if not n.startswith("audio_") and n != "opener_written"]
        self.assertEqual(names[:5], ["requested", "ringing", "answered_media_connected", "recording", "raw_frames"])
        self.assertEqual(names[5], "connected")

    def test_playback_timeline_events(self):
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        self.link.play(np.zeros(2400, dtype=np.float32), 24000)
        names = [e["event"] for e in self.link.events.recent(100)]
        for n in ("first_frame_sent", "playback_queued", "audio_out_start", "playback_done"):
            self.assertIn(n, names)
        self.assertLess(names.index("connected"), names.index("playback_queued"))
        self.assertLess(names.index("audio_out_start"), names.index("playback_done"))


def events_named(link, name):
    return [e for e in link.events.recent(500) if e["event"] == name]


class TestAudioStats(unittest.TestCase):
    def test_peak_rms_and_zero_frames(self):
        st = tg.AudioStats()
        st.add(bytes(tg.FRAME_BYTES))                     # all zero
        st.add(speech_frames(0.01)[0])                    # 0.3 FS sine
        f = st.fields()
        self.assertEqual((f["frames"], f["zero_frames"]), (2, 1))
        self.assertAlmostEqual(f["peak"], 0.3 * 32767, delta=5)
        # half the frames are silent, so RMS is 0.3/sqrt(2)/sqrt(2) of full scale
        self.assertAlmostEqual(f["rms"], 0.3 * 32767 / 2, delta=60)
        st.reset()
        self.assertEqual(st.fields()["frames"], 0)
        self.assertIsNone(st.fields()["peak_dbfs"])

    def test_wav_stats(self):
        path = os.path.join(tempfile.mkdtemp(prefix="wavstats-"), "o.wav")
        self.addCleanup(shutil.rmtree, os.path.dirname(path), True)
        tone = (0.5 * np.sin(2 * np.pi * 440 * np.arange(24000) / 24000)).astype(np.float32)
        with mock.patch.object(tg, "OPENER_MIN_SECONDS", 0.5):
            tg.write_opener(path, tone, 24000)
        st = tg.wav_stats(path)
        self.assertAlmostEqual(st["peak"], 0.5 * 32767, delta=100)
        self.assertAlmostEqual(st["rms"], 0.5 * 32767 / 2 ** 0.5, delta=80)


class TestAmplitudeEvents(LinkCase):
    def setUp(self):
        super().setUp()
        for name, value in (("STATS_FAST_INTERVAL", 0.05), ("STATS_FAST_SECONDS", 0.2), ("STATS_SLOW_INTERVAL", 0.1)):
            p = mock.patch.object(tg, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.link.audio_stats = True

    def test_no_audio_events_while_debug_is_off(self):
        self.link.audio_stats = False
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        self.push_incoming(speech_frames(0.05, loud=True))
        time.sleep(0.3)
        self.link.hang_up()
        names = {e["event"] for e in self.link.events.recent(500)}
        self.assertFalse(names & {"opener_written", "audio_in", "audio_out", "audio_opener_out"})

    def test_turning_it_on_mid_call_starts_the_events(self):
        self.link.audio_stats = False
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        self.link.audio_stats = True
        self.wait_until(lambda: len(events_named(self.link, "audio_in")) >= 1)

    def test_opener_written_event(self):
        tone = (0.5 * np.sin(2 * np.pi * 440 * np.arange(2400) / 24000)).astype(np.float32)
        self.link.call(tone, 24000, CALLER, "80FF00")
        (e,) = events_named(self.link, "opener_written")
        self.assertAlmostEqual(e["duration_s"], 0.1, places=3)
        self.assertAlmostEqual(e["peak"], 0.5 * 32767, delta=100)
        self.assertGreater(e["rms"], 1000)

    def test_incoming_summary_counts_all_frames_even_when_not_listening(self):
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        self.push_incoming(speech_frames(0.05, loud=True) + speech_frames(0.03, loud=False))   # not listening
        self.assertEqual(self.link._incoming.qsize(), 0)
        self.wait_until(lambda: sum(e["frames"] for e in events_named(self.link, "audio_in")) >= 8)
        evs = events_named(self.link, "audio_in")
        self.assertEqual(sum(e["frames"] for e in evs), 8)
        self.assertEqual(sum(e["zero_frames"] for e in evs), 3)
        self.assertAlmostEqual(max(e["peak"] for e in evs), 0.3 * 32767, delta=5)
        for key in ("phase", "window_s", "rms", "peak_dbfs", "rms_dbfs"):
            self.assertIn(key, evs[0])
        self.assertEqual(evs[-1]["phase"], "raw")

    def test_summary_is_emitted_even_with_no_frames(self):
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        self.wait_until(lambda: len(events_named(self.link, "audio_in")) >= 3)
        self.assertTrue(all(e["frames"] == 0 for e in events_named(self.link, "audio_in")))

    def test_outgoing_summary_separates_audio_and_silence(self):
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        tone = (0.3 * np.sin(2 * np.pi * 440 * np.arange(12000) / 24000)).astype(np.float32)   # 0.5 s
        self.link.play(tone, 24000)
        self.wait_until(lambda: sum(e["audio_frames"] for e in events_named(self.link, "audio_out")) >= 50)
        evs = events_named(self.link, "audio_out")
        self.assertEqual(sum(e["audio_frames"] for e in evs), 50)
        self.assertEqual(sum(e["frames"] for e in evs), sum(e["audio_frames"] + e["silence_frames"] for e in evs))
        self.assertGreater(sum(e["silence_frames"] for e in evs), 0)
        self.assertAlmostEqual(max(e["audio_peak"] for e in evs), 0.3 * 32767, delta=5)
        self.assertGreater(max(e["audio_rms"] for e in evs), 3000)

    def test_stats_stop_with_the_call_after_a_final_summary(self):
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        self.link.hang_up()
        n = len(events_named(self.link, "audio_in"))
        self.assertGreaterEqual(n, 1)
        time.sleep(0.3)
        self.assertEqual(len(events_named(self.link, "audio_in")), n)
        self.assertIsNone(self.link._stats_task)

    def test_opener_phase_probe_reports_not_exposed_when_no_outgoing_frames(self):
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
        (e,) = events_named(self.link, "audio_opener_out")
        self.assertFalse(e["exposed"])
        self.assertEqual(e["frames"], 0)

    def test_opener_phase_probe_counts_outgoing_frames_if_reported(self):
        def during_opener():
            time.sleep(0.005)
            for f in speech_frames(0.03):
                self.emit(StreamFrames(USER_ID, Direction.OUTGOING, Device.MICROPHONE, [Frame(1, f, Frame.Info())]))
        with mock.patch.object(tg, "OPENER_TAIL_SECONDS", 0.3):
            th = threading.Thread(target=lambda: self.wait_until(lambda: self.link.state() == tg.CONNECTED) or during_opener())
            th.start()
            self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")
            th.join()
        (e,) = events_named(self.link, "audio_opener_out")
        self.assertTrue(e["exposed"])
        self.assertEqual(e["frames"], 3)
        self.assertAlmostEqual(e["peak"], 0.3 * 32767, delta=5)


def sine(seconds: float, freq: float = 440.0, rate: int = 24000) -> np.ndarray:
    """A loud tone whose 10 ms frames are never all zero (a whole number of frames at 24 kHz)."""
    return (0.3 * np.sin(2 * np.pi * freq * np.arange(int(seconds * rate)) / rate)).astype(np.float32)


class TestPlayStream(LinkCase):
    """play_stream (docs/DESIGN_STREAMED_SPEECH.md): each segment plays as its producer yields it."""

    SILENCE = bytes(tg.FRAME_BYTES)

    def setUp(self):
        super().setUp()
        self.link.call(np.zeros(100, dtype=np.float32), 24000, CALLER, "80FF00")

    def loud(self, frames=None):
        return [f for f in (self.calls.frames if frames is None else frames) if f != self.SILENCE]

    def summary(self):
        done = events_named(self.link, "speech_stream_done")
        self.assertEqual(len(done), 1)
        return done[0]

    def test_first_segment_plays_before_the_second_is_produced(self):
        def produce():
            yield sine(0.3)
            # Still inside the producer: the first segment must already be on the call.
            self.wait_until(lambda: len(self.loud()) >= 5)
            yield sine(0.3, 660.0)

        self.assertAlmostEqual(self.link.play_stream(produce(), 24000, "80FF00"), 0.6)
        self.assertEqual(len(self.loud()), 60)

    def test_segments_in_time_play_contiguously_without_underrun(self):
        a, b, c = sine(0.2), sine(0.3, 550.0), sine(0.1, 660.0)
        n0 = len(self.calls.frames)
        self.link.play_stream(iter([a, b, c]), 24000, "80FF00")
        sent = self.calls.frames[n0:]
        first = next(i for i, f in enumerate(sent) if f != self.SILENCE)
        self.assertEqual(sent[first:first + 60], self.loud(sent))   # 60 loud frames back to back
        self.assertEqual(b"".join(self.loud(sent)), tg.to_call_pcm(a, 24000) + tg.to_call_pcm(b, 24000)
                         + tg.to_call_pcm(c, 24000))
        self.assertEqual(events_named(self.link, "speak_underrun"), [])
        s = self.summary()
        self.assertEqual((s["segments"], s["audio_ms"], s["underruns"], s["underrun_ms"], s["aborted"]),
                         (3, 600, 0, 0, False))

    def test_a_slow_producer_gets_silence_between_segments_and_an_underrun_event(self):
        a, b = sine(0.2), sine(0.2, 660.0)

        def produce():
            yield a
            time.sleep(0.5)   # synthesis slower than the 0.2 s that is playing
            yield b

        n0 = len(self.calls.frames)
        self.link.play_stream(produce(), 24000, "80FF00")
        sent = self.calls.frames[n0:]
        # The audio itself is exact: nothing sped up, dropped or repeated.
        self.assertEqual(b"".join(self.loud(sent)), tg.to_call_pcm(a, 24000) + tg.to_call_pcm(b, 24000))
        first = next(i for i, f in enumerate(sent) if f != self.SILENCE)
        gap = sent[first + 20:]
        silent_between = next(i for i, f in enumerate(gap) if f != self.SILENCE)
        (u,) = events_named(self.link, "speak_underrun")
        self.assertEqual(u["before_segment"], 2)
        self.assertEqual(u["gap_ms"], silent_between * 10)   # exactly the silence the pump sent
        self.assertTrue(150 <= u["gap_ms"] <= 600, u)
        s = self.summary()
        self.assertEqual((s["underruns"], s["underrun_ms"], s["segments"]), (1, u["gap_ms"], 2))

    def test_the_wait_for_the_first_segment_is_latency_not_underrun(self):
        def produce():
            time.sleep(0.15)
            yield sine(0.1)

        self.link.play_stream(produce(), 24000, "80FF00")
        s = self.summary()
        self.assertGreaterEqual(s["first_audio_ms"], 140)
        self.assertEqual(s["underruns"], 0)
        queued = events_named(self.link, "playback_queued")[-1]
        self.assertEqual(queued["segment"], 1)
        self.assertGreaterEqual(queued["produce_ms"], 140)

    def test_a_producer_error_stops_the_speech_and_propagates(self):
        def produce():
            yield sine(2.0)
            raise ValueError("kokoro broke")

        with self.assertRaisesRegex(ValueError, "kokoro broke"):
            self.link.play_stream(produce(), 24000, "80FF00")
        self.assertEqual(len(self.link._outgoing), 0)
        n = len(self.loud())
        time.sleep(0.15)
        self.assertEqual(len(self.loud()), n)   # nothing plays after the error
        s = self.summary()
        self.assertTrue(s["aborted"])
        self.assertEqual(s["error"], "ValueError: kokoro broke")
        self.assertEqual(self.link.state(), tg.CONNECTED)   # the call itself is untouched

    def test_remote_hang_up_mid_stream_raises_call_ended(self):
        def produce():
            yield sine(2.0)
            self.remote_hang_up()
            yield sine(0.5)

        with self.assertRaisesRegex(tg.CallEnded, "ended during playback"):
            self.link.play_stream(produce(), 24000, "80FF00")
        self.assertTrue(self.summary()["aborted"])

    def test_remote_hang_up_while_the_last_segment_plays_raises_call_ended(self):
        threading.Timer(0.1, self.remote_hang_up).start()
        with self.assertRaisesRegex(tg.CallEnded, "ended during playback"):
            self.link.play_stream(iter([sine(2.0)]), 24000, "80FF00")

    def test_no_audio_raises(self):
        with self.assertRaisesRegex(RuntimeError, "got no audio"):
            self.link.play_stream(iter([]), 24000, "80FF00")
        self.assertTrue(self.summary()["aborted"])

    def test_pump_stalls_during_the_stream_are_counted(self):
        def produce():
            yield sine(0.4)
            time.sleep(0.05)
            self.link._loop.call_soon_threadsafe(time.sleep, 0.15)   # block the loop: the pump falls behind
            time.sleep(0.05)
            yield sine(0.2)

        self.link.play_stream(produce(), 24000, "80FF00")
        s = self.summary()
        self.assertGreaterEqual(s["pump_stalls"], 1)
        self.assertGreaterEqual(s["max_pump_lag_ms"], 50)

    def test_plain_play_reports_pump_timing(self):
        self.link.play(sine(0.1), 24000)
        done = events_named(self.link, "playback_done")[-1]
        self.assertIn("max_pump_lag_ms", done)
        self.assertEqual(done["pump_stalls"], 0)


class TestPlayStreamWithoutCall(LinkCase):
    def test_raises_before_the_producer_is_touched(self):
        touched = []

        def produce():
            touched.append(True)
            yield sine(0.1)

        with self.assertRaisesRegex(tg.CallEnded, "no connected"):
            self.link.play_stream(produce(), 24000, "80FF00")
        self.assertEqual(touched, [])
        self.assertEqual(events_named(self.link, "speech_stream_done"), [])
