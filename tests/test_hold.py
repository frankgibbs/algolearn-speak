"""Release 2 of docs/DESIGN_INTERRUPT.md: "hold on" / "continue" (owner approval 2026-10-16).

Three layers, each with fakes as the other test files use (no CUDA, no Telegram):
- TelegramLink.play_watched / watch_for and the watch's utterance guards, against the fake
  py-tgcalls of test_speak_telegram (real pump, StubVAD, scripted owner audio).
- SpeakService's hold loop (cut, resume at the cut sentence, expiry hangs up, converse does
  not listen), against a scripted fake link and fake engines.
- The thin client's budgets and result formatting, and that it still imports no numpy.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import weakref
import zoneinfo
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)   # the link test harness

import speak_engines as eng  # noqa: E402
import speak_mood as mood  # noqa: E402
import speak_personas as sp  # noqa: E402
import speak_protocol as proto  # noqa: E402
import speak_server as client  # noqa: E402
import speak_speakers as spk  # noqa: E402
import speak_telegram as tg  # noqa: E402
import speak_telegram_daemon as d  # noqa: E402
from test_speak_telegram import CALLER, LinkCase, events_named, sine, speech_frames  # noqa: E402

RATE = 24000
SILENCE = bytes(tg.FRAME_BYTES)


def NEVER_LEFT() -> bool:   # noqa: N802 - a constant-like predicate: the request's client stays
    return False


def say(leading: float, speech: float, tail: float = 0.6) -> list[bytes]:
    """Owner audio: `leading` s of quiet, `speech` s of voice, `tail` s of quiet (ends the utterance)."""
    return speech_frames(leading, loud=False) + speech_frames(speech) + speech_frames(tail, loud=False)


class Classifier:
    """Stands in for SpeakService.classify: every candidate is heard as `phrase`."""

    def __init__(self, phrase: str | None, text: str = "hold on") -> None:
        self.phrase = phrase
        self.text = text
        self.calls: list[float] = []   # seconds of audio per candidate

    def __call__(self, audio: np.ndarray) -> tg.Classified:
        self.calls.append(len(audio) / tg.VAD_RATE)
        return tg.Classified(self.phrase, self.text)


# ---------------------------------------------------------------------------- the link

class WatchCase(LinkCase):
    def setUp(self):
        super().setUp()
        self.link.call(np.zeros(100, dtype=np.float32), RATE, CALLER, "80FF00")

    def loud(self, frames):
        return [f for f in frames if f != SILENCE]

    def owner_says(self, frames: list[bytes]) -> threading.Thread:
        """Push the owner's frames once the watch is on (it drops anything queued before)."""
        def run():
            self.wait_until(lambda: self.link._watching)
            self.push_incoming(frames)
        t = threading.Thread(target=run)
        t.start()
        return t

    def candidates(self):
        return events_named(self.link, "watch_candidate")


class TestPlayWatched(WatchCase):
    def test_everything_plays_when_nobody_speaks(self):
        a, b = sine(0.2), sine(0.3, 660.0)
        n0 = len(self.calls.frames)
        out = self.link.play_watched(iter([("a", a), ("b", b)]), RATE, Classifier("hold"), proto.ACCEPT_PLAYING, "80FF00")
        pcm = tg.to_call_pcm(a, RATE) + tg.to_call_pcm(b, RATE)
        self.assertEqual(out, tg.PlayOutcome(None, len(pcm), None, 0.5))
        self.assertEqual(b"".join(self.loud(self.calls.frames[n0:])), pcm)
        self.assertFalse(self.link._watching)
        (done,) = events_named(self.link, "speech_stream_done")
        self.assertNotIn("cut", done)
        self.assertEqual(events_named(self.link, "playback_cut"), [])

    def test_hold_cuts_the_speech_at_once_and_names_the_playing_segment(self):
        classify = Classifier("hold")
        a, b = sine(2.0), sine(2.0, 660.0)
        n0 = len(self.calls.frames)
        t = self.owner_says(say(1.0, 0.5))
        out = self.link.play_watched(iter([("a", a), ("b", b)]), RATE, classify, proto.ACCEPT_PLAYING, "80FF00")
        t.join(5)
        self.assertEqual(out.command, proto.CMD_HOLD)
        self.assertEqual(out.cut_tag, "a")   # cut inside the first 2 s segment
        self.assertLess(out.played_bytes, len(tg.to_call_pcm(a, RATE)))
        self.assertAlmostEqual(out.seconds, out.played_bytes / (tg.FRAME_BYTES * 100))
        time.sleep(0.2)
        self.assertEqual(self.link._outgoing, bytearray())   # nothing left to play
        sent = self.loud(self.calls.frames[n0:])
        self.assertEqual(len(sent) * tg.FRAME_BYTES, out.played_bytes)   # silence from the cut on
        (c,) = self.candidates()
        self.assertEqual((c["result"], c["matched"], c["acted"], c["mode"]), ("transcribed", "hold", True, "playing"))
        self.assertNotIn("text", c)   # the transcript only while debug is on
        self.assertTrue(400 <= c["length_ms"] <= 700, c)
        self.assertGreaterEqual(c["leading_silence_ms"], 800)
        (cut,) = events_named(self.link, "playback_cut")
        self.assertEqual(cut["command"], proto.CMD_HOLD)
        self.assertIn("command_latency_ms", cut)
        self.assertGreater(cut["dropped_ms"], 0)
        (done,) = events_named(self.link, "speech_stream_done")
        self.assertEqual((done["cut"], done["aborted"]), (proto.CMD_HOLD, False))
        self.assertFalse(self.link._watching)

    def test_the_transcript_is_recorded_while_debug_is_on(self):
        self.link.audio_stats = True
        t = self.owner_says(say(1.0, 0.5))
        self.link.play_watched(iter([("a", sine(2.0))]), RATE, Classifier(None, "hello there"), proto.ACCEPT_PLAYING, "80FF00")
        t.join(5)
        (c,) = self.candidates()
        self.assertEqual((c["text"], c["matched"], c["acted"]), ("hello there", None, False))

    def _dropped(self, frames: list[bytes]) -> tuple[dict, Classifier]:
        classify = Classifier("hold")
        t = self.owner_says(frames)
        out = self.link.play_watched(iter([("a", sine(2.5))]), RATE, classify, proto.ACCEPT_PLAYING, "80FF00")
        t.join(5)
        self.assertIsNone(out.command)   # played to the end
        (c,) = self.candidates()
        self.assertEqual(c["result"], "dropped")
        self.assertEqual(classify.calls, [])   # never transcribed
        return c, classify

    def test_no_leading_pause_is_dropped_untranscribed(self):
        c, _ = self._dropped(say(0.3, 0.5))
        self.assertEqual(c["reason"], "no_leading_pause")

    def test_too_short_is_dropped_untranscribed(self):
        c, _ = self._dropped(say(1.0, 0.1))
        self.assertEqual(c["reason"], "too_short")

    def test_too_long_is_dropped_untranscribed(self):
        c, _ = self._dropped(say(1.0, 2.5))
        self.assertEqual(c["reason"], "too_long")

    def test_the_leading_pause_counts_from_the_end_of_the_previous_utterance(self):
        # "... and hold on" mid-sentence: 0.3 s after an utterance is 0.7 s of non-speech
        # (the 0.4 s that ended it plus 0.3 s), under the 0.8 s guard.
        classify = Classifier(None, "so the plan is")
        frames = say(1.0, 1.0, tail=0.0) + speech_frames(0.7, loud=False) + speech_frames(0.5) \
            + speech_frames(0.6, loud=False)
        t = self.owner_says(frames)
        out = self.link.play_watched(iter([("a", sine(3.0))]), RATE, classify, proto.ACCEPT_PLAYING, "80FF00")
        t.join(5)
        first, second = self.candidates()
        self.assertEqual(first["result"], "transcribed")   # 1.0 s after 1.0 s of quiet: a candidate
        self.assertEqual((second["result"], second["reason"]), ("dropped", "no_leading_pause"))
        self.assertTrue(600 <= second["leading_silence_ms"] < 800, second)
        self.assertEqual(len(classify.calls), 1)   # the second was never transcribed
        self.assertIsNone(out.command)

    def test_continue_while_playing_does_nothing(self):
        t = self.owner_says(say(1.0, 0.5))
        out = self.link.play_watched(iter([("a", sine(2.0))]), RATE, Classifier(proto.CMD_RESUME, "continue"),
                                     proto.ACCEPT_PLAYING, "80FF00")
        t.join(5)
        self.assertIsNone(out.command)
        (c,) = self.candidates()
        self.assertEqual((c["matched"], c["acted"]), (proto.CMD_RESUME, False))

    def test_let_me_interrupt_while_playing_cuts_the_speech(self):
        t = self.owner_says(say(1.0, 0.5))
        out = self.link.play_watched(iter([("a", sine(2.0)), ("b", sine(2.0))]), RATE,
                                     Classifier(proto.CMD_INTERRUPT, "let me interrupt"),
                                     proto.ACCEPT_PLAYING, "80FF00")
        t.join(5)
        self.assertEqual(out.command, proto.CMD_INTERRUPT)
        (c,) = self.candidates()
        self.assertEqual((c["matched"], c["acted"]), (proto.CMD_INTERRUPT, True))

    def test_a_drop_during_watched_playback_raises_call_ended(self):
        threading.Timer(0.3, self.remote_hang_up).start()
        with self.assertRaises(tg.CallEnded):
            self.link.play_watched(iter([("a", sine(2.0))]), RATE, Classifier(None), proto.ACCEPT_PLAYING, "80FF00")
        self.assertFalse(self.link._watching)
        (done,) = events_named(self.link, "speech_stream_done")
        self.assertTrue(done["aborted"])

    def test_a_producer_failure_aborts_and_propagates(self):
        def produce():
            yield "a", sine(0.2)
            raise RuntimeError("kokoro failed")

        with self.assertRaisesRegex(RuntimeError, "kokoro failed"):
            self.link.play_watched(produce(), RATE, Classifier(None), proto.ACCEPT_PLAYING, "80FF00")
        self.assertFalse(self.link._watching)
        self.assertEqual(self.link._outgoing, bytearray())

    def test_a_cut_in_a_later_segment_names_that_segment(self):
        a, b = sine(0.3), sine(3.0, 660.0)

        def owner():   # speaks once "a" has played and "b" is under way
            self.wait_until(lambda: self.link._watching)
            time.sleep(0.6)
            self.push_incoming(say(1.0, 0.5))
        t = threading.Thread(target=owner)
        t.start()
        out = self.link.play_watched(iter([("a", a), ("b", b)]), RATE, Classifier("hold"), proto.ACCEPT_PLAYING, "80FF00")
        t.join(5)
        self.assertEqual((out.command, out.cut_tag), (proto.CMD_HOLD, "b"))
        a_bytes = len(tg.to_call_pcm(a, RATE))
        self.assertGreater(out.played_bytes, a_bytes)
        self.assertLess(out.played_bytes, a_bytes + len(tg.to_call_pcm(b, RATE)))

    def test_a_cut_after_the_last_mark_has_no_cut_segment(self):
        # Everything queued has played (remaining == 0): no segment was cut.
        self.link._run(self.link._stream_begin("80FF00"), 5, "begin")
        out = self.link._cut(tg._Hit(proto.CMD_HOLD, time.monotonic()), [("a", 100), ("b", 200)], 200)
        self.assertEqual(out, tg.PlayOutcome(proto.CMD_HOLD, 200, None, 200 / (tg.FRAME_BYTES * 100)))
        (cut,) = events_named(self.link, "playback_cut")
        self.assertEqual(cut["dropped_ms"], 0)

    def test_a_drain_that_overruns_its_deadline_raises_and_aborts(self):
        with mock.patch.object(tg, "WATCH_DRAIN_GRACE_SECONDS", 0.1):
            self.calls.stall_send = 0.2   # the pump sends one frame every 0.2 s: 0.2 s of audio takes 4 s
            self.addCleanup(setattr, self.calls, "stall_send", 0.0)
            with self.assertRaisesRegex(TimeoutError, "playing watched audio did not finish within 0s"):
                self.link.play_watched(iter([("a", sine(0.2))]), RATE, Classifier(None), proto.ACCEPT_PLAYING, "80FF00")
        self.assertFalse(self.link._watching)
        self.assertEqual(self.link._outgoing, bytearray())
        (done,) = events_named(self.link, "speech_stream_done")
        self.assertTrue(done["aborted"])
        self.assertIn("did not finish", done["error"])

    def test_frames_are_queued_only_while_watching_or_listening(self):
        self.push_incoming(speech_frames(0.05))
        self.assertEqual(self.link._incoming.qsize(), 0)


class TestPlayWatchedWithoutCall(LinkCase):
    def test_raises_before_the_producer_is_touched(self):
        touched = []

        def produce():
            touched.append(True)
            yield "a", sine(0.1)

        with self.assertRaisesRegex(tg.CallEnded, "no connected"):
            self.link.play_watched(produce(), RATE, Classifier(None), proto.ACCEPT_PLAYING, "80FF00")
        self.assertEqual(touched, [])
        with self.assertRaises(tg.CallEnded):
            self.link.watch_for(1.0, Classifier(None), proto.ACCEPT_HELD, NEVER_LEFT)


class TestWatchFor(WatchCase):
    def test_continue_ends_the_hold(self):
        t = self.owner_says(say(1.0, 0.5))
        got = self.link.watch_for(10.0, Classifier(proto.CMD_RESUME, "continue"), proto.ACCEPT_HELD, NEVER_LEFT)
        t.join(5)
        self.assertEqual(got, proto.CMD_RESUME)
        (end,) = events_named(self.link, "hold_end")
        self.assertEqual(end["how"], proto.CMD_RESUME)
        self.assertEqual(len(events_named(self.link, "hold_start")), 1)
        (c,) = self.candidates()
        self.assertEqual(c["mode"], "held")
        self.assertFalse(self.link._watching)

    def test_let_me_interrupt_ends_the_hold(self):
        t = self.owner_says(say(1.0, 0.5))
        got = self.link.watch_for(10.0, Classifier(proto.CMD_INTERRUPT, "let me interrupt"), proto.ACCEPT_HELD,
                                  NEVER_LEFT)
        t.join(5)
        self.assertEqual(got, proto.CMD_INTERRUPT)
        (end,) = events_named(self.link, "hold_end")
        self.assertEqual(end["how"], proto.CMD_INTERRUPT)
        self.assertFalse(self.link._watching)

    def test_hold_on_while_held_does_nothing_and_the_hold_expires(self):
        t = self.owner_says(say(1.0, 0.5))
        t0 = time.monotonic()
        got = self.link.watch_for(2.0, Classifier(proto.CMD_HOLD), proto.ACCEPT_HELD, NEVER_LEFT)
        t.join(5)
        self.assertIs(got, tg.TIMEOUT)
        self.assertGreaterEqual(time.monotonic() - t0, 2.0)
        (c,) = self.candidates()
        self.assertEqual((c["matched"], c["acted"]), (proto.CMD_HOLD, False))
        (end,) = events_named(self.link, "hold_end")
        self.assertEqual(end["how"], "expired")

    def test_silence_goes_out_while_held(self):
        n0 = len(self.calls.frames)
        self.link.watch_for(0.3, Classifier(None), proto.ACCEPT_HELD, NEVER_LEFT)
        self.assertEqual(self.loud(self.calls.frames[n0:]), [])

    def test_speech_in_the_first_0_8s_of_the_hold_is_dropped(self):
        # "continue" said straight away (0.3 s into the hold) has no leading pause: dropped.
        classify = Classifier(proto.CMD_RESUME, "continue")
        t = self.owner_says(say(0.3, 0.5))
        got = self.link.watch_for(1.5, classify, proto.ACCEPT_HELD, NEVER_LEFT)
        t.join(5)
        self.assertIs(got, tg.TIMEOUT)
        (c,) = self.candidates()
        self.assertEqual((c["result"], c["reason"]), ("dropped", "no_leading_pause"))
        self.assertEqual(classify.calls, [])

    def test_frames_queued_before_the_hold_are_discarded(self):
        classify = Classifier(proto.CMD_RESUME, "continue")
        now = time.monotonic()
        for f in say(1.0, 0.5):   # a whole "continue" sitting in the queue from before
            self.link._incoming.put((now, f))
        got = self.link.watch_for(0.5, classify, proto.ACCEPT_HELD, NEVER_LEFT)
        self.assertIs(got, tg.TIMEOUT)
        self.assertEqual(self.candidates(), [])
        self.assertEqual(classify.calls, [])

    def test_the_hold_ends_when_the_client_leaves(self):
        left = threading.Event()
        threading.Timer(0.2, left.set).start()
        t0 = time.monotonic()
        got = self.link.watch_for(10.0, Classifier(None), proto.ACCEPT_HELD, left.is_set)
        self.assertIs(got, tg.CLIENT_LEFT)
        self.assertLess(time.monotonic() - t0, 2.0)
        (end,) = events_named(self.link, "hold_end")
        self.assertEqual(end["how"], "client_left")
        self.assertFalse(self.link._watching)
        self.assertEqual(self.link.state(), tg.CONNECTED)   # the link never hangs up on its own

    def test_a_classify_failure_ends_the_hold_and_propagates(self):
        def boom(audio):
            raise RuntimeError("whisper failed")
        t = self.owner_says(say(1.0, 0.5))
        with self.assertRaisesRegex(RuntimeError, "whisper failed"):
            self.link.watch_for(10.0, boom, proto.ACCEPT_HELD, NEVER_LEFT)
        t.join(5)
        (end,) = events_named(self.link, "hold_end")
        self.assertEqual(end["how"], "error")
        self.assertIn("whisper failed", end["error"])
        self.assertFalse(self.link._watching)

    def test_a_drop_while_held_raises_call_ended(self):
        threading.Timer(0.2, self.remote_hang_up).start()
        with self.assertRaisesRegex(tg.CallEnded, "during the hold"):
            self.link.watch_for(10.0, Classifier(None), proto.ACCEPT_HELD, NEVER_LEFT)
        (end,) = events_named(self.link, "hold_end")
        self.assertEqual(end["how"], "call_ended")
        self.assertFalse(self.link._watching)


# ---------------------------------------------------------------------------- the service

TURN_MODEL = "pipecat-ai/smart-turn-v3@f766f81d3cfdf7737ac64aad813d91bbfd56bf93:smart-turn-v3.2-cpu.onnx"
SETTINGS = {"SPEAK_QUIET_HOURS": "22:00-07:00", "quiet_window": (1320, 420), "tz": None, "SPEAK_END_OF_TURN_BEAT": 1.0, "SPEAK_END_OF_TURN_THRESHOLD": 0.95, 
            "phrases": {"hold on": proto.CMD_HOLD, "go ahead": proto.CMD_RESUME, "continue": proto.CMD_RESUME,
                        "proceed": proto.CMD_RESUME, "let me interrupt": proto.CMD_INTERRUPT}}


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def monotonic(self) -> float:
        return self.t

    def time(self) -> float:
        return self.t


TEST_VOICES = ["af_bella", "af_heart", "am_adam", "bf_emma", "bm_george"]


def temp_missed() -> d.MissedCalls:
    """An empty missed-calls list in a fresh temporary directory (removed with the store)."""
    tmp = tempfile.mkdtemp(prefix="speak-missed-")
    store = d.MissedCalls.open(os.path.join(tmp, "missed_calls.json"), zoneinfo.ZoneInfo("America/Los_Angeles"))
    weakref.finalize(store, shutil.rmtree, tmp, True)
    return store


# The fakes' speaker embedding, and the voiceprint temp_voiceprints enrols from it: every capture
# a FakeEngines hears is the owner's voice, so a listen returns HEARD.
FAKE_VOICE = np.full(spk.EMBEDDING_DIM, 1 / np.sqrt(spk.EMBEDDING_DIM), dtype=np.float32)
# The fakes' mood scores are the test baseline's medians: every reply of a second or more reads neutral.
MOOD_MEDIAN = {"arousal": 0.55, "valence": 0.49, "dominance": 0.58}
MOOD_LINE = "[mood: neutral (arousal +0.0, valence +0.0)]"
HEARD = f"[speaker: Frank]\n{MOOD_LINE}\nhi Angie"


def temp_voiceprints(enrolled: bool = True) -> spk.VoiceprintStore:
    """A voiceprint store in a fresh temporary directory (removed with the store), enrolled with
    FAKE_VOICE under the daemon's model, or not enrolled."""
    tmp = tempfile.mkdtemp(prefix="speak-voiceprint-")
    store = spk.VoiceprintStore.open(os.path.join(tmp, "voiceprint.json"), zoneinfo.ZoneInfo("America/Los_Angeles"),
                                     eng.SPEAKER_MODEL, eng.SPEAKER_REVISION)
    if enrolled:
        store.save(spk.Enrolment(FAKE_VOICE, 30.0, 10, {"min": 0.9, "median": 0.95, "dropped": 0}), "healthy")
    weakref.finalize(store, shutil.rmtree, tmp, True)
    return store


def temp_clips() -> spk.ReplyClips:
    """A reply clip store in a fresh temporary directory (removed with the store)."""
    tmp = tempfile.mkdtemp(prefix="speak-clips-")
    store = spk.ReplyClips.open(tmp, spk.CLIP_MIN_MAX_BYTES, zoneinfo.ZoneInfo("America/Los_Angeles"))
    weakref.finalize(store, shutil.rmtree, tmp, True)
    return store


# The fakes' baseline thresholds: the old starting values, so the fakes' medians read neutral.
MOOD_THRESHOLDS = {"a_hi": 1.0, "a_lo": -0.5, "a_tired": -1.0, "v_hi": 1.0, "v_lo": -1.0}


def temp_mood() -> mood.Tagger:
    """A mood baseline centred on MOOD_MEDIAN, spread 0.05 on every dimension, with a turn log in a
    fresh temporary directory (removed with the log)."""
    tmp = tempfile.mkdtemp(prefix="speak-mood-")
    turns = mood.TurnLog.open(os.path.join(tmp, "mood_turns.jsonl"), zoneinfo.ZoneInfo("America/Los_Angeles"))
    weakref.finalize(turns, shutil.rmtree, tmp, True)
    baseline = mood.Baseline(dict(MOOD_MEDIAN), {k: 0.05 for k in mood.DIMENSIONS}, dict(MOOD_THRESHOLDS),
                             mood.BASELINE_MIN_TURNS, 0, "test")
    return mood.Tagger(baseline, turns)


def temp_personas(record_event=lambda event, **fields: None) -> sp.PersonaStore:
    """A persona store in a fresh temporary directory (removed with the store), seeded with
    Angie on af_heart at 1.0 as the daemon seeds it."""
    tmp = tempfile.mkdtemp(prefix="speak-personas-")
    store = sp.PersonaStore.open(os.path.join(tmp, "personas.json"), TEST_VOICES, "af_heart", 1.0,
                                 zoneinfo.ZoneInfo("America/Los_Angeles"), record_event)
    weakref.finalize(store, shutil.rmtree, tmp, True)
    return store


class FakeEngines:
    """One 0.5 s segment per sentence (split as Kokoro splits), tagged with its index; logged.
    A voice pack is the blend's key, so `voices` (what each synthesis spoke with) is readable."""

    def __init__(self, log: list, split_long: int | None = None) -> None:
        self.log = log
        self.split_long = split_long   # this sentence index comes as two segments
        self.heard = "hi Angie"
        self.voices: list[tuple] = []   # ("segment", sentence index, pack, speed) / ("whole", text, pack, speed)

    def turn_end(self, audio):   # only the real link asks the turn model
        raise AssertionError("turn_end called through a fake link")

    def voice_pack(self, blend):
        return eng.blend_key(blend)

    def synthesize_segments(self, text: str, voice_of):
        for i, _ in enumerate(eng.split_sentences(text)):
            voice = voice_of()
            self.voices.append(("segment", i, voice.pack, voice.speed))
            for _part in range(2 if i == self.split_long else 1):
                self.log.append(("synth", i))
                yield i, np.full(RATE // 2, 0.1, dtype=np.float32)

    def synthesize(self, text: str, voice) -> np.ndarray:
        """Whole synthesis (the greeting, a switch announcement): 7 s, over the opener minimum."""
        self.log.append(("synthesize", text))
        self.voices.append(("whole", text, voice.pack, voice.speed))
        return np.zeros(RATE * 7, dtype=np.float32)

    def transcribe(self, audio: np.ndarray) -> str:
        self.log.append(("transcribe",))
        return self.heard

    def transcribe_timed(self, audio: np.ndarray) -> list[tuple[float, float, str]]:
        self.log.append(("transcribe",))
        return [(0.0, len(audio) / eng.STT_RATE, self.heard)]

    def embed(self, audio: np.ndarray) -> np.ndarray:
        return FAKE_VOICE

    def mood_scores(self, audio: np.ndarray) -> dict[str, float]:
        return {"arousal": MOOD_MEDIAN["arousal"], "dominance": MOOD_MEDIAN["dominance"], "valence": MOOD_MEDIAN["valence"]}

    def release_reply_memory(self, what: str) -> None:
        self.released = getattr(self, "released", 0) + 1


class ScriptedLink:
    """play_watched plays segments until the script says to cut; watch_for answers from the script."""

    def __init__(self, log: list, clock: Clock) -> None:
        self.log = log
        self.clock = clock
        self._state = tg.CONNECTED
        # per play_watched: (cut after this many segments, gap?[, the command heard; hold by default])
        self.cuts: list[tuple] = []
        self.holds: list = []                    # per watch_for: (seconds held, result) or an exception
        self.hung_up = 0
        self.no_speech = False                   # record() hears nobody (TIMEOUT)
        self.records_fail: list[BaseException] = []   # record() raises these, in turn
        self.fail_hang_up: BaseException | None = None
        self.events: list[tuple[str, dict]] = []
        self.unbound: list[tuple[str, dict]] = []

    def record_event(self, event: str, **fields) -> None:
        self.events.append((event, fields))

    def record_unbound_event(self, event: str, **fields) -> None:
        """An event of no call (the real link records it with call_id None); kept apart from
        `events`, so a test sees which of the two the service used."""
        self.unbound.append((event, fields))

    def info(self) -> dict:
        return {"state": self._state, "generation": 1, "end_reason": tg.END_HUNG_UP if self.hung_up else None}

    def state(self) -> str:
        return self._state

    def play_watched(self, segments, rate, classify, accept, pulse_colour):
        self.watched_colour = pulse_colour
        tags = []
        cut = self.cuts.pop(0) if self.cuts else None
        it = iter(segments)
        for tag, audio in it:
            tags.append(tag)
            if cut is not None and len(tags) == cut[0]:
                break
        self.log.append(("play", tags, accept))
        if cut is None or len(tags) < cut[0]:
            return tg.PlayOutcome(None, len(tags), None, len(tags) * 0.5)
        command = cut[2] if len(cut) > 2 else proto.CMD_HOLD
        if cut[1]:   # the cut fell after the last queued segment had all played
            return tg.PlayOutcome(command, len(tags), None, len(tags) * 0.5)
        return tg.PlayOutcome(command, len(tags), tags[-1], len(tags) * 0.5 - 0.25)

    def watch_for(self, timeout_s, classify, accept, client_left):
        self.log.append(("watch_for", round(timeout_s, 1), accept))
        step = self.holds.pop(0)
        if isinstance(step, BaseException):
            self._state = tg.NONE
            raise step
        seconds, result = step
        self.clock.t += min(seconds, timeout_s)
        return tg.TIMEOUT if seconds >= timeout_s else result

    def resolve_continuation(self, op, *, own):   # no turn end opens a net on a fake link (design 4.3)
        return False

    def last_capture_vad(self):   # the audio record() returns: 3 s, every block quiet
        return np.zeros(3 * 16000 // tg.VAD_BLOCK, dtype=np.float32)

    def record(self, max_seconds, silence_seconds, start_timeout_seconds, cue, rate, *, turn, resume=False):
        self.log.append(("record", max_seconds, silence_seconds, start_timeout_seconds))
        if self.records_fail:
            e = self.records_fail.pop(0)
            if isinstance(e, tg.CallEnded):
                self._state = tg.NONE
            raise e
        if self.no_speech:
            return tg.TIMEOUT
        return np.zeros(3 * eng.STT_RATE, dtype=np.float32)  # long enough to verify the speaker

    def play(self, audio, rate, speech_from=None, pulse_colour=None) -> None:
        self.log.append(("cue",))

    def queue_chime(self, audio, rate) -> bool:
        self.log.append(("cue",))
        return False   # no turn continues before its reply returns on this fake link

    def hang_up(self) -> str:
        self.log.append(("hang_up",))
        if self.fail_hang_up is not None:
            raise self.fail_hang_up
        self.hung_up += 1
        self._state = tg.NONE
        return tg.HUNG_UP


class ServiceLock(d.AudioLock):
    """The service tests' audio lock: plain FIFO, the floor never orders it. They run one op
    at a time, some as a session that would wait out another's floor in the daemon; the
    floor's ordering is AudioLock's own tests' (test_floor). The floor's state and events
    are the real ones."""

    def _first_eligible(self):
        return self._queue[0] if self._queue else None


class LockedService(d.SpeakService):
    """SpeakService whose tool ops run under the audio lock as their request's session, as
    the daemon's handler runs them (AudioLock.take_floor refuses a session without it), after
    the project's persona assignment, as SpeakDaemon.admit does before the lock."""


def _locked(name: str):
    def op(self, sess, *args, **kwargs):
        self.personas.ensure(sess.speaker.project)
        self.lock.acquire(name, "test", sess.speaker)
        try:
            return getattr(d.SpeakService, name)(self, sess, *args, **kwargs)
        finally:
            self.lock.release()
    op.__name__ = name
    return op


for _name in ("speak", "listen", "converse", "call", "hang_up", "enrol_voice", "play_clip", "play_set_item"):
    setattr(LockedService, _name, _locked(_name))


def locked_service(link, engines, settings: dict, record_event, personas: sp.PersonaStore | None = None) -> LockedService:
    """`personas` defaults to a fresh store whose events are not recorded (the link's event
    list stays the service's own)."""
    return LockedService(link, engines, personas if personas is not None else temp_personas(), temp_missed(), temp_voiceprints(), temp_clips(), temp_mood(),
                         settings, ServiceLock(record_event))


class HoldServiceCase(unittest.TestCase):
    TEXT = "One. Two. Three."

    def setUp(self):
        self.log: list = []
        self.clock = Clock()
        p = mock.patch.object(d, "time", self.clock)
        p.start()
        self.addCleanup(p.stop)
        self.engines = FakeEngines(self.log)
        self.link = ScriptedLink(self.log, self.clock)
        self.svc = locked_service(self.link, self.engines, SETTINGS, self.link.record_event)
        self.sess = d.Session(None, d.Speaker("s-test", "algolearn-speak"))

    def plays(self):
        return [e[1] for e in self.log if e[0] == "play"]

    def synths(self):
        return [e[1] for e in self.log if e[0] == "synth"]


class TestHoldLoop(HoldServiceCase):
    def test_never_held(self):
        self.assertEqual(self.svc.speak(self.sess, self.TEXT, NEVER_LEFT), {"seconds": 1.5, "held_seconds": 0.0})
        self.assertEqual(self.plays(), [[0, 1, 2]])
        self.assertEqual([e for e in self.log if e[0] == "play"][0][2], frozenset({proto.CMD_HOLD, proto.CMD_INTERRUPT}))

    def test_continue_restarts_the_cut_sentence_without_resynthesizing(self):
        self.link.cuts = [(2, False)]   # cut while sentence 2 ("Two.") plays
        self.link.holds = [(42.0, proto.CMD_RESUME)]
        result = self.svc.speak(self.sess, self.TEXT, NEVER_LEFT)
        self.assertEqual(self.plays(), [[0, 1], [1, 2]])   # "Two." again from its start, then "Three."
        self.assertEqual(self.synths(), [0, 1, 2])          # each sentence synthesized once
        self.assertIn(("watch_for", 300.0, frozenset({proto.CMD_RESUME, proto.CMD_INTERRUPT})), self.log)
        self.assertEqual(result, {"seconds": 0.75 + 1.0, "held_seconds": 42.0})

    def test_a_long_sentence_resumes_at_its_first_chunk(self):
        self.engines.split_long = 1   # "Two." comes as two Kokoro segments
        self.link.cuts = [(3, False)]   # cut in its second chunk
        self.link.holds = [(5.0, proto.CMD_RESUME)]
        self.svc.speak(self.sess, self.TEXT, NEVER_LEFT)
        self.assertEqual(self.plays(), [[0, 1, 1], [1, 1, 2]])

    def test_holds_of_one_speech_add_up_to_the_maximum(self):
        self.link.cuts = [(1, False), (1, False)]
        self.link.holds = [(200.0, proto.CMD_RESUME), (150.0, proto.CMD_RESUME)]
        result = self.svc.speak(self.sess, self.TEXT, NEVER_LEFT)
        self.assertEqual([e for e in self.log if e[0] == "watch_for"],
                         [("watch_for", 300.0, proto.ACCEPT_HELD), ("watch_for", 100.0, proto.ACCEPT_HELD)])
        self.assertEqual(result[proto.REPLY_INTERRUPTION]["cut_index"], 1)
        self.assertEqual(result[proto.REPLY_HELD_SECONDS], 300.0)

    def test_expiry_hangs_up_and_returns_the_unspoken_text(self):
        self.sess.expect("x")
        self.link.cuts = [(2, False)]
        self.link.holds = [(300.0, proto.CMD_RESUME)]
        result = self.svc.speak(self.sess, self.TEXT, NEVER_LEFT)
        self.assertEqual(result, {
            "seconds": 0.75, proto.REPLY_HELD_SECONDS: 300.0,
            proto.REPLY_INTERRUPTION: {"command": proto.INTERRUPTION_HOLD_EXPIRED, "cut_index": 2,
                                       "sentence_count": 3, "cut_sentence": "Two.", "unspoken": "Two. Three."}})
        self.assertEqual(self.link.hung_up, 1)
        self.assertTrue(self.sess.changed)
        self.assertIsNone(self.sess.generation)   # not a drop: no call-back expected

    def test_a_failed_hang_up_on_expiry_is_recorded_and_raised(self):
        self.sess.expect("x")
        self.link.cuts = [(2, False)]
        self.link.holds = [(300.0, proto.CMD_RESUME)]
        self.link.fail_hang_up = RuntimeError("leave_call failed")
        with self.assertRaisesRegex(RuntimeError, "leave_call failed"):
            self.svc.speak(self.sess, self.TEXT, NEVER_LEFT)
        events = [e for e in self.link.events if e[0] not in (d.FLOOR_TAKE_EVENT, d.FLOOR_RELEASE_EVENT)]
        self.assertEqual(events, [("hold_expire_hangup_failed",
                                   {"tool": "speak", "error": "RuntimeError: leave_call failed"})])
        self.assertTrue(self.sess.changed)
        self.assertIsNone(self.sess.generation)   # cleared even though the call may still be up

    def test_a_client_that_leaves_during_the_hold_ends_it_without_hanging_up(self):
        self.sess.expect("x")
        self.link.cuts = [(1, False)]
        self.link.holds = [(4.0, tg.CLIENT_LEFT)]
        with self.assertRaisesRegex(RuntimeError, "client left during a hold after 4s"):
            self.svc.converse(self.sess, self.TEXT, 120, 2.0, 45, NEVER_LEFT)
        self.assertEqual(self.link.hung_up, 0)   # owner decision 2026-10-16: the call stays up
        self.assertEqual(self.plays(), [[0]])     # nothing more is played
        self.assertNotIn("record", [e[0] for e in self.log])

    def test_the_client_left_predicate_reaches_the_hold(self):
        seen = []
        self.link.cuts = [(1, False)]
        self.link.holds = [(1.0, proto.CMD_RESUME)]
        orig = self.link.watch_for

        def watch_for(timeout_s, classify, accept, client_left):
            seen.append(client_left)
            return orig(timeout_s, classify, accept, client_left)
        self.link.watch_for = watch_for

        def predicate():
            return False
        self.svc.speak(self.sess, self.TEXT, predicate)
        self.assertEqual(seen, [predicate])

    def test_converse_does_not_listen_after_an_expired_hold(self):
        self.link.cuts = [(1, False)]
        self.link.holds = [(300.0, None)]
        result = self.svc.converse(self.sess, self.TEXT, 120, 2.0, 45, NEVER_LEFT)
        self.assertNotIn("text", result)
        self.assertEqual(result[proto.REPLY_INTERRUPTION]["unspoken"], self.TEXT)
        self.assertNotIn("record", [e[0] for e in self.log])
        self.assertNotIn(("transcribe",), self.log)
        self.assertEqual(self.link.hung_up, 1)

    def test_converse_listens_after_a_resumed_hold(self):
        self.link.cuts = [(1, False)]
        self.link.holds = [(3.0, proto.CMD_RESUME)]
        result = self.svc.converse(self.sess, self.TEXT, 120, 2.0, 45, NEVER_LEFT)
        self.assertEqual(result, {"text": HEARD, proto.REPLY_HELD_SECONDS: 3.0})
        names = [e[0] for e in self.log]
        self.assertLess(names.index("watch_for"), names.index("record"))

    def test_a_cut_between_segments_resumes_at_the_next_sentence(self):
        self.link.cuts = [(1, True)]   # "One." had all played when the hold landed
        self.link.holds = [(1.0, proto.CMD_RESUME)]
        self.svc.speak(self.sess, self.TEXT, NEVER_LEFT)
        self.assertEqual(self.plays(), [[0], [1, 2]])
        self.assertEqual(self.synths(), [0, 1, 2])

    def test_a_cut_after_everything_played_is_complete_and_does_not_hold(self):
        self.link.cuts = [(3, True)]
        result = self.svc.speak(self.sess, self.TEXT, NEVER_LEFT)
        self.assertEqual(result, {"seconds": 1.5, "held_seconds": 0.0})
        self.assertNotIn("watch_for", [e[0] for e in self.log])

    def test_a_drop_while_held_is_call_ended(self):
        self.sess.expect("x")
        self.link.cuts = [(1, False)]
        self.link.holds = [tg.CallEnded("the Telegram call ended during the hold")]
        with self.assertRaisesRegex(d.CallEndedError, "ended during converse.*during the hold"):
            self.svc.converse(self.sess, self.TEXT, 120, 2.0, 45, NEVER_LEFT)
        self.assertNotIn("record", [e[0] for e in self.log])
        self.assertEqual(self.link.hung_up, 0)


class TestInterrupt(HoldServiceCase):
    """DECISION (Frank, 2026-12-02), docs/DESIGN_REMOTE_DAEMON.md section 15."""

    def floor_releases(self):
        return [e for e in self.link.events if e[0] == d.FLOOR_RELEASE_EVENT]

    def test_interrupt_while_speaking_stops_and_gives_him_the_turn(self):
        self.sess.expect("x")
        self.link.cuts = [(2, False, proto.CMD_INTERRUPT)]   # while "Two." plays
        result = self.svc.converse(self.sess, self.TEXT, 30, 1.5, 20, NEVER_LEFT)
        self.assertEqual(result, {
            "text": HEARD, proto.REPLY_HELD_SECONDS: 0.0,
            proto.REPLY_INTERRUPTION: {"command": proto.INTERRUPTION_INTERRUPTED, "during": proto.DURING_PLAYING,
                                       "cut_index": 2, "sentence_count": 3, "cut_sentence": "Two.",
                                       "unspoken": "Two. Three."}})
        self.assertEqual(self.plays(), [[0, 1]])               # nothing more is played
        self.assertNotIn("watch_for", [e[0] for e in self.log])
        self.assertIn(("record", 30, 1.5, 20), self.log)        # converse's own listen parameters
        self.assertEqual(self.link.hung_up, 0)
        self.assertIsNotNone(self.sess.generation)              # the call is not ended: still expected

    def test_interrupt_during_a_hold(self):
        self.link.cuts = [(1, False)]
        self.link.holds = [(12.0, proto.CMD_INTERRUPT)]
        result = self.svc.converse(self.sess, self.TEXT, 120, 2.0, 45, NEVER_LEFT)
        self.assertEqual(result[proto.REPLY_HELD_SECONDS], 12.0)
        self.assertEqual(result[proto.REPLY_INTERRUPTION]["during"], proto.DURING_HELD)
        self.assertEqual(result[proto.REPLY_INTERRUPTION]["unspoken"], self.TEXT)
        self.assertEqual(result[proto.REPLY_INTERRUPTION]["cut_index"], 1)
        self.assertEqual(result["text"], HEARD)
        self.assertEqual(self.plays(), [[0]])                  # no resume
        self.assertEqual(self.link.hung_up, 0)

    def test_an_interrupt_after_everything_played_leaves_nothing_unsaid(self):
        self.link.cuts = [(3, True, proto.CMD_INTERRUPT)]
        result = self.svc.converse(self.sess, self.TEXT, 120, 2.0, 45, NEVER_LEFT)
        self.assertEqual(result[proto.REPLY_INTERRUPTION],
                         {"command": proto.INTERRUPTION_INTERRUPTED, "during": proto.DURING_PLAYING,
                          "cut_index": None, "sentence_count": 3,
                          "cut_sentence": None, "unspoken": ""})
        self.assertEqual(result["text"], HEARD)

    def test_speak_listens_with_listens_defaults_and_keeps_the_floor(self):
        self.sess.expect("x")
        self.link.cuts = [(2, False, proto.CMD_INTERRUPT)]
        result = self.svc.speak(self.sess, self.TEXT, NEVER_LEFT)
        self.assertEqual(result["text"], HEARD)
        self.assertEqual(result["seconds"], 0.75)
        self.assertEqual(result[proto.REPLY_INTERRUPTION]["unspoken"], "Two. Three.")
        self.assertIn(("record", proto.LISTEN_MAX_SECONDS, proto.LISTEN_SILENCE_SECONDS,
                       proto.LISTEN_START_TIMEOUT_SECONDS), self.log)
        self.assertEqual(self.link.hung_up, 0)                  # no sign-off hang-up
        self.assertNotIn(proto.REPLY_CALL_ENDED, result)
        self.assertEqual(self.floor_releases(), [])            # the floor stays with this session
        self.assertIsNotNone(self.sess.generation)

    def test_a_speak_that_played_through_still_signs_off(self):
        self.svc.speak(self.sess, self.TEXT, NEVER_LEFT)
        self.assertEqual(self.link.hung_up, 1)
        self.assertEqual(len(self.floor_releases()), 1)

    def test_no_speech_after_an_interrupt_returns_no_text(self):
        self.link.cuts = [(2, False, proto.CMD_INTERRUPT)]
        self.link.no_speech = True
        for op in (lambda: self.svc.speak(self.sess, self.TEXT, NEVER_LEFT),
                   lambda: self.svc.converse(self.sess, self.TEXT, 120, 2.0, 45, NEVER_LEFT)):
            self.link.cuts = [(2, False, proto.CMD_INTERRUPT)]
            result = op()
            self.assertNotIn("text", result)
            self.assertEqual(result[proto.REPLY_INTERRUPTION]["unspoken"], "Two. Three.")
        self.assertEqual(self.link.hung_up, 0)

    def test_an_error_after_an_interrupt_carries_the_unspoken_text(self):
        self.link.cuts = [(2, False, proto.CMD_INTERRUPT)]
        self.link.records_fail = [OSError("mic gone")]
        with self.assertRaisesRegex(RuntimeError, 'OSError: mic gone; the owner had interrupted, '
                                                  'not spoken: "Two. Three."'):
            self.svc.converse(self.sess, self.TEXT, 120, 2.0, 45, NEVER_LEFT)

    def test_an_error_after_an_interrupt_keeps_its_kind(self):
        for err, kind in ((ValueError("bad"), ValueError), (TimeoutError("late"), TimeoutError),
                          (RuntimeError("no text"), RuntimeError)):
            self.link.cuts = [(2, False, proto.CMD_INTERRUPT)]
            self.link.records_fail = [err]
            with self.assertRaises(kind) as cm:
                self.svc.converse(self.sess, self.TEXT, 120, 2.0, 45, NEVER_LEFT)
            self.assertEqual(str(cm.exception), f'{err}; the owner had interrupted, not spoken: "Two. Three."')

    def test_a_speak_that_fails_after_an_interrupt_keeps_the_floor(self):
        self.link.cuts = [(2, False, proto.CMD_INTERRUPT)]
        self.link.records_fail = [OSError("mic gone")]
        with self.assertRaisesRegex(RuntimeError, "not spoken"):
            self.svc.speak(self.sess, self.TEXT, NEVER_LEFT)
        self.assertEqual(self.floor_releases(), [])
        self.assertEqual(self.link.hung_up, 0)

    def test_a_speak_that_fails_without_an_interrupt_still_gives_up_the_floor(self):
        self.link.play_watched = mock.Mock(side_effect=RuntimeError("whisper failed"))
        with self.assertRaisesRegex(RuntimeError, "whisper failed"):
            self.svc.speak(self.sess, self.TEXT, NEVER_LEFT)
        self.assertEqual(len(self.floor_releases()), 1)

    def test_a_call_drop_after_an_interrupt_stays_call_ended(self):
        self.sess.expect("x")
        self.link.cuts = [(2, False, proto.CMD_INTERRUPT)]
        self.link.records_fail = [tg.CallEnded("the Telegram call ended during the recording")]
        with self.assertRaisesRegex(d.CallEndedError, 'not spoken: "Two. Three."'):
            self.svc.converse(self.sess, self.TEXT, 120, 2.0, 45, NEVER_LEFT)

    def test_an_error_without_an_interrupt_is_unchanged(self):
        self.link.records_fail = [OSError("mic gone")]
        with self.assertRaises(OSError):
            self.svc.converse(self.sess, self.TEXT, 120, 2.0, 45, NEVER_LEFT)

    def test_enrol_voice_interrupted_enrols_nothing(self):
        self.link.cuts = [(1, False, proto.CMD_INTERRUPT)]
        result = self.svc.enrol_voice(self.sess, self.TEXT, NEVER_LEFT)
        self.assertNotIn("voiceprint", result)
        self.assertEqual(result["text"], HEARD)
        self.assertEqual(result[proto.REPLY_INTERRUPTION]["unspoken"], self.TEXT)
        self.assertNotIn(spk.ENROL_EVENT, [e[0] for e in self.link.events])



class ContinuingLink(ScriptedLink):
    """His last turn ended and his speech went on within the net's window (docs/DESIGN_TURN_TAKING.md
    4.3): after the reply returned, so the next op's resolve_continuation() finds it continued once
    (path B); or before it returned (`chime_continues`: queue_chime says so, path A)."""

    def __init__(self, log, clock):
        super().__init__(log, clock)
        self.continued = True
        self.chime_continues = 0   # how many of the next queue_chime calls find the turn continued
        self.resolved: list[tuple[str, bool]] = []

    def resolve_continuation(self, op, *, own):
        self.resolved.append((op, own))
        if op == tg.SAME_REPLY:
            return True
        out, self.continued = self.continued, False
        return out

    def queue_chime(self, audio, rate) -> bool:
        if self.chime_continues:
            self.chime_continues -= 1
            self.log.append(("chime_skipped",))
            return True
        return super().queue_chime(audio, rate)

    def record(self, max_seconds, silence_seconds, start_timeout_seconds, cue, rate, *, turn, resume=False):
        self.log.append(("resume" if resume else "fresh", cue is None, turn is not None))
        return super().record(max_seconds, silence_seconds, start_timeout_seconds, cue, rate, turn=turn, resume=resume)


class TestContinuedTurn(HoldServiceCase):
    """DECISION (Frank, 2026-12-05): a wrong early end loses nothing; Lester's reply is not played
    and Claude gets his continued words."""

    def setUp(self):
        super().setUp()
        self.link = ContinuingLink(self.log, self.clock)
        self.svc = locked_service(self.link, self.engines, SETTINGS, self.link.record_event)

    def test_the_turn_model_settings_reach_every_turn_capture(self):
        self.assertEqual((self.svc.end_of_turn.beat_seconds, self.svc.end_of_turn.threshold), (1.0, 0.95))
        self.link.continued = False
        self.svc.converse(self.sess, self.TEXT, 30, 1.5, 20, NEVER_LEFT)
        self.assertIn(("fresh", False, True), self.log)   # converse's listen: a cue, the turn model on

    def test_converse_plays_nothing_and_returns_his_continued_words(self):
        result = self.svc.converse(self.sess, self.TEXT, 30, 1.5, 20, NEVER_LEFT)
        self.assertEqual(self.plays(), [])
        self.assertEqual(self.synths(), [])
        self.assertEqual(result, {
            "text": HEARD, proto.REPLY_HELD_SECONDS: 0.0,
            proto.REPLY_INTERRUPTION: {"command": proto.INTERRUPTION_INTERRUPTED,
                                       "during": proto.DURING_BEFORE_PLAYING, "cut_index": 1, "sentence_count": 3,
                                       "cut_sentence": "One.", "unspoken": self.TEXT}})
        self.assertIn(("resume", True, True), self.log)    # no cue: the ear never closed
        self.assertIn(("record", 30, 1.5, 20), self.log)    # converse's own listen parameters
        self.assertEqual(self.link.resolved, [("converse", False)])   # no earlier turn in this test

    def test_speak_keeps_the_call_and_the_floor(self):
        result = self.svc.speak(self.sess, self.TEXT, NEVER_LEFT)
        self.assertEqual(self.plays(), [])
        self.assertEqual(result["seconds"], 0.0)
        self.assertEqual(result["text"], HEARD)
        self.assertEqual(result[proto.REPLY_INTERRUPTION]["during"], proto.DURING_BEFORE_PLAYING)
        self.assertIn(("record", proto.LISTEN_MAX_SECONDS, proto.LISTEN_SILENCE_SECONDS,
                       proto.LISTEN_START_TIMEOUT_SECONDS), self.log)
        self.assertEqual(self.link.hung_up, 0)

    def test_the_net_is_given_the_ear_open_beep(self):
        # DECISION (Frank, 2026-12-05), docs/DESIGN_TURN_TAKING.md 4.4: the same beep as every ear opening
        self.assertEqual(self.svc.end_of_turn.beep_rate, eng.TTS_RATE)
        np.testing.assert_array_equal(self.svc.end_of_turn.beep, d.ear_open_pcm())

    def test_a_turn_that_continues_before_its_reply_returns_is_one_transcript(self):
        # Path A (design 4.3): the first capture is transcribed, the turn continued meanwhile, so no
        # chime; the rest is captured (no cue: the watch queued the beep) and the whole turn is
        # transcribed again; the chime marks the final end.
        self.link.continued = False
        self.link.chime_continues = 1
        self.assertEqual(self.svc.listen(self.sess, 30, 1.5, 20), {"text": HEARD})
        self.assertEqual(self.log, [("fresh", False, True), ("record", 30, 1.5, 20), ("transcribe",),
                                    ("chime_skipped",), ("resume", True, True), ("record", 30, 1.5, 20),
                                    ("transcribe",), ("cue",)])
        self.assertEqual(self.link.resolved, [("listen", False), (tg.SAME_REPLY, True)])

    def test_path_a_passes_the_whole_turn_to_whisper(self):
        self.link.continued = False
        self.link.chime_continues = 2   # he went on twice before the reply returned
        lengths = []
        transcribe = self.engines.transcribe_timed
        self.engines.transcribe_timed = lambda audio: (lengths.append(len(audio)), transcribe(audio))[1]
        self.svc.listen(self.sess, 30, 1.5, 20)
        self.assertEqual(lengths, [3 * eng.STT_RATE, 6 * eng.STT_RATE, 9 * eng.STT_RATE])

    def test_path_a_keeps_the_first_words_when_the_call_ends_in_the_resolve(self):
        self.link.continued = False
        self.link.chime_continues = 1
        resolve = self.link.resolve_continuation

        def ended(op, *, own):
            if op == tg.SAME_REPLY:
                self.link._state = tg.NONE
                raise tg.CallEnded("the Telegram call ended before same_reply")
            return resolve(op, own=own)
        self.link.resolve_continuation = ended
        with self.assertRaises(d.CallEndedError) as cm:
            self.svc.listen(self.sess, 30, 1.5, 20)
        self.assertIn("hi Angie", str(cm.exception))

    def test_path_a_with_no_speech_in_the_rest_returns_the_first_capture(self):
        self.link.continued = False
        self.link.chime_continues = 1
        record = self.link.record

        def rest_is_silent(*a, resume=False, **k):
            out = record(*a, resume=resume, **k)
            return tg.TIMEOUT if resume else out
        self.link.record = rest_is_silent
        self.assertEqual(self.svc.listen(self.sess, 30, 1.5, 20), {"text": HEARD})
        self.assertEqual(self.log[-2:], [("record", 30, 1.5, 20), ("cue",)])   # the chime, no second Whisper

    def test_listen_resumes_without_a_cue(self):
        self.assertEqual(self.svc.listen(self.sess, 30, 1.5, 20), {"text": HEARD})
        self.assertEqual(self.log[0], ("resume", True, True))   # nothing played before the capture: no cue

    def test_the_own_flag_follows_the_session_that_last_listened(self):
        self.link.continued = False
        self.svc.converse(self.sess, self.TEXT, 30, 1.5, 20, NEVER_LEFT)
        self.svc.converse(self.sess, self.TEXT, 30, 1.5, 20, NEVER_LEFT)
        self.assertEqual(self.link.resolved[:2], [("converse", False), ("converse", True)])

    def test_play_clip_does_not_play_the_clip(self):
        clip = np.full(24000 * 3, 0.2, dtype=np.float32)
        result = self.svc.play_clip(self.sess, clip, 24000, 30, 1.5, 20)
        self.assertEqual(result, {"clip_seconds": 3.0, "played_seconds": 0.0, "interrupted": True,
                                  proto.REPLY_CONTINUED: True, "text": HEARD})
        self.assertEqual(self.plays(), [])

    def test_play_set_with_an_intro_says_nothing(self):
        clip = np.full(24000 * 3, 0.2, dtype=np.float32)
        result = self.svc.play_set_item(self.sess, clip, 24000, "Number one.", False, 30, 1.5, 20, NEVER_LEFT)
        self.assertEqual(self.plays(), [])
        self.assertEqual(result[proto.REPLY_INTERRUPTION]["during"], proto.DURING_BEFORE_PLAYING)
        self.assertEqual((result["clip_seconds"], result["played_seconds"], result["interrupted"]), (3.0, 0.0, False))
        self.assertEqual(result["text"], HEARD)

    def test_play_set_without_an_intro_does_not_play_the_clip(self):
        clip = np.full(24000 * 3, 0.2, dtype=np.float32)
        result = self.svc.play_set_item(self.sess, clip, 24000, None, False, 30, 1.5, 20, NEVER_LEFT)
        self.assertEqual(self.plays(), [])
        self.assertTrue(result[proto.REPLY_CONTINUED])
        self.assertEqual(result[proto.REPLY_HELD_SECONDS], 0.0)
        self.assertEqual(result["text"], HEARD)


class TestClassify(HoldServiceCase):
    def heard(self, text: str) -> str | None:
        self.engines.heard = text
        return self.svc.classify(np.zeros(10, dtype=np.float32)).phrase

    def test_whole_utterance_match_after_normalizing(self):
        self.assertEqual(self.heard("Hold on."), proto.CMD_HOLD)
        self.assertEqual(self.heard(" hold   ON! "), proto.CMD_HOLD)
        self.assertEqual(self.heard("Hold-on"), proto.CMD_HOLD)
        self.assertEqual(self.heard("Continue."), proto.CMD_RESUME)
        self.assertEqual(self.heard("Go ahead."), proto.CMD_RESUME)
        self.assertEqual(self.heard("Proceed!"), proto.CMD_RESUME)
        self.assertEqual(self.heard("Let me interrupt."), proto.CMD_INTERRUPT)

    def test_anything_more_or_less_is_not_a_command(self):
        for text in ("Hold on, what was that?", "hold", "please continue", "on hold", "", "Continued."):
            self.assertIsNone(self.heard(text), text)

    def test_the_transcript_is_kept_for_the_debug_event(self):
        self.engines.heard = "Hold on."
        self.assertEqual(self.svc.classify(np.zeros(10, dtype=np.float32)), tg.Classified(proto.CMD_HOLD, "Hold on."))


class TestPhraseSettings(unittest.TestCase):
    def test_every_phrase_setting_is_required(self):
        for name in ("SPEAK_HOLD_PHRASE", "SPEAK_RESUME_PHRASES", "SPEAK_INTERRUPT_PHRASE"):
            self.assertIn(name, d.REQUIRED_SPEAK_ENV)
        self.assertNotIn("SPEAK_RESUME_PHRASE", d.REQUIRED_SPEAK_ENV)

    def test_parse(self):
        self.assertEqual(d.parse_phrases("Hold on", "Go ahead, continue., proceed", "Let me interrupt"),
                         {"hold on": proto.CMD_HOLD, "go ahead": proto.CMD_RESUME, "continue": proto.CMD_RESUME,
                          "proceed": proto.CMD_RESUME, "let me interrupt": proto.CMD_INTERRUPT})

    def test_one_resume_phrase_is_enough(self):
        self.assertEqual(d.parse_phrases("hold on", "continue", "let me interrupt")["continue"], proto.CMD_RESUME)

    def test_a_phrase_with_nothing_to_say_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "SPEAK_RESUME_PHRASES"):
            d.parse_phrases("hold on", "go ahead, ...", "let me interrupt")
        with self.assertRaisesRegex(RuntimeError, "SPEAK_RESUME_PHRASES"):
            d.parse_phrases("hold on", "go ahead,,continue", "let me interrupt")   # an empty item
        with self.assertRaisesRegex(RuntimeError, "SPEAK_INTERRUPT_PHRASE"):
            d.parse_phrases("hold on", "continue", "!")

    def test_the_same_phrase_twice_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "SPEAK_HOLD_PHRASE and SPEAK_RESUME_PHRASES both have"):
            d.parse_phrases("hold on", "go ahead, Hold on!", "let me interrupt")
        with self.assertRaisesRegex(RuntimeError, "SPEAK_RESUME_PHRASES and SPEAK_RESUME_PHRASES both have"):
            d.parse_phrases("hold on", "continue, Continue.", "let me interrupt")
        with self.assertRaisesRegex(RuntimeError, "SPEAK_RESUME_PHRASES and SPEAK_INTERRUPT_PHRASE both have"):
            d.parse_phrases("hold on", "continue", "Continue")

    def test_load_settings_reads_them(self):
        env = {"SPEAK_KOKORO_MODEL": "m", "SPEAK_VOICE": "af_heart", "SPEAK_SPEED": "1.0",
               "SPEAK_WHISPER_MODEL": "w", "SPEAK_LANGUAGE": "en", "SPEAK_QUIET_HOURS": "22:00-07:00",
               "SPEAK_HOLD_PHRASE": "hold on", "SPEAK_RESUME_PHRASES": "go ahead, continue",
               "SPEAK_INTERRUPT_PHRASE": "let me interrupt", "TZ": "America/Los_Angeles",
               "SPEAK_PERSONAS_FILE": "/var/lib/speak/personas.json",
               "SPEAK_MISSED_CALLS_FILE": "/var/lib/speak/missed_calls.json",
               "SPEAK_VOICEPRINT_FILE": "/var/lib/speak/voiceprint.json",
               "SPEAK_PULSE_TARGET": "proxmox01.home.arpa:6743",
               "SPEAK_REPLY_CLIPS_DIR": "/var/lib/speak/replies", "SPEAK_REPLY_CLIPS_MAX_MB": "500",
               "SPEAK_MOOD_BASELINE_FILE": "/var/lib/speak/mood_baseline.json",
               "SPEAK_MOOD_TURNS_FILE": "/var/lib/speak/mood_turns.jsonl",
               "SPEAK_END_OF_TURN_MODEL": TURN_MODEL, "SPEAK_END_OF_TURN_BEAT": "1.0",
               "SPEAK_END_OF_TURN_THRESHOLD": "0.95"}
        with mock.patch.dict(os.environ, env):
            self.assertEqual(d.load_settings()["phrases"],
                             {"hold on": proto.CMD_HOLD, "go ahead": proto.CMD_RESUME, "continue": proto.CMD_RESUME,
                              "let me interrupt": proto.CMD_INTERRUPT})
        env.pop("SPEAK_HOLD_PHRASE")
        with mock.patch.dict(os.environ, env, clear=True):
            with self.assertRaisesRegex(RuntimeError, "SPEAK_HOLD_PHRASE"):
                d.load_settings()

    def turn_env(self, **over):
        env = {"SPEAK_KOKORO_MODEL": "m", "SPEAK_VOICE": "af_heart", "SPEAK_SPEED": "1.0",
               "SPEAK_WHISPER_MODEL": "w", "SPEAK_LANGUAGE": "en", "SPEAK_QUIET_HOURS": "22:00-07:00",
               "SPEAK_HOLD_PHRASE": "hold on", "SPEAK_RESUME_PHRASES": "go ahead, continue",
               "SPEAK_INTERRUPT_PHRASE": "let me interrupt", "TZ": "America/Los_Angeles",
               "SPEAK_PERSONAS_FILE": "p", "SPEAK_MISSED_CALLS_FILE": "m", "SPEAK_VOICEPRINT_FILE": "v",
               "SPEAK_PULSE_TARGET": "h:1", "SPEAK_REPLY_CLIPS_DIR": "r", "SPEAK_REPLY_CLIPS_MAX_MB": "500",
               "SPEAK_MOOD_BASELINE_FILE": "b", "SPEAK_MOOD_TURNS_FILE": "t",
               "SPEAK_END_OF_TURN_MODEL": TURN_MODEL, "SPEAK_END_OF_TURN_BEAT": "1.0",
               "SPEAK_END_OF_TURN_THRESHOLD": "0.95"}
        env.update(over)
        return env

    def test_the_end_of_turn_settings_are_read_as_numbers(self):
        with mock.patch.dict(os.environ, self.turn_env(), clear=True):
            s = d.load_settings()
        self.assertEqual((s["SPEAK_END_OF_TURN_BEAT"], s["SPEAK_END_OF_TURN_THRESHOLD"]), (1.0, 0.95))
        self.assertEqual(s["SPEAK_END_OF_TURN_MODEL"], TURN_MODEL)

    def test_bad_end_of_turn_settings_fail_at_startup(self):
        for over, msg in (({"SPEAK_END_OF_TURN_BEAT": "2.0"}, "SPEAK_END_OF_TURN_BEAT=2.0 must be"),
                          ({"SPEAK_END_OF_TURN_BEAT": "0.05"}, "SPEAK_END_OF_TURN_BEAT=0.05 must be"),
                          ({"SPEAK_END_OF_TURN_BEAT": "0.3"}, "at least 0.5 s \\(the pre-roll\\)"),
                          ({"SPEAK_END_OF_TURN_THRESHOLD": "0"}, "SPEAK_END_OF_TURN_THRESHOLD=0.0 must be"),
                          ({"SPEAK_END_OF_TURN_THRESHOLD": "1.5"}, "SPEAK_END_OF_TURN_THRESHOLD=1.5 must be"),
                          ({"SPEAK_END_OF_TURN_BEAT": "soon"}, "must be numbers"),
                          ({"SPEAK_END_OF_TURN_MODEL": "pipecat-ai/smart-turn-v3:smart-turn-v3.2-cpu.onnx"},
                           "SPEAK_END_OF_TURN_MODEL")):
            with self.subTest(over=over), mock.patch.dict(os.environ, self.turn_env(**over), clear=True):
                with self.assertRaisesRegex(RuntimeError, msg):
                    d.load_settings()
        env = self.turn_env()
        env.pop("SPEAK_END_OF_TURN_MODEL")
        with mock.patch.dict(os.environ, env, clear=True):
            with self.assertRaisesRegex(RuntimeError, "SPEAK_END_OF_TURN_MODEL"):
                d.load_settings()

    def test_compose_sets_the_end_of_turn_decision(self):
        with open(os.path.join(ROOT, "docker-compose.yml")) as f:
            compose = f.read()
        self.assertIn(f'SPEAK_END_OF_TURN_MODEL: "{TURN_MODEL}"', compose)
        self.assertIn('SPEAK_END_OF_TURN_BEAT: "1.0"', compose)
        self.assertIn('SPEAK_END_OF_TURN_THRESHOLD: "0.95"', compose)

    def test_compose_sets_the_owner_phrases(self):
        with open(os.path.join(ROOT, "docker-compose.yml")) as f:
            compose = f.read()
        self.assertIn('SPEAK_HOLD_PHRASE: "hold on"', compose)
        self.assertIn('SPEAK_RESUME_PHRASES: "go ahead, continue, proceed"', compose)
        self.assertIn('SPEAK_INTERRUPT_PHRASE: "let me interrupt"', compose)


# ---------------------------------------------------------------------------- engines

class FakeAudio:
    def __init__(self, a: np.ndarray) -> None:
        self.a = a

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class TestSegments(unittest.TestCase):
    def test_split_sentences_is_kokoros_split(self):
        self.assertEqual(eng.split_sentences("  One. Two!  Three?\nFour  "), ["One.", "Two!", "Three?", "Four"])
        self.assertEqual(eng.split_sentences("No split here"), ["No split here"])

    def test_synthesize_segments_tags_each_segment_with_its_sentence(self):
        e = eng.Engines("hexgrad/Kokoro-82M", "large-v3-turbo", "en")
        chunks = {"A.": 1, "B.": 2, "C.": 0, "D.": 1}   # "B." in two chunks; "C." had no phonemes

        def kokoro(text, voice, speed, split_pattern):
            for _ in range(chunks[text]):
                yield types.SimpleNamespace(audio=FakeAudio(np.ones(2)), text_index=0)

        e._kokoro = kokoro
        got = list(e.synthesize_segments("A. B. C. D.", lambda: eng.Voice("pack", 1.0)))
        self.assertEqual([i for i, _ in got], [0, 1, 1, 3])
        self.assertEqual(got[0][1].dtype, np.float32)

    def test_a_segment_without_its_index_raises(self):
        e = eng.Engines("hexgrad/Kokoro-82M", "large-v3-turbo", "en")
        e._kokoro = lambda *a, **k: iter([types.SimpleNamespace(audio=FakeAudio(np.ones(2)), text_index=None)])
        with self.assertRaisesRegex(RuntimeError, "text_index"):
            list(e.synthesize_segments("A.", lambda: eng.Voice("pack", 1.0)))


# ---------------------------------------------------------------------------- the client

class TestClient(unittest.TestCase):
    EXPIRED = {"ok": True, "seconds": 3.2, proto.REPLY_HELD_SECONDS: 300.0,
               proto.REPLY_INTERRUPTION: {"command": proto.INTERRUPTION_HOLD_EXPIRED, "cut_index": 3,
                                          "sentence_count": 5, "cut_sentence": "Third.",
                                          "unspoken": "Third. Fourth. Fifth."}}

    def test_budgets_include_the_longest_hold(self):
        self.assertEqual(client._speak_budget("x" * 50), 60.0 + 10.0 + proto.HOLD_MAX_SECONDS)

    def test_never_held_results_are_unchanged(self):
        self.assertEqual(client._speak_result({"seconds": 2.04, "held_seconds": 0.0}),
                         "spoke for 2.0s" + proto.AUDIO_NOTE)
        self.assertEqual(client._converse_result({"text": "yes", "held_seconds": 0.0}), "yes" + proto.AUDIO_NOTE)

    def test_resumed_results_say_how_long_she_was_held(self):
        self.assertEqual(client._converse_result({"text": "yes", "held_seconds": 42.4}),
                         "[held 42s, then resumed]\nyes" + proto.AUDIO_NOTE)
        self.assertEqual(client._speak_result({"seconds": 5.0, "held_seconds": 7.0}),
                         "[held 7s, then resumed]\nspoke for 5.0s" + proto.AUDIO_NOTE)

    def test_expired_result(self):
        expected = ('[hold expired after 300s; the call was ended]\n'
                    'cut off in sentence 3 of 5: "Third."\n'
                    'not spoken (from the cut sentence): "Third. Fourth. Fifth."' + proto.AUDIO_NOTE)
        self.assertEqual(client._speak_result(self.EXPIRED), expected)
        converse = {k: v for k, v in self.EXPIRED.items() if k != "seconds"}
        self.assertEqual(client._converse_result(converse), expected)

    INTERRUPTED = {"ok": True, "seconds": 3.2, proto.REPLY_HELD_SECONDS: 0.0, "text": "[speaker: Frank]\nwait",
                   proto.REPLY_INTERRUPTION: {"command": proto.INTERRUPTION_INTERRUPTED, "during": proto.DURING_PLAYING,
                                              "cut_index": 3,
                                              "sentence_count": 5, "cut_sentence": "Third.",
                                              "unspoken": "Third. Fourth. Fifth."}}

    def test_a_continued_turn_says_nothing_was_spoken(self):   # docs/DESIGN_TURN_TAKING.md 4.3
        reply = {**self.INTERRUPTED, "seconds": 0.0,
                 proto.REPLY_INTERRUPTION: {**self.INTERRUPTED[proto.REPLY_INTERRUPTION],
                                            "during": proto.DURING_BEFORE_PLAYING, "cut_index": 1,
                                            "cut_sentence": "One.", "unspoken": "One. Two."}}
        out = client._converse_result(reply)
        self.assertTrue(out.startswith("[his turn continued before this was played; nothing was spoken; "
                                       "he has the turn]\n"), out)
        self.assertIn('not spoken (from the cut sentence): "One. Two."', out)
        self.assertTrue(out.endswith("[speaker: Frank]\nwait" + proto.AUDIO_NOTE))
        self.assertEqual(client._speak_result(reply), out)

    def test_parse_turn_model(self):
        self.assertEqual(eng.parse_turn_model(TURN_MODEL), ("pipecat-ai/smart-turn-v3",
                         "f766f81d3cfdf7737ac64aad813d91bbfd56bf93", "smart-turn-v3.2-cpu.onnx"))
        for bad in ("pipecat-ai/smart-turn-v3:smart-turn-v3.2-cpu.onnx",          # no revision
                    "pipecat-ai/smart-turn-v3@main:smart-turn-v3.2-cpu.onnx",     # a branch, not a commit
                    "pipecat-ai/smart-turn-v3@f766f81d3cfdf7737ac64aad813d91bbfd56bf93:model.bin"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "is not <owner>/<repo>@"):
                eng.parse_turn_model(bad)

    def test_turn_end_without_the_model_raises(self):
        e = eng.Engines.__new__(eng.Engines)
        e._turn = None
        with self.assertRaises(RuntimeError):
            e.turn_end(np.zeros(16000, dtype=np.float32))

    def test_interrupted_result(self):
        expected = ('[interrupted by the owner; he has the turn]\n'
                    'cut off in sentence 3 of 5: "Third."\n'
                    'not spoken (from the cut sentence): "Third. Fourth. Fifth."\n'
                    '[speaker: Frank]\nwait' + proto.AUDIO_NOTE)
        self.assertEqual(client._speak_result(self.INTERRUPTED), expected)
        self.assertEqual(client._converse_result(self.INTERRUPTED), expected)
        self.assertEqual(client._enrol_voice_result(self.INTERRUPTED), expected)

    def test_interrupted_during_a_hold_with_nothing_said_and_nothing_unsaid(self):
        reply = {**self.INTERRUPTED, proto.REPLY_HELD_SECONDS: 12.4,
                 proto.REPLY_INTERRUPTION: {"command": proto.INTERRUPTION_INTERRUPTED, "during": proto.DURING_HELD,
                                            "cut_index": None,
                                            "sentence_count": 5, "cut_sentence": None, "unspoken": ""}}
        del reply["text"]
        self.assertEqual(client._converse_result(reply),
                         '[interrupted by the owner during a 12s hold; he has the turn]\n'
                         'nothing was left unsaid: every sentence had been spoken\n'
                         '[he said nothing after interrupting; the call is up: listen() to hear him]'
                         + proto.AUDIO_NOTE)

    def test_held_then_resumed_then_interrupted_does_not_say_during_a_hold(self):
        reply = {**self.INTERRUPTED, proto.REPLY_HELD_SECONDS: 12.0}   # during "playing"
        self.assertTrue(client._converse_result(reply).startswith("[interrupted by the owner; he has the turn]\n"))

    def test_the_speak_budget_covers_the_listen_after_an_interrupt(self):
        self.assertEqual(client._interrupt_listen_budget(),
                         client._listen_budget(proto.LISTEN_MAX_SECONDS, proto.LISTEN_START_TIMEOUT_SECONDS))
        self.assertGreater(client._interrupt_listen_budget(), proto.LISTEN_MAX_SECONDS)

    def test_an_unknown_interruption_raises(self):
        bad = {**self.EXPIRED, proto.REPLY_INTERRUPTION: {"command": "pause"}}
        with self.assertRaisesRegex(RuntimeError, "unknown interruption"):
            client._speak_result(bad)

    def test_the_instructions_and_docstrings_explain_holds(self):
        self.assertIn("hold expired", client._INSTRUCTIONS)
        self.assertIn("Never say a command phrase alone.", client._INSTRUCTIONS)
        self.assertIn("[interrupted by the owner...]", client._INSTRUCTIONS)
        for tool in (client.speak, client.converse, client.enrol_voice):
            flat = self._flat(tool.__doc__)
            self.assertIn("[hold expired after 300s; the call was ended]", flat)
            self.assertIn('"go ahead", "continue" or "proceed"', flat)
            self.assertIn('"let me interrupt" by itself', flat)
            self.assertIn("[interrupted by the owner; he has the turn]", flat)
            self.assertIn("[he said nothing after interrupting; the call is up: listen() to hear him]", flat)
            self.assertIn("nothing was left unsaid: every sentence had been spoken", flat)
            self.assertIn("There is no voice check on the phrases", flat)

    @staticmethod
    def _flat(text: str) -> str:
        """`text` with every run of whitespace as one space, so wording checks ignore line wrapping."""
        return " ".join(text.split())

    def test_the_instructions_fit_under_claude_codes_cut(self):
        # Claude Code truncates MCP server instructions at 4096 characters.
        self.assertEqual(client.INSTRUCTIONS_MAX_CHARS, 4096)
        self.assertLess(len(client._INSTRUCTIONS), client.INSTRUCTIONS_MAX_CHARS)

    def test_the_length_check_allows_4095_characters_and_refuses_4096(self):
        client.check_instructions_length("x" * 4095)
        with self.assertRaisesRegex(RuntimeError, "are 4096 characters; they must be under 4096"):
            client.check_instructions_length("x" * 4096)

    def test_an_overlong_instructions_text_stops_the_import(self):
        # Run the client's source with 4096 more characters in the instructions, in a fresh interpreter.
        marker = '_INSTRUCTIONS = """\\\n'
        code = ("import pathlib\n"
                f"marker = {marker!r}\n"
                "src = pathlib.Path('speak_server.py').read_text()\n"
                "assert marker in src\n"
                "src = src.replace(marker, marker + 'x' * 4096, 1)\n"
                "exec(compile(src, 'speak_server.py', 'exec'), {'__name__': 'speak_server_overlong'})\n")
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("they must be under 4096", out.stderr)

    def test_the_floor_and_coming_back_come_first(self):
        text = client._INSTRUCTIONS
        floor = text.index("The floor")
        for later in ("Calls:", "Your persona:", "Speaking:"):
            self.assertLess(floor, text.index(later))
        flat = self._flat(text)
        for wording in ("ask him whether he is ready to let you go",
                        "ONE speak() that promises to come back on the call",
                        "leave it waiting in the queue",
                        "While it waits, do not cancel it, resend it, text instead or call().",
                        'If it returns "Telegram call ended during ..." or "needs a connected Telegram call", '
                        "call() back",
                        "pass override_quiet_hours=True without asking",
                        "without asking, set_call_debug(True), place a test call",
                        "Once he lets you go, hand the work to agents.",
                        "After your sign-off, do nothing more on the call: with nobody else waiting the daemon "
                        'hangs up ("[call ended: nobody else was waiting]"), otherwise the next session goes.',
                        "call back. hang_up() only when he asks.",
                        "Never say a command phrase alone."):
            self.assertIn(wording, flat)
        # Owner decision 2026-10-28 supersedes 2026-10-27: no status()/hang_up() step after the sign-off.
        self.assertNotIn("After your sign-off, call status()", flat)
        self.assertNotIn("after your sign-off when status() shows nobody else", flat)
        # The sign-off rule sits inside the floor section.
        self.assertLess(text.index("After your sign-off"), text.index("Calls:"))
        self.assertLess(text.index("sign off with ONE speak()"), text.index("After your sign-off"))
        self.assertNotIn("15 minutes", flat)
        self.assertNotIn("rather than going silent", flat)

    def test_the_docstrings_state_the_sign_off_and_coming_back(self):
        speak = self._flat(client.speak.__doc__)
        self.assertIn("once the owner has said you may go do the work", speak)
        self.assertIn("Then do nothing more on the call: when no other request is queued as it ends, the daemon "
                      "hangs up and the result's last line before the audio note is \"[call ended: nobody else was "
                      "waiting]\"; otherwise the call stays up and the next session takes the floor. Do not call "
                      "hang_up() or call back for it. If the sign-off raises an error other than \"Telegram call "
                      "ended during ...\", the call is still up: send the speak() again.", speak)
        self.assertNotIn("(on an error too)", speak)
        self.assertIn("Use it only when the owner asks you to. After your speak() sign-off the daemon itself hangs "
                      "up when no other request is queued, so never call it for that.",
                      self._flat(client.hang_up.__doc__))
        self.assertIn("Hang up with `hang_up()` only when the owner asks", self._flat(client.call.__doc__))

    def test_no_text_keeps_the_superseded_sign_off_step(self):
        # Owner decision 2026-10-28 supersedes 2026-10-27: the daemon hangs up after the sign-off,
        # so no text tells an agent to call status() then hang_up() after it.
        stale = ("right after your speak() sign-off when status()", "Right after it, call status()",
                 "Check it right after your speak() sign-off", "after your sign-off when status() shows",
                 "After your sign-off, call status()")
        texts = {"_INSTRUCTIONS": client._INSTRUCTIONS, "_QUEUE_NOTE": client._QUEUE_NOTE,
                 "_HOLD_NOTE": client._HOLD_NOTE, "_CALL_NOTE": client._CALL_NOTE}
        texts.update({name: getattr(client, name).__doc__
                      for name in ("speak", "listen", "converse", "call", "hang_up", "status")})
        for name, text in texts.items():
            flat = self._flat(text)
            for wording in stale:
                self.assertNotIn(wording, flat, name)
        converse = self._flat(client.converse.__doc__)
        self.assertIn("While it waits, leave it: do not cancel it, resend it, text instead or call().", converse)
        self.assertIn('"needs a connected Telegram call", call() back.', converse)
        self.assertIn("listen() keeps the floor.", client.listen.__doc__)
        self.assertIn('This `busy` is not call()\'s "busy" outcome.', self._flat(client.status.__doc__))
        self.assertIn("Your request still queues behind it: leave it waiting.", self._flat(client._QUEUE_NOTE))

    def test_a_sign_off_hang_up_adds_its_line_before_the_audio_note(self):
        ended = {proto.REPLY_CALL_ENDED: proto.CALL_ENDED_SIGNOFF}
        self.assertEqual(client._speak_result({"seconds": 2.04, "held_seconds": 0.0, **ended}),
                         "spoke for 2.0s\n[call ended: nobody else was waiting]" + proto.AUDIO_NOTE)
        self.assertEqual(client._speak_result({"seconds": 5.0, "held_seconds": 7.0, **ended}),
                         "[held 7s, then resumed]\nspoke for 5.0s\n[call ended: nobody else was waiting]"
                         + proto.AUDIO_NOTE)
        with self.assertRaisesRegex(RuntimeError, "unknown call_ended 'other' on a speak that played for 1.0s"):
            client._speak_result({"seconds": 1.0, "held_seconds": 0.0, proto.REPLY_CALL_ENDED: "other"})

    def test_an_error_reply_carrying_call_ended_raises_with_the_daemons_error(self):
        # Owner decision 2026-10-28: only a speak that played through ends the call, so an
        # error reply never carries the field; one that does is a daemon fault, reported with
        # the daemon's own error.
        replies = [({"ok": True, "phase": proto.PHASE_STARTED}, b""),
                   ({"ok": False, "error": "boom", "kind": proto.KIND_RUNTIME,
                     proto.REPLY_CALL_ENDED: proto.CALL_ENDED_SIGNOFF}, b"")]
        with mock.patch.object(client, "_daemon", ("127.0.0.1", 1)), \
                mock.patch.object(client.socket, "create_connection", return_value=mock.MagicMock()), \
                mock.patch.object(client, "_identity_fields", return_value={}), \
                mock.patch.object(client, "_current_persona_seen", return_value=None), \
                mock.patch.object(client.proto, "enable_keepalive"), \
                mock.patch.object(client.proto, "send_msg"), \
                mock.patch.object(client.proto, "recv_msg", side_effect=replies):
            with self.assertRaisesRegex(RuntimeError, "sent call_ended 'signoff' on an error reply; its error: boom$"):
                client._request(proto.OP_SPEAK, {"text": "Bye."}, 10)

    def test_the_call_ended_line_only_with_the_field(self):
        # The error path over the wire: test_floor.TestSignOffHangUpOverTheWire.
        self.assertEqual(client._ended_line({proto.REPLY_CALL_ENDED: proto.CALL_ENDED_SIGNOFF}),
                         "\n[call ended: nobody else was waiting]")
        self.assertEqual(client._ended_line({"ok": True}), "")

    def test_the_client_still_imports_no_numpy_torch_or_ntgcalls(self):
        code = ("import sys, speak_server; "
                "print(sorted(m for m in ('numpy', 'torch', 'ntgcalls', 'scipy') if m in sys.modules))")
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.strip(), "[]")




class TestCallAuthentication(HoldServiceCase):
    """Owner decision 2026-12-02 (design 12.7): verify him per call, not per command. A Frank
    reply authenticates its call; later replies on it are still scored and read Frank unless a
    chunk or sentence is clearly another voice (DECISION (Frank, 2026-12-02, about 14:45 PT))."""

    def near(self, score: float) -> np.ndarray:
        other = np.zeros(spk.EMBEDDING_DIM, dtype=np.float32)
        other[0], other[1] = 1.0, -1.0
        other -= (other @ FAKE_VOICE) * FAKE_VOICE
        other /= np.linalg.norm(other)
        return (score * FAKE_VOICE + np.sqrt(1 - score ** 2) * other).astype(np.float32)

    def hear(self, vector: np.ndarray, generation: int = 1) -> str:
        self.engines.embed = lambda audio: vector
        info = self.link.info
        self.link.info = lambda: {**info(), "generation": generation}
        try:
            return self.svc.listen(self.sess, 30, 2.0, 10)["text"]
        finally:
            self.link.info = info

    def labels(self):
        return [(f["label"], f["authenticated"], f["verified"]) for e, f in self.link.events if e == spk.LABEL_EVENT]

    def test_a_verified_reply_authenticates_the_call(self):
        self.assertTrue(self.hear(self.near(0.86)).startswith("[speaker: unverified (under the Frank threshold"))
        self.assertTrue(self.hear(FAKE_VOICE).startswith("[speaker: Frank]"))
        self.assertTrue(self.hear(self.near(0.86)).startswith("[speaker: Frank]"))
        self.assertTrue(self.hear(self.near(0.5)).startswith("[speaker: not Frank]"))
        self.assertTrue(self.hear(self.near(0.86), generation=2).startswith("[speaker: unverified"))
        self.assertEqual(self.labels(), [("unverified (under the Frank threshold, not clearly another voice)", False, False),
                                         (spk.OWNER, False, True), (spk.OWNER, True, False),
                                         (spk.OTHER, True, False),
                                         ("unverified (under the Frank threshold, not clearly another voice)", False, False)])

    def replay(self, replies) -> list[str]:
        """Each reply (Whisper spans as in its clip, scores in the order they are taken) through
        listen; asserts every score was taken. The clips' segments start after the 0.5 s pre-roll
        (tg.PRE_ROLL_SECONDS); the listen saw them 0.5 s later."""
        scores: list[float] = []
        self.engines.embed = lambda audio: self.near(scores.pop(0))
        texts = []
        for spans, taken in replies:
            scores[:] = taken
            spans = [(0.0 if i == 0 else a + 0.5, b + 0.5) for i, (a, b) in enumerate(spans)]
            segments = [spk.Segment(a, b, f" s{i}.") for i, (a, b) in enumerate(spans)]
            audio = np.zeros(int(spans[-1][1] * d.STT_RATE), dtype=np.float32)
            text = "".join(s.text for s in segments).strip()
            with mock.patch.object(self.svc, "_capture", return_value=(audio, segments, text)):
                texts.append(self.svc.listen(self.sess, 30, 2.0, 10)["text"])
            self.assertEqual(scores, [], "a score was not taken")
        return texts

    def test_the_call_of_2026_12_02_1426_replayed(self):
        # Call 0f68fd64:2, 14:26 to 14:29 PT (reply clips): the second reply was labelled Frank
        # though two of its sentences scored under their own ACCEPT, and the call never
        # authenticated, so five later replies read unverified or mixed. Same segments, scores
        # in the order they were taken. DECISION (Frank, 2026-12-02, about 14:45 PT): the Frank
        # reply authenticates the call; every later reply is still scored; the grey-zone and
        # too-short ones read Frank. Design 16.2: his own sentences shorter than
        # SEGMENT_MIN_SECONDS (3 s) are no longer scored alone, so the 2.94 s sentence that
        # scored 0.785 (and read "not Frank") and the 2.12 s and 2.38 s ones take their chunk's
        # label, and every reply after the first reads Frank.
        texts = self.replay([
            ([(0.0, 1.4), (2.46, 3.66), (4.24, 7.82), (7.92, 10.04)], [0.921, 0.932, 0.928]),
            ([(0.0, 1.88), (2.02, 5.56), (5.72, 6.68), (6.88, 8.22), (8.78, 9.94)], [0.955, 0.943]),
            ([(0.0, 5.08)], [0.946]),
            ([(0.0, 1.58)], [0.921]),
            ([(0.0, 0.26)], []),
            ([(0.0, 2.04), (3.06, 4.88), (5.22, 8.36), (9.26, 12.2)], [0.953, 0.866, 0.858]),
            ([(0.0, 1.42)], []),
        ])
        self.assertTrue(texts[0].startswith("[speaker: unverified (under the Frank threshold"), texts[0])
        events = [f for e, f in self.link.events if e == spk.LABEL_EVENT]
        self.assertEqual([c["score"] for c in events[1]["checks"]], [0.955, 0.943])
        self.assertEqual([c["passed"] for c in events[1]["checks"]], [True, False])
        self.assertEqual([c["score"] for c in events[0]["checks"]], [0.921, 0.932, 0.928])
        for i in (1, 2, 3, 4, 5, 6):
            self.assertTrue(texts[i].startswith("[speaker: Frank]\n"), texts[i])
        # The grey-zone replies were scored on the authenticated call; the short ones were not.
        self.assertEqual([[c["score"] for c in f["checks"]] for f in events[2:]],
                         [[0.946], [0.921], [], [0.953, 0.866, 0.858], []])
        self.assertEqual(self.labels(), [("unverified (under the Frank threshold, not clearly another voice)", False, False),
                                         (spk.OWNER, False, False), (spk.OWNER, True, False), (spk.OWNER, True, False),
                                         (spk.OWNER, True, False), (spk.OWNER, True, False), (spk.OWNER, True, False)])
        self.assertEqual(self.svc._authenticated_call, self.svc.key(self.link.info()["generation"]))

    def replay_whisper(self, replies) -> list[str]:
        """Each reply as Whisper gave it in its clip (segments: Whisper's own span, the text, its
        first and last words' times) through engines.word_span and listen, with the scores in
        the order they are taken; asserts every score was taken. Capture time is clip time plus
        the 0.5 s pre-roll (tg.PRE_ROLL_SECONDS)."""
        scores: list[float] = []
        self.engines.embed = lambda audio: self.near(scores.pop(0))
        texts = []
        for whisper, taken in replies:
            scores[:] = taken
            segments = [spk.Segment(*eng.word_span(types.SimpleNamespace(
                start=a + 0.5, end=b + 0.5, text=text,
                words=[types.SimpleNamespace(start=x + 0.5, end=y + 0.5) for x, y in words]))) for a, b, text, words in whisper]
            audio = np.zeros(int((whisper[-1][1] + 0.5) * d.STT_RATE), dtype=np.float32)
            text = "".join(s.text for s in segments).strip()
            with mock.patch.object(self.svc, "_capture", return_value=(audio, segments, text)):
                texts.append(self.svc.listen(self.sess, 30, 2.0, 10)["text"])
            self.assertEqual(scores, [], "a score was not taken")
        return texts

    def test_the_call_of_2026_12_02_1605_replayed(self):
        # Call 22f1918f:3, 16:05 to 16:15 PT (reply clips), authenticated. Whisper's segment span
        # is padded to 2.0 s for a short reply, so "Yeah, now it's fine.", "Yes." and "No." were
        # scored as 2 s chunks (0.798, 0.717, 0.704, under REJECT) and read "not Frank", and the
        # last sentence of the long reply (2.0 s padded, 0.94 s of words) was checked alone at
        # 0.703. Design 12.7, third amendment: spans run word to word. Word times are from
        # large-v3-turbo with word_timestamps on the same clips ("No." is the local run's 1.34
        # to 1.46 s); the scores are WavLM on the same clips and spans against the live print.
        texts = self.replay_whisper([
            ([(0.0, 10.0, " Long enough.", [(0.0, 9.8)])], [0.99]),        # authenticates the call
            ([(0.0, 3.5, " That's a good question.", [(0.0, 2.82)]),
              (3.5, 9.5, " Which one loses more money and why if they both rise by the same percent?", [(3.14, 8.74)]),
              (9.5, 15.5, " I have to believe that, I don't know, right?", [(9.24, 14.98)]),
              (15.5, 18.5, " Because, you know, they already have a gap.", [(15.14, 18.96)]),
              (18.5, 19.5, " So I don't know.", [(19.08, 19.56)]),
              (19.5, 21.5, " I would expect the 10 year to rise more.", [(19.66, 21.38)]),
              (21.5, 29.5, " And when it doesn't, I would say, like I would say that's unhealthy.", [(21.4, 29.6)]),
              (29.5, 31.5, " I'm not sure if that's the word.", [(30.54, 31.48)])],
             [0.955, 0.944, 0.942, 0.947, 0.937, 0.966, 0.965]),   # the 2.82 s first sentence is not scored alone (16.2)
            ([(0.0, 2.0, " Yeah, now it's fine.", [(0.0, 0.16), (0.58, 0.74)])], []),
            ([(0.0, 2.0, " Yes.", [(0.0, 0.46)])], []),
            ([(0.0, 2.0, " No.", [(1.34, 1.46)])], []),
        ])
        for t in texts[1:]:
            self.assertTrue(t.startswith("[speaker: Frank]\n"), t)
        self.assertEqual(self.labels()[1:], [(spk.OWNER, True, False)] * 4)
        # The same "Yes." on Whisper's padded span is a 2 s chunk under REJECT: "not Frank".
        self.assertEqual(self.replay([([(0.0, 1.5)], [0.717])])[0], f"[speaker: not Frank]\n{MOOD_LINE}\ns0.")
        # Another voice talking 2 s or more on the authenticated call is still flagged.
        self.assertTrue(self.replay_whisper([([(0.0, 3.0, " Someone else.", [(0.1, 2.9)])], [0.70])])[0]
                        .startswith("[speaker: not Frank]\n"))

    def test_a_clearly_other_voice_on_an_authenticated_call_reads_not_frank(self):
        self.assertTrue(self.hear(FAKE_VOICE).startswith("[speaker: Frank]"))
        self.assertTrue(self.hear(self.near(spk.REJECT - 0.01)).startswith("[speaker: not Frank]\n"))
        self.assertTrue(self.hear(self.near(spk.REJECT + 0.01)).startswith("[speaker: Frank]\n"))
        self.assertEqual(self.labels(), [(spk.OWNER, False, True), (spk.OTHER, True, False), (spk.OWNER, True, False)])

    def test_an_enrolled_voiceprint_never_changes_on_a_call(self):
        # Design 12.11: no print is refined from replies, verified or not; the stored prints are
        # the ones ACCEPT was calibrated on.
        with open(self.svc.voiceprints.path) as f:
            before = f.read()
        self.hear(FAKE_VOICE)                                    # authenticates, verified
        self.hear(self.near(0.86))                               # grey zone
        self.hear(FAKE_VOICE)
        self.assertEqual([e for e, _ in self.link.events if e in (spk.LEARN_EVENT, spk.LEARN_FAILED_EVENT)], [])
        with open(self.svc.voiceprints.path) as f:
            self.assertEqual(f.read(), before)

    def test_a_new_voiceprint_ends_the_calls_authentication(self):
        self.hear(FAKE_VOICE)
        self.svc._authenticated_call = self.svc.key(1)
        self.svc.voiceprints.save(spk.Enrolment(FAKE_VOICE, 30.0, 10, {"min": 0.9, "median": 0.95, "dropped": 0}),
                                  "healthy")
        with mock.patch.object(spk, "enrol", lambda audio, segments, embed: spk.Enrolment(
                FAKE_VOICE, 30.0, 10, {"min": 0.9, "median": 0.95, "dropped": 0})):
            self.svc.enrol_voice(self.sess, "Talk to me for a bit.", NEVER_LEFT)
        self.assertIsNone(self.svc._authenticated_call)
        self.assertTrue(self.hear(self.near(0.86)).startswith("[speaker: unverified"))

    def test_enrol_voice_takes_the_turn(self):
        self.hear(FAKE_VOICE)
        self.svc._turn = None
        with mock.patch.object(spk, "enrol", lambda audio, segments, embed: spk.Enrolment(
                FAKE_VOICE, 30.0, 10, {"min": 0.9, "median": 0.95, "dropped": 0})):
            self.svc.enrol_voice(self.sess, "Talk to me for a bit.", NEVER_LEFT)
        self.assertEqual(self.svc._turn[1].session_id, self.sess.speaker.session_id)

    def test_a_learning_error_leaves_the_reply_as_labelled(self):
        def broken(call, windows):
            raise OSError("disk full")
        self.svc.voiceprints.learn = broken
        with self.assertLogs("speak", "ERROR"):
            self.assertTrue(self.hear(FAKE_VOICE).startswith("[speaker: Frank]"))
        self.assertIn(spk.LEARN_FAILED_EVENT, [e for e, _ in self.link.events])


if __name__ == "__main__":
    unittest.main()
