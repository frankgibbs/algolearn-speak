"""Streamed speech in the daemon (docs/DESIGN_STREAMED_SPEECH.md, owner decision 2026-10-16):
SpeakService hands Kokoro's lazy per-segment output to TelegramLink.play_watched (play_stream
plus the hold watch, docs/DESIGN_INTERRUPT.md; the hold itself is tested in test_hold.py), the greeting
stays one whole synthesis, and Whisper runs only after the whole speech has played.

Fake engines and a fake link, as in test_whisper_http.py: no CUDA, no Telegram. The link's
own streaming (pump, underruns) is tested in test_speak_telegram.TestPlayStream."""

from __future__ import annotations

import types
import unittest

import numpy as np

import speak_engines as eng
import speak_telegram as tg
import speak_telegram_daemon as d
from test_hold import FAKE_VOICE, HEARD, MOOD_MEDIAN, locked_service

RATE = eng.TTS_RATE


def NEVER_LEFT() -> bool:   # noqa: N802 - the request's client stays
    return False

CHIME = len(d.chime_pcm())
EAR_OPEN = len(d.cue_pcm(880.0, 0.5, 0.5, 0.2))
SETTINGS = {"SPEAK_QUIET_HOURS": "22:00-07:00", "quiet_window": (1320, 420), "SPEAK_END_OF_TURN_BEAT": 1.0, "SPEAK_END_OF_TURN_THRESHOLD": 0.95, 
            "tz": None, "phrases": {"hold on": "hold", "continue": "resume"}}


class FakeEngines:
    """Each text sentence is one segment of 0.5 s per sentence; every step is logged."""

    def __init__(self, log: list) -> None:
        self.log = log
        self.fail_after: int | None = None   # raise after this many segments

    def turn_end(self, audio):   # only the real link asks the turn model
        raise AssertionError("turn_end called through a fake link")

    def voice_pack(self, blend):
        return eng.blend_key(blend)

    def synthesize_segments(self, text: str, voice_of):
        self.log.append(("stream_start", text))
        for i, sentence in enumerate(s for s in text.split(". ") if s):
            if self.fail_after is not None and i == self.fail_after:
                raise RuntimeError("kokoro failed")
            voice_of()
            self.log.append(("synth", i + 1))
            yield i, np.full(RATE // 2, 0.1, dtype=np.float32)

    def synthesize(self, text: str, voice) -> np.ndarray:
        self.log.append(("synthesize_whole", text))
        return np.zeros(RATE * 7, dtype=np.float32)

    def transcribe(self, audio: np.ndarray) -> str:
        self.log.append(("transcribe",))
        return "hi Angie"

    def transcribe_timed(self, audio: np.ndarray) -> list[tuple[float, float, str]]:
        self.log.append(("transcribe",))
        return [(0.0, len(audio) / eng.STT_RATE, "hi Angie")]

    def embed(self, audio: np.ndarray) -> np.ndarray:
        return FAKE_VOICE

    def mood_scores(self, audio: np.ndarray) -> dict[str, float]:
        return dict(MOOD_MEDIAN)

    def release_reply_memory(self, what: str) -> None:
        self.released = getattr(self, "released", 0) + 1


class FakeLink:
    def __init__(self, log: list) -> None:
        self.log = log
        self._state = tg.CONNECTED
        self.drop_during_stream = False
        self.record_result = np.zeros(3 * eng.STT_RATE, dtype=np.float32)
        self.drop_after_record = False
        self.fail_play = False

    def info(self) -> dict:
        return {"state": self._state, "generation": 1, "end_reason": None}

    def state(self) -> str:
        return self._state

    def play(self, audio, rate, speech_from=None, pulse_colour=None) -> None:
        self.log.append(("play", len(audio)))
        if self._state != tg.CONNECTED:
            raise tg.CallEnded("the Telegram call ended during playback")
        if self.fail_play:
            raise RuntimeError("playback failed on a connected call")

    def queue_chime(self, audio, rate) -> bool:   # the captured chime: queued, not waited for (design 14.8)
        self.log.append(("queue_cue", len(audio)))
        if self._state != tg.CONNECTED:
            raise tg.CallEnded("the Telegram call ended before the cue was queued")
        if self.fail_play:
            raise RuntimeError("queueing failed on a connected call")
        return False   # no turn continues on this fake link

    def play_watched(self, segments, rate, classify, accept, pulse_colour) -> tg.PlayOutcome:
        self.log.append(("stream_begin",))
        self.watched_colour = pulse_colour
        samples = 0
        for n, (_tag, seg) in enumerate(segments, 1):
            self.log.append(("queued", n))
            samples += len(seg)
            if self.drop_during_stream:
                self._state = tg.NONE
                raise tg.CallEnded("the Telegram call ended during playback")
        self.log.append(("stream_done",))
        return tg.PlayOutcome(None, samples, None, samples / rate)

    def resolve_continuation(self, op, *, own):   # no turn end opens a net on a fake link (design 4.3)
        return False

    def last_capture_vad(self):   # the audio record() returns: 3 s, every block quiet
        return np.zeros(3 * 16000 // tg.VAD_BLOCK, dtype=np.float32)

    def record(self, max_seconds, silence_seconds, start_timeout_seconds, cue, rate, *, turn, resume=False):
        self.log.append(("record", len(cue)))
        if self.drop_after_record:   # the owner said their piece and hung up
            self._state = tg.NONE
        return self.record_result

    def call(self, audio, rate, caller, pulse_colour) -> str:
        self.log.append(("dial", len(audio)))
        self._state = tg.CONNECTED
        return tg.ANSWERED

    def hang_up(self) -> str:   # a speak with nobody queued ends the call (owner decision 2026-10-28)
        self.log.append(("hang_up",))
        self._state = tg.NONE
        return tg.HUNG_UP

    def record_event(self, event: str, **fields) -> None:
        pass


class ServiceCase(unittest.TestCase):
    def setUp(self):
        self.log: list = []
        self.engines = FakeEngines(self.log)
        self.link = FakeLink(self.log)
        self.svc = locked_service(self.link, self.engines, SETTINGS, lambda event, **fields: None)
        self.sess = d.Session(None, d.Speaker("s-test", "algolearn-speak"))

    def names(self):
        return [e[0] for e in self.log]

    def test_speak_streams_and_interleaves_synthesis_with_queueing(self):
        result = self.svc.speak(self.sess, "One. Two. Three.", NEVER_LEFT)
        self.assertEqual(result, {"seconds": 1.5, "held_seconds": 0.0})   # the same seconds as one whole synthesis
        # Lazy: nothing is synthesized until the link has started the stream (its call check).
        self.assertEqual(self.log, [("stream_begin",), ("stream_start", "One. Two. Three."),
                                    ("synth", 1), ("queued", 1), ("synth", 2), ("queued", 2),
                                    ("synth", 3), ("queued", 3), ("stream_done",),
                                    ("hang_up",)])   # nobody queued: the daemon ends the call
        self.assertNotIn("synthesize_whole", self.names())

    def test_markdown_is_stripped_before_streaming(self):
        self.svc.speak(self.sess, "**Bold** `code`.", NEVER_LEFT)
        self.assertEqual(self.log[1], ("stream_start", "Bold code."))

    def test_empty_text_raises_before_any_audio(self):
        with self.assertRaisesRegex(ValueError, "empty text"):
            self.svc.speak(self.sess, "**`", NEVER_LEFT)
        self.assertEqual(self.log, [])

    def test_converse_listens_and_transcribes_only_after_the_whole_speech(self):
        result = self.svc.converse(self.sess, "One. Two.", 120, 2.0, 45, NEVER_LEFT)
        self.assertEqual(result, {"text": HEARD, "held_seconds": 0.0})
        names = self.names()
        self.assertLess(names.index("stream_done"), names.index("record"))
        self.assertLess(names.index("record"), names.index("transcribe"))
        self.assertEqual(names.count("stream_done"), 1)   # the speech only: no spoken ack
        self.assertEqual(self.log[-2:], [("transcribe",), ("queue_cue", CHIME)])   # chime only after Whisper

    def test_greeting_is_one_whole_synthesis(self):
        self.link._state = tg.NONE
        result = self.svc.call(self.sess, "Hi Frank, it's Angie. Calling about the build.", True, 120, 2.0, 45)
        self.assertEqual(result["outcome"], tg.ANSWERED)
        names = self.names()
        self.assertEqual(names[:2], ["synthesize_whole", "dial"])
        self.assertEqual(self.log[1], ("dial", RATE * 7))
        self.assertNotIn(("stream_start", "Hi Frank, it's Angie. Calling about the build."), self.log)

    def test_a_drop_mid_stream_is_call_ended_and_no_listen_follows(self):
        self.link.drop_during_stream = True
        self.sess.expect("x")   # the session talked on this call
        with self.assertRaisesRegex(d.CallEndedError, "ended during converse"):
            self.svc.converse(self.sess, "One. Two.", 120, 2.0, 45, NEVER_LEFT)
        self.assertNotIn("record", self.names())
        self.assertNotIn("transcribe", self.names())

    def test_a_synthesis_error_mid_stream_propagates_while_connected(self):
        self.engines.fail_after = 1
        with self.assertRaisesRegex(RuntimeError, "kokoro failed"):
            self.svc.speak(self.sess, "One. Two.", NEVER_LEFT)
        self.assertNotIn("stream_done", self.names())
        self.assertNotIn(("hang_up",), self.log)   # a failed speak leaves the call up (owner decision 2026-10-28)


class FakeAudio:
    """Stands in for Kokoro's torch tensor: detach().cpu().numpy()."""

    def __init__(self, a: np.ndarray) -> None:
        self.a = a

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class TestEnginesSynthesis(unittest.TestCase):
    """Engines.synthesize_segments / synthesize against a fake KPipeline: one Kokoro call per
    sentence, each with the voice voice_of() gives right then (docs/DESIGN_PERSONAS.md 4.5)."""

    def engines(self, chunks: dict[str, list[np.ndarray]], seen: list):
        e = eng.Engines("hexgrad/Kokoro-82M", "large-v3-turbo", "en")

        def kokoro(text, voice, speed, split_pattern):
            seen.append((text, voice, speed, split_pattern))
            for c in chunks.get(text, []):
                seen.append("made")
                yield types.SimpleNamespace(audio=FakeAudio(c), text_index=0)

        e._kokoro = kokoro
        return e

    def test_segments_are_lazy_one_kokoro_call_per_sentence(self):
        seen: list = []
        e = self.engines({"A.": [np.ones((1, 3), dtype=np.float64)], "B.": [np.zeros(2, dtype=np.float32)]}, seen)
        it = e.synthesize_segments("A. B.", lambda: eng.Voice("pack", 1.1))
        i, first = next(it)
        self.assertEqual(seen.count("made"), 1)   # lazy: the second sentence is not made yet
        self.assertEqual((i, first.dtype, first.shape), (0, np.float32, (3,)))
        i, second = next(it)
        self.assertEqual((i, second.shape), (1, (2,)))
        self.assertEqual([x for x in seen if x != "made"], [("A.", "pack", 1.1, eng.SENTENCE_SPLIT),
                                                            ("B.", "pack", 1.1, eng.SENTENCE_SPLIT)])

    def test_voice_of_is_asked_once_per_sentence(self):
        seen: list = []
        e = self.engines({"A.": [np.ones(2)], "B.": [np.ones(2), np.ones(2)], "C.": [np.ones(2)]}, seen)
        voices = iter([eng.Voice("p1", 1.0), eng.Voice("p2", 0.9), eng.Voice("p3", 1.2)])
        got = list(e.synthesize_segments("A. B. C.", lambda: next(voices)))
        self.assertEqual([i for i, _ in got], [0, 1, 1, 2])
        self.assertEqual([(x[1], x[2]) for x in seen if x != "made"], [("p1", 1.0), ("p2", 0.9), ("p3", 1.2)])

    def test_whole_synthesis_concatenates_in_one_voice(self):
        seen: list = []
        e = self.engines({"A. B.": [np.ones(3, dtype=np.float32), np.zeros(2, dtype=np.float32)]}, seen)
        np.testing.assert_array_equal(e.synthesize("A. B.", eng.Voice("pack", 0.8)),
                                      np.array([1, 1, 1, 0, 0], dtype=np.float32))
        self.assertEqual(seen[0], ("A. B.", "pack", 0.8, eng.SENTENCE_SPLIT))

    def test_no_audio_raises(self):
        e = self.engines({}, [])
        with self.assertRaisesRegex(RuntimeError, "produced no audio"):
            list(e.synthesize_segments("A.", lambda: eng.Voice("pack", 1.0)))
        with self.assertRaisesRegex(RuntimeError, "produced no audio"):
            e.synthesize("...", eng.Voice("pack", 1.0))


class ListenCues(ServiceCase):
    """Owner decisions 2026-10-16: the ear-open beep opens the ear, and the rising two-note
    chime plays once Whisper has the transcript (so Whisper never overlaps outgoing audio).
    No ear-closed beep and no spoken "Processing." ack."""

    def test_chime_is_a_rising_two_note_chime_distinct_from_the_beeps(self):
        self.assertNotEqual(CHIME, EAR_OPEN)
        self.assertEqual(CHIME, int(RATE * 0.10) + int(RATE * 0.14))

    def test_listen_plays_the_ear_open_cue_then_transcribes_then_chimes(self):
        result = self.svc.listen(self.sess, 120, 2.0, 45)
        self.assertEqual(result, {"text": HEARD})
        self.assertEqual(self.log, [("record", EAR_OPEN), ("transcribe",), ("queue_cue", CHIME)])

    def test_converse_chimes_only_after_whisper(self):
        self.svc.converse(self.sess, "One. Two.", 120, 2.0, 45, NEVER_LEFT)
        after = self.log[self.names().index("record") + 1:]
        self.assertEqual(after, [("transcribe",), ("queue_cue", CHIME)])
        self.assertEqual(self.names().count("stream_done"), 1)   # no spoken ack

    def test_call_listen_chimes_only_after_whisper(self):
        self.link._state = tg.NONE
        result = self.svc.call(self.sess, "Hi Frank, it's Angie. Calling about the build.", True, 120, 2.0, 45)
        self.assertEqual(result, {"outcome": tg.ANSWERED, "text": HEARD})
        self.assertEqual(self.log[-3:], [("record", EAR_OPEN), ("transcribe",), ("queue_cue", CHIME)])
        self.assertNotIn("stream_begin", self.names())

    def test_a_drop_right_after_the_capture_still_reports_the_words(self):
        self.link.drop_after_record = True
        with self.assertRaisesRegex(d.CallEndedError, "transcript before the drop: '\\[speaker: Frank\\]\\\\n\\[mood: neutral .*\\]\\\\nhi Angie'"):
            self.svc.listen(self.sess, 120, 2.0, 45)
        self.assertEqual(self.log, [("record", EAR_OPEN), ("transcribe",), ("queue_cue", CHIME)])

    def test_a_chime_failure_on_a_connected_call_raises(self):
        self.link.fail_play = True
        with self.assertRaisesRegex(RuntimeError, "queueing failed on a connected call"):
            self.svc.listen(self.sess, 120, 2.0, 45)

    def test_no_speech_plays_the_timeout_beep_and_raises(self):
        self.link.record_result = tg.TIMEOUT
        with self.assertRaises(d.NoSpeech):
            self.svc.listen(self.sess, 120, 2.0, 45)
        self.assertEqual(self.names(), ["record", "play"])
        self.assertNotEqual(self.log[1], ("queue_cue", CHIME))
        self.assertNotIn("transcribe", self.names())

    def test_the_daemon_does_not_require_an_ack_setting(self):
        self.assertNotIn("SPEAK_ACK_TEXT", d.REQUIRED_SPEAK_ENV)


if __name__ == "__main__":
    unittest.main()
