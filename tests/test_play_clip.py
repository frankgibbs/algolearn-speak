"""play_clip (DECISION Frank, 2026-12-03: hear recorded TTS samples on the call): the WAV
decode, the service op (turn, floor, the interrupt-only watch, converse's listen), the wire
(the WAV rides as the request payload; any other op's payload is refused) and the client's
file read and result text. Fake link and engines; no CUDA, no Telegram.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import socket
import struct
import sys
import tempfile
import unittest
import wave
from unittest import mock

import numpy as np
from scipy.io import wavfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import speak_protocol as proto  # noqa: E402
import speak_server as client  # noqa: E402
import speak_telegram as tg  # noqa: E402
import speak_telegram_daemon as d  # noqa: E402
from test_daemon_wire import ID_A, as_session, seen_key  # noqa: E402
from test_hold import (HEARD, SETTINGS, Clock, FakeEngines, HoldServiceCase, LockedService, ScriptedLink,  # noqa: E402
                       _locked, temp_clips, temp_missed, temp_mood, temp_personas, temp_voiceprints)

LockedService.play_clip = _locked("play_clip")
LockedService.play_set_item = _locked("play_set_item")
NEVER_LEFT = lambda: False  # noqa: E731


def wav_bytes(samples: np.ndarray, rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    wavfile.write(buf, rate, samples)
    return buf.getvalue()


def pcm16(seconds: float, rate: int = 24000, value: int = 16384) -> np.ndarray:
    return np.full(int(seconds * rate), value, dtype=np.int16)


class TestDecodeClip(unittest.TestCase):
    def test_mono_int16_at_its_own_rate(self):
        audio, rate = d.decode_clip(wav_bytes(pcm16(1.5)))
        self.assertEqual(rate, 24000)
        self.assertEqual(audio.dtype, np.float32)
        self.assertEqual(len(audio), 36000)
        self.assertAlmostEqual(float(audio[0]), 0.5)

    def test_the_stdlib_wave_writer_format_decodes(self):   # the bench clips' format (16-bit mono 24 kHz)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes(pcm16(0.5, value=-16384).tobytes())
        audio, rate = d.decode_clip(buf.getvalue())
        self.assertEqual((rate, len(audio)), (24000, 12000))
        self.assertAlmostEqual(float(audio[0]), -0.5)

    def test_stereo_is_mixed_down(self):
        stereo = np.stack([pcm16(0.5, value=16384), pcm16(0.5, value=0)], axis=1)
        audio, _ = d.decode_clip(wav_bytes(stereo))
        self.assertEqual(audio.ndim, 1)
        self.assertAlmostEqual(float(audio[0]), 0.25)

    def test_float_uint8_and_int32(self):
        self.assertAlmostEqual(float(d.decode_clip(wav_bytes(np.full(100, 0.25, np.float32)))[0][0]), 0.25)
        self.assertAlmostEqual(float(d.decode_clip(wav_bytes(np.full(100, 192, np.uint8)))[0][0]), 0.5)
        self.assertAlmostEqual(float(d.decode_clip(wav_bytes(np.full(100, 1 << 30, np.int32)))[0][0]), 0.5)

    def test_bad_input_is_refused_with_the_reason(self):
        cases = [
            (b"", "no WAV file"),
            (b"RIFF....WAVEjunk", "not a readable WAV"),
            (b"not a wav at all", "not a readable WAV"),
            (wav_bytes(pcm16(0.1), rate=96000), "96000 Hz"),
            (wav_bytes(np.zeros((100, 3), np.int16)), "3 channels"),
            (wav_bytes(np.zeros(0, np.int16)), "no samples"),
            (wav_bytes(np.full(100, np.nan, np.float32)), "non-finite"),
            (wav_bytes(pcm16(1.0))[:-1000], "truncated"),
            (wav_bytes(pcm16(proto.MAX_CLIP_SECONDS + 1, rate=8000), rate=8000), "the limit is 120s"),
        ]
        for data, why in cases:
            with self.subTest(why=why), self.assertRaisesRegex(ValueError, why):
                d.decode_clip(data)


class TestPlayClipService(HoldServiceCase):
    CLIP = np.full(24000 * 3, 0.2, dtype=np.float32)

    def setUp(self):
        super().setUp()
        self.engines.heard = "hi Angie"

    def test_plays_the_clip_then_listens_and_keeps_the_floor(self):
        result = self.svc.play_clip(self.sess, self.CLIP, 24000, 30, 1.5, 20)
        self.assertEqual(result, {"clip_seconds": 3.0, "played_seconds": 0.5, "interrupted": False, "text": HEARD})
        plays = [e for e in self.log if e[0] == "play"]
        self.assertEqual(plays, [("play", ["clip"], d.CLIP_ACCEPT)])   # interrupt only: no hold
        self.assertEqual(d.CLIP_ACCEPT, frozenset({proto.CMD_INTERRUPT}))
        self.assertIn(("record", 30, 1.5, 20), self.log)
        self.assertEqual(self.svc.lock._floor, self.sess.speaker)   # kept, as converse keeps it
        self.assertEqual(self.link.watched_colour, self.svc.personas.persona_of("algolearn-speak").pulse_colour)

    def test_needs_a_connected_call(self):
        self.link._state = tg.NONE
        with self.assertRaisesRegex(RuntimeError, "play_clip needs a connected Telegram call"):
            self.svc.play_clip(self.sess, self.CLIP, 24000, 30, 1.5, 20)
        self.assertEqual([e for e in self.log if e[0] == "play"], [])

    def test_no_speech_raises_as_converse(self):
        self.link.no_speech = True
        with self.assertRaises(d.NoSpeech):
            self.svc.play_clip(self.sess, self.CLIP, 24000, 30, 1.5, 20)

    def test_let_me_interrupt_cuts_it_and_he_has_the_turn(self):
        self.link.cuts = [(1, False, proto.CMD_INTERRUPT)]
        result = self.svc.play_clip(self.sess, self.CLIP, 24000, 30, 1.5, 20)
        self.assertEqual(result, {"clip_seconds": 3.0, "played_seconds": 0.25, "interrupted": True, "text": HEARD})
        self.assertIn(("record", 30, 1.5, 20), self.log)

    def test_interrupted_then_silence_leaves_out_the_text(self):
        self.link.cuts = [(1, False, proto.CMD_INTERRUPT)]
        self.link.no_speech = True
        result = self.svc.play_clip(self.sess, self.CLIP, 24000, 30, 1.5, 20)
        self.assertEqual(result, {"clip_seconds": 3.0, "played_seconds": 0.25, "interrupted": True})

    def test_a_drop_during_the_clip_raises_call_ended(self):
        self.sess.expect("x")

        def drop(*args):
            self.link._state = tg.NONE
            raise tg.CallEnded("the Telegram call ended during playback")
        self.link.play_watched = drop
        with self.assertRaisesRegex(d.CallEndedError, "ended during play_clip"):
            self.svc.play_clip(self.sess, self.CLIP, 24000, 30, 1.5, 20)


class TestPlaySetService(HoldServiceCase):
    """One play_set item (DECISION Frank, 2026-12-04): intro, gap, clip; only the final item listens."""
    CLIP = np.full(24000 * 3, 0.2, dtype=np.float32)
    GAP = 0.5 - proto.SET_GAP_SECONDS   # the fake reports 0.5 s per segment played; the gap is not the clip's

    def item(self, intro, final):
        return self.svc.play_set_item(self.sess, self.CLIP, 24000, intro, final, 30, 1.5, 20, NEVER_LEFT)

    def test_a_middle_item_says_its_intro_plays_its_clip_and_does_not_listen(self):
        result = self.item("Number one. Ryan, sarcastic.", False)
        self.assertEqual(result, {"clip_seconds": 3.0, "played_seconds": max(0.0, round(self.GAP, 2)),
                                  "interrupted": False, proto.REPLY_HELD_SECONDS: 0.0})
        plays = [e for e in self.log if e[0] == "play"]
        self.assertEqual(plays, [("play", [0, 1], proto.ACCEPT_PLAYING), ("play", ["clip"], d.CLIP_ACCEPT)])
        self.assertNotIn("record", [e[0] for e in self.log])
        self.assertEqual(self.svc.lock._floor, self.sess.speaker)   # kept: the next item follows

    def test_the_final_item_without_an_intro_plays_then_listens(self):
        result = self.item(None, True)
        self.assertEqual(result["text"], HEARD)
        self.assertEqual([e for e in self.log if e[0] == "play"], [("play", ["clip"], d.CLIP_ACCEPT)])
        self.assertIn(("record", 30, 1.5, 20), self.log)
        self.assertEqual(self.svc.lock._floor, self.sess.speaker)

    def test_let_me_interrupt_in_a_middle_clip_listens(self):
        self.link.cuts = [(1, False, proto.CMD_INTERRUPT)]
        result = self.item(None, False)
        self.assertTrue(result["interrupted"])
        self.assertEqual(result["text"], HEARD)
        self.assertIn(("record", 30, 1.5, 20), self.log)

    def test_let_me_interrupt_in_the_intro_skips_the_clip_and_listens(self):
        self.link.cuts = [(1, False, proto.CMD_INTERRUPT)]
        result = self.item("One. Two.", False)
        self.assertEqual(result[proto.REPLY_INTERRUPTION]["command"], proto.INTERRUPTION_INTERRUPTED)
        self.assertEqual(result["text"], HEARD)
        self.assertEqual((result["played_seconds"], result["interrupted"]), (0.0, False))
        self.assertEqual(len([e for e in self.log if e[0] == "play"]), 1)   # the clip never played

    def test_an_intro_hold_that_expires_ends_the_call_and_the_clip_does_not_play(self):
        self.link.cuts = [(1, False)]
        self.link.holds = [(300.0, None)]
        result = self.item("One. Two.", True)
        self.assertEqual(result[proto.REPLY_INTERRUPTION]["command"], proto.INTERRUPTION_HOLD_EXPIRED)
        self.assertNotIn("text", result)
        self.assertEqual(len([e for e in self.log if e[0] == "play"]), 1)
        self.assertNotIn("record", [e[0] for e in self.log])
        self.assertEqual(self.link.hung_up, 1)

    def test_an_intro_held_then_resumed_reports_the_hold(self):
        self.link.cuts = [(1, False)]
        self.link.holds = [(4.0, proto.CMD_RESUME)]
        result = self.item("One. Two.", True)
        self.assertEqual(result[proto.REPLY_HELD_SECONDS], 4.0)
        self.assertEqual(result["text"], HEARD)

    def test_played_seconds_leaves_out_the_gap(self):
        def cut_at_2s(segments, rate, classify, accept, pulse_colour):
            list(segments)
            return tg.PlayOutcome(proto.CMD_INTERRUPT, 1, "clip", 2.0)
        with mock.patch.object(self.link, "play_watched", cut_at_2s):
            result = self.item(None, False)
        self.assertEqual((result["played_seconds"], result["interrupted"]), (round(2.0 - proto.SET_GAP_SECONDS, 2), True))

    def test_an_empty_intro_is_refused_before_anything_plays(self):
        with self.assertRaisesRegex(ValueError, "empty text"):
            self.item("  ", True)
        self.assertEqual([e for e in self.log if e[0] == "play"], [])

    def test_needs_a_connected_call(self):
        self.link._state = tg.NONE
        with self.assertRaisesRegex(RuntimeError, "play_set needs a connected Telegram call"):
            self.item("One.", True)


class ClipLink(ScriptedLink):
    """ScriptedLink for a real SpeakDaemon: records what play_watched was given."""

    def __init__(self) -> None:
        super().__init__([], Clock())
        self.played: list[tuple[int, int]] = []   # (rate, samples)
        self.events = tg.CallEventLog()

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def record_event(self, event: str, **fields) -> None:
        self.events.record(None, event, **fields)

    def play_watched(self, segments, rate, classify, accept, pulse_colour):
        segs = list(segments)
        self.played.append((rate, sum(len(a) for _, a in segs)))
        return super().play_watched(iter(segs), rate, classify, accept, pulse_colour)


class TestPlayClipWire(unittest.TestCase):
    def setUp(self):
        self.link = ClipLink()
        self.daemon = d.SpeakDaemon(self.link, FakeEngines([]), temp_personas(), temp_missed(), temp_voiceprints(),
                                    temp_clips(), temp_mood(), SETTINGS, d.DebugControl(), port=0, http_port=0)
        self.daemon.start()
        self.addCleanup(self.daemon.stop)
        self.addr = ("127.0.0.1", self.daemon._server.server_address[1])
        self.ident = {**ID_A, "_seen": seen_key(self.daemon, ID_A)}
        tmp = tempfile.mkdtemp(prefix="speak-clip-")
        self.addCleanup(shutil.rmtree, tmp, True)
        self.tmp = tmp

    def clip_file(self, data: bytes, name: str = "clip.wav") -> str:
        path = os.path.join(self.tmp, name)
        with open(path, "wb") as f:
            f.write(data)
        return path

    def play(self, path: str) -> str:
        with mock.patch.object(client, "_daemon", self.addr):
            return as_session(self.ident, client._play_clip_sync, path, 30.0, 1.5, 20.0)

    def test_the_wav_rides_the_request_and_plays_at_its_rate(self):
        # 30 s of 16-bit mono at 22.05 kHz is about 1.3 MB: over the 1 MiB cap the other ops keep.
        path = self.clip_file(wav_bytes(pcm16(30.0, rate=22050), rate=22050))
        self.assertGreater(os.path.getsize(path), proto.MAX_PAYLOAD_BYTES)
        result = self.play(path)
        self.assertEqual(self.link.played, [(22050, 30 * 22050)])
        self.assertEqual(result, f"[played the 30.0s clip]\n{HEARD}{proto.AUDIO_NOTE}")

    def test_a_bad_wav_is_a_value_error_and_nothing_plays(self):
        path = self.clip_file(b"not a wav at all")
        with self.assertRaisesRegex(ValueError, "not a readable WAV"):
            self.play(path)
        self.assertEqual(self.link.played, [])

    def test_another_op_with_a_payload_is_refused(self):
        header = {"op": proto.OP_CONVERSE, proto.FIELD_PROTOCOL: proto.PROTOCOL_VERSION, "text": "One.",
                  "max_seconds": 30, "silence_seconds": 1.5, "start_timeout_seconds": 20, "expect_generation": None,
                  proto.FIELD_PERSONA_SEEN: self.ident["_seen"], **ID_A}
        with socket.create_connection(self.addr, timeout=10) as s:
            proto.send_msg(s, header, b"RIFFxxxx")
            reply, _ = proto.recv_msg(s)
        self.assertIs(reply["ok"], False)
        self.assertEqual(reply["kind"], proto.KIND_VALUE)
        self.assertIn("carries no payload", reply["error"])
        self.assertEqual(self.link.played, [])

    def test_the_payload_cap_is_per_op(self):
        big = {"op": proto.OP_CONVERSE, "payload_len": proto.MAX_PAYLOAD_BYTES + 1}
        clip = {"op": proto.OP_PLAY_CLIP, "payload_len": proto.MAX_PAYLOAD_BYTES + 1}
        too_big_clip = {"op": proto.OP_PLAY_CLIP, "payload_len": proto.MAX_CLIP_BYTES + 1}

        def framed(header: dict) -> socket.socket:
            a, b = socket.socketpair()
            raw = json.dumps(header).encode()
            a.sendall(struct.pack(">I", len(raw)) + raw)
            a.close()
            return b
        for header in (big, too_big_clip):
            with self.subTest(header=header), framed(header) as s, self.assertRaisesRegex(ValueError, "bad payload_len"):
                proto.recv_msg(s)
        with framed(clip) as s, self.assertRaises(ConnectionError):   # past the length check, then EOF
            proto.recv_msg(s)


class TestPlaySetWire(TestPlayClipWire):
    """play_clips over the wire: one play_set request per clip, the intros, the gap, one listen."""

    def play_set(self, clips: list, ident: dict | None = None) -> str:
        with mock.patch.object(client, "_daemon", self.addr):
            return as_session(ident or self.ident, client._play_clips_sync, clips, 30.0, 1.5, 20.0)

    def test_three_clips_play_without_stopping_then_one_listen(self):
        files = [self.clip_file(wav_bytes(pcm16(s, rate=r), rate=r), f"{i}.wav")
                 for i, (s, r) in enumerate([(2.0, 24000), (3.0, 22050), (30.0, 22050)])]
        self.assertGreater(os.path.getsize(files[2]), proto.MAX_PAYLOAD_BYTES)
        result = self.play_set([{"path": files[0], "intro": "Number one."}, {"path": files[1]},
                                {"path": files[2], "intro": "Number three."}])
        gap = lambda r: int(round(proto.SET_GAP_SECONDS * r))  # noqa: E731
        self.assertEqual(self.link.played, [(d.TTS_RATE, 12000), (24000, gap(24000) + 48000),
                                            (22050, gap(22050) + 66150),
                                            (d.TTS_RATE, 12000), (22050, gap(22050) + 30 * 22050)])
        self.assertEqual(result, f"[played all 3 clips, 35.0s of clips]\n{HEARD}{proto.AUDIO_NOTE}")
        self.assertEqual([e[0] for e in self.link.log].count("record"), 1)   # one listen, at the end

    def test_a_bad_file_anywhere_in_the_set_fails_it_before_anything_plays(self):
        good = self.clip_file(wav_bytes(pcm16(1.0)), "good.wav")
        bad = self.clip_file(wav_bytes(pcm16(0.1, rate=96000), rate=96000), "bad.wav")
        with self.assertRaisesRegex(ValueError, "96000 Hz"):
            self.play_set([{"path": good}, {"path": bad}])
        self.assertEqual(self.link.played, [])

    def test_a_stale_persona_refuses_an_intro_and_nothing_plays(self):
        path = self.clip_file(wav_bytes(pcm16(1.0)))
        stale = {**ID_A, "_seen": "not-the-persona:0"}
        with self.assertRaisesRegex(ValueError, r"(?s)0 of 1 clips played.*Nothing was spoken"):
            self.play_set([{"path": path, "intro": "Number one."}], stale)
        self.assertEqual(self.link.played, [])

    def test_no_intro_is_not_voiced_so_a_stale_persona_still_plays(self):
        path = self.clip_file(wav_bytes(pcm16(1.0)))
        stale = {**ID_A, "_seen": "not-the-persona:0"}
        result = self.play_set([{"path": path}], stale)
        self.assertIn("[played all 1 clips", result)
        self.assertIn("[persona: you are", result)

    def test_interrupting_the_second_clip_stops_the_set(self):
        files = [self.clip_file(wav_bytes(pcm16(2.0)), f"{i}.wav") for i in range(4)]
        self.link.cuts = [None, (1, False, proto.CMD_INTERRUPT)]
        result = self.play_set([{"path": f} for f in files])
        self.assertEqual(len(self.link.played), 2)
        self.assertTrue(result.startswith("[interrupted by the owner after "))
        self.assertIn("of clip 2 of 4 (2.0s); clips 3 to 4 were not played; he has the turn]", result)

    def test_let_me_interrupt_in_an_intro_stops_the_set(self):
        files = [self.clip_file(wav_bytes(pcm16(2.0)), f"{i}.wav") for i in range(3)]
        self.link.cuts = [None, (1, False, proto.CMD_INTERRUPT)]   # clip 1 plays; clip 2's intro is cut
        result = self.play_set([{"path": files[0]}, {"path": files[1], "intro": "Two. Ryan."}, {"path": files[2]}])
        self.assertEqual(len(self.link.played), 2)
        self.assertTrue(result.startswith("[play_clips: stopped in the intro to clip 2 of 3; "
                                          "clips 2 to 3 were not played]\n[interrupted by the owner"), result)

    def test_a_clip_the_daemon_refuses_mid_set_says_how_far_the_set_got(self):
        files = [self.clip_file(wav_bytes(pcm16(1.0)), f"{i}.wav") for i in range(3)]
        real = d.decode_clip
        calls = []

        def second_fails(data):
            calls.append(1)
            if len(calls) == 2:
                raise ValueError("clip: not decodable")
            return real(data)
        with mock.patch.object(d, "decode_clip", second_fails), \
                self.assertRaisesRegex(ValueError, r"(?s)\[play_clips: clips 1 to 1 played, then clip 2 failed.*not decodable"):
            self.play_set([{"path": f} for f in files])
        self.assertEqual(len(self.link.played), 1)

    def test_a_daemon_before_play_set_is_reported_as_a_protocol_mismatch(self):
        path = self.clip_file(wav_bytes(pcm16(1.0)))
        with mock.patch.object(proto, "CLIP_OPS", frozenset({proto.OP_PLAY_CLIP})), \
                self.assertRaisesRegex(ValueError, r"protocol mismatch: speak daemon at .* does not know 'play_set'"):
            self.play_set([{"path": path}])
        self.assertEqual(self.link.played, [])

    def test_nobody_speaking_after_the_set_is_a_timeout_that_says_all_played(self):
        path = self.clip_file(wav_bytes(pcm16(1.0)))
        self.link.no_speech = True
        with self.assertRaisesRegex(TimeoutError, r"\[play_clips: all 2 clips played\]"):
            self.play_set([{"path": path}, {"path": path}])


class TestPlayClipClient(unittest.TestCase):
    def test_read_clip_refuses_a_missing_empty_or_oversized_file(self):
        with self.assertRaisesRegex(ValueError, "is not a file on this computer"):
            client._read_clip("/nonexistent/clip.wav", "play_clip")
        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            with self.assertRaisesRegex(ValueError, "is empty"):
                client._read_clip(f.name, "play_clip")
            f.write(b"x")
            f.flush()
            with mock.patch.object(proto, "MAX_CLIP_BYTES", 0), self.assertRaisesRegex(ValueError, "over the 0-byte limit"):
                client._read_clip(f.name, "play_clip")
        with self.assertRaisesRegex(ValueError, "is relative"):
            client._read_clip("clips/F-neutral_07.wav", "play_clip")

    def test_result_lines(self):
        played = {"ok": True, "clip_seconds": 5.92, "played_seconds": 5.92, "interrupted": False, "text": "nice"}
        self.assertEqual(client._play_clip_result(played), f"[played the 5.9s clip]\nnice{proto.AUDIO_NOTE}")
        cut = {"ok": True, "clip_seconds": 5.92, "played_seconds": 2.0, "interrupted": True, "text": "stop"}
        self.assertEqual(client._play_clip_result(cut),
                         f"[interrupted by the owner after 2.0s of the 5.9s clip; he has the turn]\nstop{proto.AUDIO_NOTE}")
        silent = {k: v for k, v in cut.items() if k != "text"}
        self.assertIn("he said nothing after interrupting", client._play_clip_result(silent))
        continued = {**cut, "played_seconds": 0.0, proto.REPLY_CONTINUED: True}   # docs/DESIGN_TURN_TAKING.md 4.3
        self.assertEqual(client._play_clip_result(continued),
                         "[his turn continued before the 5.9s clip was played; it was not played; he has the turn]\n"
                         f"stop{proto.AUDIO_NOTE}")

    def test_the_tool_doc_states_the_limits_in_force(self):
        doc = client.play_clip.__doc__
        self.assertIn(f"up to {proto.MAX_CLIP_SECONDS:g} s and {proto.MAX_CLIP_BYTES >> 20} MiB", doc)
        self.assertIn(f"{d.CLIP_MIN_RATE // 1000} to {d.CLIP_MAX_RATE // 1000} kHz", doc)


class TestPlayClipsClient(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="speak-set-")
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def path(self, data: bytes, name: str = "c.wav") -> str:
        p = os.path.join(self.tmp, name)
        with open(p, "wb") as f:
            f.write(data)
        return p

    def test_check_wav_accepts_what_decode_clip_accepts(self):
        for data in (wav_bytes(pcm16(1.0)), wav_bytes(np.full(100, 0.25, np.float32)),
                     wav_bytes(np.zeros((100, 2), np.int16), rate=48000), wav_bytes(pcm16(1.0, rate=8000), rate=8000)):
            client._check_wav(data, "x.wav")
            d.decode_clip(data)

    def test_check_wav_refuses_with_the_reason(self):
        cases = [
            (b"not a wav at all", "not a WAV file"),
            (wav_bytes(pcm16(0.1, rate=96000), rate=96000), "96000 Hz"),
            (wav_bytes(np.zeros((100, 3), np.int16)), "3 channels"),
            (wav_bytes(np.zeros(0, np.int16)), "no samples"),
            (wav_bytes(pcm16(1.0))[:-1000], "truncated"),
            (wav_bytes(pcm16(proto.MAX_CLIP_SECONDS + 1, rate=8000), rate=8000), "the limit is 120s"),
            (b"RIFF\x04\x00\x00\x00WAVE", "no data chunk"),
            (wav_bytes(np.zeros(100, np.int64)), "64-bit PCM"),
            (self.patched(wav_bytes(pcm16(0.1)), bits=12), "12-bit PCM"),
            (self.extensible(wav_bytes(pcm16(0.1)), subformat=2), "WAV format 2"),
        ]
        for data, why in cases:
            with self.subTest(why=why), self.assertRaisesRegex(ValueError, why):
                client._check_wav(data, "x.wav")

    @staticmethod
    def patched(data: bytes, bits: int) -> bytes:
        """`data` with its fmt chunk's bits-per-sample changed (fmt is the first chunk, at byte 12)."""
        return data[:34] + struct.pack("<H", bits) + data[36:]

    @staticmethod
    def extensible(data: bytes, subformat: int) -> bytes:
        """`data` (a 16-byte fmt chunk first) rewritten as WAVE_FORMAT_EXTENSIBLE with `subformat`."""
        fmt = bytearray(data[20:36])
        fmt[0:2] = struct.pack("<H", 0xFFFE)
        ext = bytes(fmt) + struct.pack("<HHI", 22, 16, 0) + struct.pack("<H", subformat) + bytes(14)
        rest = data[36:]
        body = b"WAVE" + b"fmt " + struct.pack("<I", len(ext)) + ext + rest
        return b"RIFF" + struct.pack("<I", len(body)) + body

    def test_check_wav_reads_the_extensible_subformat(self):
        client._check_wav(self.extensible(wav_bytes(pcm16(0.1)), subformat=1), "x.wav")

    def test_read_set_names_the_clip_in_its_errors(self):
        good = self.path(wav_bytes(pcm16(0.5)))
        bad = self.path(wav_bytes(pcm16(0.1, rate=96000), rate=96000), "bad.wav")
        with self.assertRaisesRegex(ValueError, "^play_clips: clip 2: .*96000 Hz"):
            client._read_set([{"path": good}, {"path": bad}])
        with self.assertRaisesRegex(ValueError, "^play_clips: clip 2: .* is not a file"):
            client._read_set([{"path": good}, {"path": good + ".missing"}])

    def test_read_set_checks_the_shape_of_the_list(self):
        good = self.path(wav_bytes(pcm16(0.5)))
        cases = [([], "non-empty list"), ([{"path": good}] * (proto.MAX_SET_CLIPS + 1), f"at most {proto.MAX_SET_CLIPS}"),
                 ([{"file": good}], "clip 1 must be"), ([{"path": good, "intro": ""}], "intro must be text"),
                 ([{"path": good, "extra": "x"}], "clip 1 must be"), ([{"path": "rel.wav"}], "is relative")]
        for clips, why in cases:
            with self.subTest(why=why), self.assertRaisesRegex(ValueError, why):
                client._read_set(clips)
        self.assertEqual(client._read_set([{"path": good, "intro": "One."}])[0][1], "One.")

    def test_not_played_lines(self):
        self.assertEqual(client._not_played(3, 5), "clips 3 to 5 were not played")
        self.assertEqual(client._not_played(5, 5), "clip 5 was not played")
        self.assertEqual(client._not_played(6, 5), "no clip was left")

    def test_the_tool_doc_states_the_limits_in_force(self):
        doc = client.play_clips.__doc__
        self.assertIn(f"1 to {proto.MAX_SET_CLIPS} items", doc)
        self.assertIn(f"up to {proto.MAX_CLIP_SECONDS:g} s and {proto.MAX_CLIP_BYTES >> 20} MiB each", doc)
        self.assertIn("play_clips()", client.play_clip.__doc__)

    def test_voiced_only_with_an_intro(self):
        self.assertTrue(proto.is_voiced(proto.OP_PLAY_SET, {"intro": "One."}))
        self.assertFalse(proto.is_voiced(proto.OP_PLAY_SET, {"intro": None}))
        self.assertFalse(proto.is_voiced(proto.OP_PLAY_CLIP, {"intro": "One."}))
        self.assertTrue(proto.is_voiced(proto.OP_CONVERSE, {}))


if __name__ == "__main__":
    unittest.main()
