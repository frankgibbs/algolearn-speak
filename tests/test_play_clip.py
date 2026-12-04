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


class TestPlayClipClient(unittest.TestCase):
    def test_read_clip_refuses_a_missing_empty_or_oversized_file(self):
        with self.assertRaisesRegex(ValueError, "is not a file on this computer"):
            client._read_clip("/nonexistent/clip.wav")
        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            with self.assertRaisesRegex(ValueError, "is empty"):
                client._read_clip(f.name)
            f.write(b"x")
            f.flush()
            with mock.patch.object(proto, "MAX_CLIP_BYTES", 0), self.assertRaisesRegex(ValueError, "over the 0-byte limit"):
                client._read_clip(f.name)
        with self.assertRaisesRegex(ValueError, "is relative"):
            client._read_clip("clips/F-neutral_07.wav")

    def test_result_lines(self):
        played = {"ok": True, "clip_seconds": 5.92, "played_seconds": 5.92, "interrupted": False, "text": "nice"}
        self.assertEqual(client._play_clip_result(played), f"[played the 5.9s clip]\nnice{proto.AUDIO_NOTE}")
        cut = {"ok": True, "clip_seconds": 5.92, "played_seconds": 2.0, "interrupted": True, "text": "stop"}
        self.assertEqual(client._play_clip_result(cut),
                         f"[interrupted by the owner after 2.0s of the 5.9s clip; he has the turn]\nstop{proto.AUDIO_NOTE}")
        silent = {k: v for k, v in cut.items() if k != "text"}
        self.assertIn("he said nothing after interrupting", client._play_clip_result(silent))

    def test_the_tool_doc_states_the_limits_in_force(self):
        doc = client.play_clip.__doc__
        self.assertIn(f"up to {proto.MAX_CLIP_SECONDS:g} s and {proto.MAX_CLIP_BYTES >> 20} MiB", doc)
        self.assertIn(f"{d.CLIP_MIN_RATE // 1000} to {d.CLIP_MAX_RATE // 1000} kHz", doc)


if __name__ == "__main__":
    unittest.main()
