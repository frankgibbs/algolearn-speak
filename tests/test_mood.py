"""The input mood tag (docs/DESIGN_REMOTE_DAEMON.md 13.3): rules, baseline file, scoring span,
the [mood: ...] line in the daemon's replies, and a per-reply failure dropping the line."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))

import calibrate_mood  # noqa: E402
import speak_mood as mood  # noqa: E402
import speak_speakers as spk  # noqa: E402
import speak_telegram_daemon as d  # noqa: E402
from test_floor import FloorServiceCase  # noqa: E402
from test_hold import HEARD, MOOD_LINE, MOOD_MEDIAN, temp_clips  # noqa: E402

SPREAD = 0.05


def raw_at(a: float, v: float, dom: float) -> dict[str, float]:
    """Raw model outputs whose z-scores against the test baseline are (a, v, dom)."""
    return {"arousal": MOOD_MEDIAN["arousal"] + a * SPREAD, "valence": MOOD_MEDIAN["valence"] + v * SPREAD,
            "dominance": MOOD_MEDIAN["dominance"] + dom * SPREAD}


def baseline() -> mood.Baseline:
    return mood.Baseline(dict(MOOD_MEDIAN), {k: SPREAD for k in mood.DIMENSIONS}, mood.BASELINE_MIN_CLIPS, "t")


class TestRules(unittest.TestCase):
    def test_first_match_wins(self):
        cases = {(1.2, -0.6, 0.0): "frustrated", (1.2, 1.1, 0.0): "excited", (0.0, 1.0, 0.0): "amused",
                 (-1.0, 0.0, -0.5): "tired", (-0.2, -1.0, 0.0): "sad", (-0.5, 0.0, 0.0): "calm",
                 (0.0, 0.0, 0.0): "neutral", (0.9, -0.9, 0.0): "neutral", (-1.2, 1.5, -1.0): "amused"}
        for (a, v, dom), label in cases.items():
            self.assertEqual(mood.label_of(a, v, dom), label, (a, v, dom))

    def test_the_line_shows_arousal_and_valence(self):
        m = baseline().mood(raw_at(1.24, -0.66, 0.3))
        self.assertEqual(m.line(), "[mood: frustrated (arousal +1.2, valence -0.7)]")
        self.assertEqual(m.fields(), {"mood": "frustrated", "arousal": 1.24, "valence": -0.66, "dominance": 0.3})
        self.assertEqual(mood.Mood(mood.TOO_SHORT).line(), "[mood: too short]")
        self.assertEqual(mood.Mood(mood.TOO_SHORT).fields(),
                         {"mood": "too short", "arousal": None, "valence": None, "dominance": None})


class TestBaselineFile(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)
        self.path = os.path.join(self.dir, "mood_baseline.json")

    def write(self, data) -> None:
        with open(self.path, "w") as f:
            json.dump(data, f)

    def test_save_then_load(self):
        baseline().save(self.path)
        self.assertEqual(mood.Baseline.load(self.path), baseline())

    def test_save_refuses_an_existing_file(self):
        baseline().save(self.path)
        with self.assertRaises(FileExistsError):
            baseline().save(self.path)

    def test_a_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            mood.Baseline.load(self.path)

    def test_load_refuses_bad_files(self):
        good = baseline().to_json()
        bad = [({**good, "version": 2}, "version"), ({**good, "revision": "abc"}, "calibrate_mood"),
               ({**good, "valence": {"median": 0.5, "spread": 0.0001}}, "under"),
               ({**good, "arousal": {"median": "x", "spread": 0.1}}, "finite"),
               ({k: v for k, v in good.items() if k != "dominance"}, "no dominance"),
               ({**good, "clips": 5}, "at least"), ({k: v for k, v in good.items() if k != "made_at"}, "made_at")]
        for data, msg in bad:
            self.write(data)
            with self.assertRaisesRegex(ValueError, msg):
                mood.Baseline.load(self.path)

    def test_from_scores_needs_enough_clips_and_spread(self):
        with self.assertRaisesRegex(ValueError, "at least"):
            mood.Baseline.from_scores([raw_at(0, 0, 0)] * 5, "t")
        with self.assertRaisesRegex(ValueError, "spread"):
            mood.Baseline.from_scores([raw_at(0, 0, 0)] * mood.BASELINE_MIN_CLIPS, "t")

    def test_from_scores_is_median_and_scaled_mad(self):
        scores = [{"arousal": x, "valence": 2 * x, "dominance": 3 * x} for x in np.linspace(0.0, 1.0, 21)]
        b = mood.Baseline.from_scores(scores, "t")
        self.assertAlmostEqual(b.median["arousal"], 0.5)
        self.assertAlmostEqual(b.spread["arousal"], mood.MAD_SCALE * 0.25)
        self.assertAlmostEqual(b.spread["dominance"], mood.MAD_SCALE * 0.75)


class TestSpanAndWindows(unittest.TestCase):
    def test_the_span_is_the_clips_span(self):
        audio = np.arange(5 * mood.RATE, dtype=np.float32)
        segs = [spk.Segment(0.2, 1.5, "one"), spk.Segment(2.0, 3.0, " "), spk.Segment(3.0, 4.0, "two")]
        span, speech = mood.speech_span(audio, segs, 0.5)
        self.assertEqual(span[0], 0.5 * mood.RATE)
        self.assertEqual(len(span), int(3.5 * mood.RATE))
        self.assertAlmostEqual(speech, 2.0)

    def test_no_words_is_no_span(self):
        span, speech = mood.speech_span(np.zeros(mood.RATE, np.float32), [spk.Segment(0, 1, "")], 0.0)
        self.assertEqual((len(span), speech), (0, 0.0))

    def test_windows_are_equal_and_at_most_ten_seconds(self):
        self.assertEqual(mood.windows(np.zeros(3 * mood.RATE)).shape, (1, 3 * mood.RATE))
        w = mood.windows(np.zeros(25 * mood.RATE + 7))
        self.assertEqual(w.shape[0], 3)
        self.assertLessEqual(w.shape[1], mood.WINDOW_SECONDS * mood.RATE)

    def test_under_a_second_of_speech_is_too_short_and_not_scored(self):
        score = mock.Mock()
        m = mood.read_mood(np.zeros(2 * mood.RATE, np.float32), [spk.Segment(0.5, 1.3, "hi")], 0.0, score, baseline())
        self.assertEqual(m.label, mood.TOO_SHORT)
        score.assert_not_called()

    def test_a_reply_is_scored_against_the_baseline(self):
        m = mood.read_mood(np.zeros(3 * mood.RATE, np.float32), [spk.Segment(0.0, 2.5, "hello")], 0.0,
                           lambda span: raw_at(0, 1.5, 0), baseline())
        self.assertEqual(m.label, "amused")


class TestWithMood(unittest.TestCase):
    def test_the_line_goes_under_the_speaker_line(self):
        m = mood.Mood(mood.TOO_SHORT)
        self.assertEqual(mood.with_mood("[speaker: Frank]\nhi", m), "[speaker: Frank]\n[mood: too short]\nhi")
        self.assertEqual(mood.with_mood("[speaker: mixed]\nFrank: a\nnot Frank: b", m),
                         "[speaker: mixed]\n[mood: too short]\nFrank: a\nnot Frank: b")
        self.assertEqual(mood.with_mood("[speaker: Frank]", m), "[speaker: Frank]\n[mood: too short]")

    def test_no_speaker_line_raises(self):
        with self.assertRaises(ValueError):
            mood.with_mood("hi", mood.Mood(mood.TOO_SHORT))


class TestCalibrate(unittest.TestCase):
    def test_shares_and_over_share(self):
        rng = np.random.default_rng(0)
        scores = [raw_at(*rng.normal(0, 1, 3)) for _ in range(40)]
        clips = [(f"c{i}.wav", None, None) for i in range(len(scores))]
        with mock.patch.object(mood, "speech_span", return_value=(None, 2.0)):
            it = iter(scores)
            b, got, shares = calibrate_mood.calibrate(clips, lambda span: next(it), "t")
        self.assertEqual(len(got), len(scores))
        self.assertAlmostEqual(sum(shares.values()), 1.0)
        self.assertEqual(set(shares), set(mood.LABELS))
        self.assertEqual(calibrate_mood.over_share({"amused": 0.3, "neutral": 0.6, "calm": 0.5}), ["amused"])


class TestDaemonMood(FloorServiceCase):
    def test_the_reply_carries_the_mood_line_and_the_events_the_fields(self):
        self.svc.clips = temp_clips()
        self.assertEqual(self.svc.listen(self.req(), 120, 2.0, 45)["text"], HEARD)
        self.assertIn(MOOD_LINE, HEARD)
        (fields,) = [f for e, f in self.link.events if e == spk.LABEL_EVENT]
        self.assertEqual({k: fields[k] for k in ("mood", "arousal", "valence", "dominance")},
                         {"mood": "neutral", "arousal": 0.0, "valence": 0.0, "dominance": 0.0})
        self.assertIsInstance(fields["mood_ms"], float)
        (clip,) = [f for e, f in self.link.events if e == spk.CLIP_EVENT]
        with open(os.path.join(self.svc.clips.directory, clip["clip"] + ".json")) as f:
            sidecar = json.load(f)
        self.assertEqual(sidecar["mood"], "neutral")
        self.assertEqual(sidecar["valence"], 0.0)

    def test_a_scoring_failure_drops_only_the_line(self):
        self.engines.mood_scores = mock.Mock(side_effect=RuntimeError("CUDA error"))
        with self.assertLogs("speak.daemon", "WARNING"):
            text = self.svc.listen(self.req(), 120, 2.0, 45)["text"]
        self.assertEqual(text, HEARD.replace(MOOD_LINE + "\n", ""))
        self.assertEqual([f["error"] for e, f in self.link.events if e == mood.MOOD_FAILED_EVENT],
                         ["RuntimeError: CUDA error"])
        (fields,) = [f for e, f in self.link.events if e == spk.LABEL_EVENT]
        self.assertIsNone(fields["mood"])

    def test_the_baseline_file_is_required(self):
        self.assertIn("SPEAK_MOOD_BASELINE_FILE", d.REQUIRED_SPEAK_ENV)


if __name__ == "__main__":
    unittest.main()
