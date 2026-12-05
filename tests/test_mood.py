"""The input mood tag (docs/DESIGN_REMOTE_DAEMON.md 13.3): rules, baseline file, scoring span,
the [mood: ...] line in the daemon's replies, and a per-reply failure dropping the line."""

from __future__ import annotations

import collections
import datetime
import json
import os
import shutil
import sys
import tempfile
import unittest
import zoneinfo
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
from test_hold import HEARD, MOOD_LINE, MOOD_MEDIAN, MOOD_THRESHOLDS, temp_clips  # noqa: E402

SPREAD = 0.05


def raw_at(a: float, v: float, dom: float) -> dict[str, float]:
    """Raw model outputs whose z-scores against the test baseline are (a, v, dom)."""
    return {"arousal": MOOD_MEDIAN["arousal"] + a * SPREAD, "valence": MOOD_MEDIAN["valence"] + v * SPREAD,
            "dominance": MOOD_MEDIAN["dominance"] + dom * SPREAD}


def baseline() -> mood.Baseline:
    return mood.Baseline(dict(MOOD_MEDIAN), {k: SPREAD for k in mood.DIMENSIONS}, dict(MOOD_THRESHOLDS),
                         mood.BASELINE_MIN_TURNS, 0, "t")


def correction(at: str, allowed=("calm", "neutral")) -> mood.Correction:
    return mood.Correction(at, frozenset(allowed), "not tired")


class TestRules(unittest.TestCase):
    T = MOOD_THRESHOLDS   # a_hi 1, a_lo -0.5, a_tired -1, v_hi 1, v_lo -1

    def test_first_match_wins(self):
        cases = {(1.2, 1.1): "excited", (1.2, -1.1): "angry", (1.2, -0.6): "frustrated", (0.0, 1.0): "amused",
                 (-1.0, -1.0): "tired", (-1.2, 0.0): "calm", (-0.5, 0.0): "calm", (-0.2, -1.0): "sad",
                 (0.0, 0.0): "neutral", (0.9, -0.9): "neutral", (-1.2, 1.5): "amused"}
        for (a, v), label in cases.items():
            self.assertEqual(mood.label_of(a, v, self.T), label, (a, v))

    def test_high_arousal_never_reads_neutral(self):
        # 2026-12-02: arousal +3.7, valence +0.3 (acted anger) read neutral under the release 1 rules.
        for v in np.linspace(-4, 4, 81):
            for a in (1.0, 3.7, 9.0):
                self.assertIn(mood.label_of(a, float(v), self.T), ("excited", "angry", "frustrated"), (a, v))

    def test_low_arousal_alone_is_calm_not_tired(self):
        # A quiet, thinking voice: low arousal with ordinary valence is calm, however low the arousal.
        self.assertEqual(mood.label_of(-6.0, 0.0, self.T), "calm")
        self.assertEqual(mood.label_of(-6.0, -1.5, self.T), "tired")

    def test_every_label_is_reachable(self):
        got = {mood.label_of(a, v, self.T) for a in np.linspace(-3, 3, 25) for v in np.linspace(-3, 3, 25)}
        self.assertEqual(got, set(mood.LABELS))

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
        bad = [({**good, "version": 1}, "version"), ({**good, "revision": "abc"}, "calibrate_mood"),
               ({**good, "valence": {"median": 0.5, "spread": 0.0001}}, "under"),
               ({**good, "arousal": {"median": "x", "spread": 0.1}}, "finite"),
               ({k: v for k, v in good.items() if k != "dominance"}, "no dominance"),
               ({**good, "turns": 5}, "at least"), ({**good, "corrections": 99}, "corrections"),
               ({k: v for k, v in good.items() if k != "made_at"}, "made_at"),
               ({k: v for k, v in good.items() if k != "thresholds"}, "thresholds"),
               ({**good, "thresholds": {**MOOD_THRESHOLDS, "a_hi": float("inf")}}, "finite"),
               ({**good, "thresholds": {**MOOD_THRESHOLDS, "a_tired": 0.0}}, "order"),
               ({**good, "thresholds": {**MOOD_THRESHOLDS, "extra": 1.0}}, "exactly")]
        for data, msg in bad:
            self.write(data)
            with self.assertRaisesRegex(ValueError, msg):
                mood.Baseline.load(self.path)


class TestRecalibrate(unittest.TestCase):
    def turns(self, n=200, seed=0):
        rng = np.random.default_rng(seed)
        return [raw_at(*rng.normal(0, 1, 3)) for _ in range(n)]

    def test_needs_enough_turns_and_spread(self):
        with self.assertRaisesRegex(ValueError, "at least"):
            mood.recalibrate([raw_at(0, 0, 0)] * 5, [], "t")
        with self.assertRaisesRegex(ValueError, "spread"):
            mood.recalibrate([raw_at(0, 0, 0)] * mood.BASELINE_MIN_TURNS, [], "t")

    def test_median_spread_and_quantile_thresholds(self):
        scores = [{"arousal": x, "valence": 2 * x, "dominance": 3 * x} for x in np.linspace(0.0, 1.0, 21)]
        b, moves = mood.recalibrate(scores, [], "t")
        self.assertAlmostEqual(b.median["arousal"], 0.5)
        self.assertAlmostEqual(b.spread["arousal"], mood.MAD_SCALE * 0.25)
        self.assertAlmostEqual(b.spread["dominance"], mood.MAD_SCALE * 0.75)
        za = [(s["arousal"] - 0.5) / b.spread["arousal"] for s in scores]
        self.assertAlmostEqual(b.thresholds["a_hi"], float(np.quantile(za, 1 - mood.TAIL)))
        self.assertAlmostEqual(b.thresholds["a_tired"], float(np.quantile(za, mood.TIRED_TAIL)))
        self.assertEqual((moves, b.turns, b.corrections), ([], 21, 0))

    def test_corrected_turns_read_as_he_said(self):
        turns = self.turns()
        b0, _ = mood.recalibrate(turns, [], "t")
        quiet = [t for t in turns if b0.mood(t).label in ("tired", "sad", "frustrated", "angry")][:6]
        self.assertTrue(quiet)
        corrected = [(t, correction(f"t{i}")) for i, t in enumerate(quiet)]
        b, moves = mood.recalibrate(turns, corrected, "t")
        self.assertTrue(moves)
        for t, _c in corrected:
            self.assertIn(b.mood(t).label, ("calm", "neutral"))
        self.assertEqual(b.corrections, len(corrected))
        mood.check_thresholds(b.thresholds, "t")

    def test_a_correction_only_shrinks_labels(self):
        turns = self.turns()
        b0, _ = mood.recalibrate(turns, [], "t")
        (tired,) = [t for t in turns if b0.mood(t).label == "tired"][:1]
        b, moves = mood.recalibrate(turns, [(tired, correction("x"))], "t")
        self.assertEqual([m["moved"] for m in moves], ["a_tired"])
        self.assertLess(b.thresholds["a_tired"], b0.thresholds["a_tired"])
        self.assertEqual({k: v for k, v in b.thresholds.items() if k != "a_tired"},
                         {k: v for k, v in b0.thresholds.items() if k != "a_tired"})

    def test_angry_ruled_out_but_frustrated_allowed_moves_valence_not_a_hi(self):
        turns = self.turns()
        b0, _ = mood.recalibrate(turns, [], "t")
        (angry,) = [t for t in turns if b0.mood(t).label == "angry"][:1]
        b, moves = mood.recalibrate(turns, [(angry, correction("x", ("frustrated", "neutral")))], "t")
        self.assertEqual([m["moved"] for m in moves], ["v_lo"])
        self.assertEqual(b.mood(angry).label, "frustrated")
        self.assertEqual(b.thresholds["a_hi"], b0.thresholds["a_hi"])

    def test_excited_ruled_out_but_frustrated_allowed_moves_v_hi(self):
        turns = self.turns()
        b0, _ = mood.recalibrate(turns, [], "t")
        (excited,) = [t for t in turns if b0.mood(t).label == "excited"][:1]
        b, moves = mood.recalibrate(turns, [(excited, correction("x", ("frustrated", "neutral")))], "t")
        self.assertEqual([m["moved"] for m in moves], ["v_hi"])
        self.assertEqual(b.mood(excited).label, "frustrated")

    def test_a_correction_without_neutral_or_with_an_unknown_label_is_refused(self):
        turns = self.turns()
        for allowed in (("calm",), ("neutral", "grumpy")):
            with self.assertRaisesRegex(ValueError, "must be labels"):
                mood.recalibrate(turns, [(turns[0], correction("x", allowed))], "t")

    def test_tied_scores_give_a_clear_starting_quantile_error(self):
        # 46% tied at the median: the spread is fine but the 85th percentile is the median.
        turns = [raw_at(-1, -1, -1)] * 40 + [raw_at(0, 0, 0)] * 46 + [raw_at(1, 1, 1)] * 14
        with self.assertRaisesRegex(ValueError, "starting quantiles"):
            mood.recalibrate(turns, [], "t")

    def test_the_seed_and_corrections_give_the_installed_thresholds(self):
        # data/mood: the 2026-12-02 tutoring call's 21 corrected turns all read calm or neutral.
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "mood")
        turns, corrected = calibrate_mood.frank_turns([os.path.join(root, "turns_seed.jsonl")],
                                                      mood.read_corrections(os.path.join(root, "corrections.json")))
        b, _moves = mood.recalibrate(turns, corrected, "t")
        self.assertEqual((len(turns), len(corrected)), (75, 21))
        self.assertEqual({b.mood(t).label for t, _c in corrected} - {"calm", "neutral"}, set())
        corrected_labels = collections.Counter(b.mood(t).label for t, _c in corrected)
        self.assertEqual(dict(corrected_labels), {"calm": 10, "neutral": 11})
        acted = {"arousal": 0.7357, "valence": 0.5253, "dominance": 0.7246}   # 18:59:35, the acted anger
        self.assertEqual(b.mood(acted).label, "frustrated")
        # The recalibration record in docs/DESIGN_REMOTE_DAEMON.md 13.6.
        self.assertEqual({k: round(v, 2) for k, v in b.thresholds.items()},
                         {"a_hi": 1.42, "a_lo": -1.71, "a_tired": -2.45, "v_hi": 1.04, "v_lo": -1.78})
        self.assertEqual({k: round(v, 4) for k, v in b.median.items()},
                         {"arousal": 0.5317, "valence": 0.5067, "dominance": 0.5548})
        self.assertEqual({k: round(v, 4) for k, v in b.spread.items()},
                         {"arousal": 0.0681, "valence": 0.0938, "dominance": 0.0504})
        shares = {k: v for k, v in calibrate_mood.shares(b, turns).items() if v}
        self.assertEqual(shares, {"neutral": 0.6, "calm": 0.16, "amused": 0.147, "frustrated": 0.053,
                                  "sad": 0.027, "excited": 0.013})


class TestCorrectionsAndTurnLog(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)

    def write(self, name, data) -> str:
        path = os.path.join(self.dir, name)
        with open(path, "w") as f:
            f.write(data if isinstance(data, str) else json.dumps(data))
        return path

    def test_corrections_are_checked(self):
        ok = {"at": "a", "allowed": ["calm", "neutral"], "said": "x"}
        self.assertEqual(mood.read_corrections(self.write("c.json", [ok])),
                         [mood.Correction("a", frozenset({"calm", "neutral"}), "x")])
        for data, msg in [({}, "list"), ([ok, ok], "repeated"), ([{**ok, "allowed": ["calm"]}], "neutral"),
                          ([{**ok, "allowed": ["neutral", "grumpy"]}], "labels"), ([{"at": "a"}], "exactly"),
                          ([{**ok, "said": ""}], "said")]:
            with self.assertRaisesRegex(ValueError, msg):
                mood.read_corrections(self.write("c.json", data))

    def test_the_log_appends_raw_scores_and_reads_back(self):
        path = os.path.join(self.dir, "turns.jsonl")
        log = mood.TurnLog.open(path, zoneinfo.ZoneInfo("America/Los_Angeles"))
        m = baseline().mood(raw_at(-2, 0, -2))
        line = log.record("c:1", spk.OWNER, m, baseline())
        log.record("c:1", "not Frank", baseline().mood(raw_at(0, 0, 0)), baseline())
        (first, second) = mood.read_turns(path)
        self.assertEqual(first, line)
        self.assertEqual((first["speaker"], first["mood"], first["baseline"]), (spk.OWNER, "calm", "t"))
        self.assertAlmostEqual(first["arousal"], MOOD_MEDIAN["arousal"] - 2 * SPREAD)
        self.assertEqual(second["speaker"], "not Frank")
        with self.assertRaisesRegex(ValueError, "no scores"):
            log.record("c:1", spk.OWNER, mood.Mood(mood.TOO_SHORT), baseline())

    def test_a_bad_line_stops_the_read(self):
        path = self.write("t.jsonl", '{"at": "a", "speaker": "Frank", "arousal": 0.5, "valence": 0.5}\n')
        with self.assertRaisesRegex(ValueError, "finite"):
            mood.read_turns(path)

    def test_a_torn_last_line_is_named(self):
        line = json.dumps({"at": "a", "speaker": spk.OWNER, **raw_at(0, 0, 0)})
        path = self.write("t.jsonl", line + "\n" + line[:30])
        with self.assertRaisesRegex(ValueError, "t.jsonl:2: the last line has no newline"):
            mood.read_turns(path)

    def test_a_turn_twice_or_an_unmatched_correction_stops_the_baseline(self):
        line = json.dumps({"at": "a", "speaker": spk.OWNER, **raw_at(0, 0, 0)}) + "\n"
        one, two = self.write("1.jsonl", line), self.write("2.jsonl", line)
        with self.assertRaisesRegex(ValueError, "in .*1.jsonl and again in .*2.jsonl"):
            calibrate_mood.frank_turns([one, two], [])
        both = self.write("3.jsonl", line + line)
        with self.assertRaisesRegex(ValueError, "in .*3.jsonl and again in .*3.jsonl"):
            calibrate_mood.frank_turns([both], [])
        with self.assertRaisesRegex(ValueError, "match no turn"):
            calibrate_mood.frank_turns([one], [correction("b")])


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
    def test_seed_scores_only_clips_before_the_cutoff_and_marks_unscored(self):
        clips = {"a.wav": {"at": "2026-12-02T10:00:00-08:00", "call": "c", "label": spk.OWNER},
                 "b.wav": {"at": "2026-12-02T21:00:00-08:00", "call": "c", "label": spk.OWNER, "mood": "calm"}}
        span = np.zeros(3 * mood.RATE, np.float32)
        with mock.patch.object(calibrate_mood.glob, "glob", return_value=sorted(clips)), \
                mock.patch.object(calibrate_mood.spk, "read_clip", side_effect=lambda w: (None, None, clips[w])), \
                mock.patch.object(calibrate_mood.mood, "speech_span", return_value=(span, 3.0)):
            turns, later = calibrate_mood.seed_turns(
                "d", lambda s: raw_at(0, 0, 0), datetime.datetime.fromisoformat("2026-12-02T20:00:00-08:00"))
        self.assertEqual(later, 1)
        (turn,) = turns
        self.assertEqual((turn["at"], turn["mood"]), ("2026-12-02T10:00:00-08:00", calibrate_mood.SEED_UNSCORED))

    def test_shares_cover_every_label(self):
        rng = np.random.default_rng(0)
        turns = [raw_at(*rng.normal(0, 1, 3)) for _ in range(40)]
        b, _ = mood.recalibrate(turns, [], "t")
        shares = calibrate_mood.shares(b, turns)
        self.assertAlmostEqual(sum(shares.values()), 1.0, places=2)
        self.assertEqual(set(shares), set(mood.LABELS))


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

    def test_a_scored_reply_goes_to_the_turn_log(self):
        self.svc.listen(self.req(), 120, 2.0, 45)
        (turn,) = mood.read_turns(self.svc.mood.turns.path)
        self.assertEqual((turn["speaker"], turn["mood"], turn["baseline"]), (spk.OWNER, "neutral", "test"))
        self.assertEqual({k: turn[k] for k in mood.DIMENSIONS}, MOOD_MEDIAN)

    def test_a_turn_log_failure_keeps_the_line(self):
        self.svc.mood.turns.path = os.path.join(self.svc.mood.turns.path, "no-such-dir", "x.jsonl")
        with self.assertLogs("speak.daemon", "ERROR"):
            self.assertEqual(self.svc.listen(self.req(), 120, 2.0, 45)["text"], HEARD)
        (failed,) = [f for e, f in self.link.events if e == mood.MOOD_TURN_FAILED_EVENT]
        self.assertIn("Error", failed["error"])

    def test_the_baseline_and_turn_files_are_required(self):
        self.assertIn("SPEAK_MOOD_BASELINE_FILE", d.REQUIRED_SPEAK_ENV)
        self.assertIn("SPEAK_MOOD_TURNS_FILE", d.REQUIRED_SPEAK_ENV)

    def test_each_reply_releases_the_gpu_cache(self):
        self.svc.listen(self.req(), 120, 2.0, 45)
        self.svc.listen(self.req(), 120, 2.0, 45)
        self.assertEqual(self.engines.released, 2)

    def test_a_failed_label_still_releases_the_gpu_cache(self):
        with mock.patch.object(spk, "label_transcript", side_effect=RuntimeError("CUDA error")):
            with self.assertRaises(RuntimeError):
                self.svc.listen(self.req(), 120, 2.0, 45)
        self.assertEqual(self.engines.released, 1)


class TestReleaseReplyMemory(unittest.TestCase):
    """speak_engines.Engines.release_reply_memory: empty_cache after each reply (DECISION (Frank, 2026-12-05))."""

    def test_it_logs_the_peak_then_empties_the_cache_and_resets_the_peak(self):
        import torch
        import speak_engines as eng
        calls = []
        with mock.patch.object(torch.cuda, "max_memory_reserved", side_effect=lambda i: calls.append("peak") or 2**30), \
                mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: calls.append("empty")), \
                mock.patch.object(torch.cuda, "reset_peak_memory_stats", side_effect=lambda i: calls.append("reset")), \
                mock.patch.object(torch.cuda, "memory_allocated", return_value=0), \
                mock.patch.object(torch.cuda, "memory_reserved", return_value=0), \
                self.assertLogs("speak.engines", "INFO") as logs:
            eng.Engines.__new__(eng.Engines).release_reply_memory("reply")
        self.assertEqual(calls, ["peak", "empty", "reset"])
        self.assertIn("since the last release 1024 MiB", logs.output[0])


class _CountingModel:
    """Stands in for the mood model: records each pass's batch size; the outputs are each window's
    first normalized sample (and 2x, 3x), which differ from window to window."""

    def __init__(self, torch) -> None:
        self.torch = torch
        self.passes: list[int] = []

    def __call__(self, x):
        self.passes.append(x.shape[0])
        f = x[:, :1]
        return self.torch.cat([f, 2 * f, 3 * f], dim=1)


def _speech(seconds: float, seed: int) -> np.ndarray:
    """Synthetic speech-like audio: noise and a few tones under a slow, changing envelope, so the
    windows differ from one another."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * mood.RATE)) / mood.RATE
    env = 0.3 + 0.7 * np.abs(np.sin(2 * np.pi * 0.13 * t)) * (1 + 0.5 * np.sin(2 * np.pi * 0.011 * t))
    tones = sum(np.sin(2 * np.pi * f * t + p) for f, p in ((140, 0.0), (310, 1.1), (720, 2.3)))
    return (0.05 * env * (tones / 3 + 0.5 * rng.standard_normal(len(t)))).astype(np.float32)


def _bare_model(model) -> mood.MoodModel:
    import torch
    from transformers import Wav2Vec2FeatureExtractor
    m = mood.MoodModel.__new__(mood.MoodModel)
    m.device, m._torch, m._lock, m._model = "cpu", torch, __import__("threading").Lock(), model
    m._extractor = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=mood.RATE, padding_value=0.0,
                                            do_normalize=True, return_attention_mask=False)
    return m


class TestBlockedScoring(unittest.TestCase):
    """MoodModel.score runs the windows BLOCK_WINDOWS (30 s) at a time, the blocks in turn."""

    def test_blocks_are_at_most_thirty_seconds_and_cover_every_window(self):
        import torch
        self.assertEqual(mood.BLOCK_WINDOWS, 3)
        for seconds, passes in ((5, [1]), (30, [3]), (34, [3, 1]), (74, [3, 3, 2]), (100, [3, 3, 3, 1])):
            model = _CountingModel(torch)
            out = _bare_model(model).score(_speech(seconds, 1))
            self.assertEqual(model.passes, passes, seconds)
            self.assertEqual(set(out), set(mood.MODEL_OUTPUTS))

    def test_the_mean_is_over_windows_not_blocks(self):
        # 34 s is 4 windows in blocks of 3 and 1: the mean must weight the 4 windows equally.
        import torch
        audio = _speech(34, 2)
        m = _bare_model(_CountingModel(torch))
        batch = mood.windows(audio)
        normed = m._extractor(list(batch), sampling_rate=mood.RATE, return_tensors="pt")["input_values"]
        first = normed[:, 0]
        expected = float(first.mean())
        block_means = float(torch.stack([first[:3].mean(), first[3:].mean()]).mean())
        self.assertGreater(abs(expected - block_means), 1e-3)   # the test can tell the two apart
        self.assertAlmostEqual(m.score(audio)["arousal"], expected, places=6)


def _model_cached() -> bool:
    from huggingface_hub import try_to_load_from_cache
    return isinstance(try_to_load_from_cache(mood.MOOD_MODEL, "config.json", revision=mood.MOOD_REVISION), str)


@unittest.skipUnless(_model_cached(), f"{mood.MOOD_MODEL}@{mood.MOOD_REVISION[:8]} is not in the local HF cache")
class TestBlockedMatchesBatched(unittest.TestCase):
    """The real model on CPU: the blocked scores equal the old one-batch scores within 1e-5 on long
    replies (DECISION (Frank, 2026-12-05): keep the averaging, change only the memory)."""

    @classmethod
    def setUpClass(cls):
        # Offline: huggingface_hub reads HF_HUB_OFFLINE at import, so its constant is patched.
        with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            cls.model = mood.MoodModel("cpu")

    def batched(self, audio: np.ndarray) -> dict[str, float]:
        """The pre-2026-12-05 score(): every window in one forward pass, the outputs averaged."""
        m = self.model
        inputs = m._extractor(list(mood.windows(audio)), sampling_rate=mood.RATE, return_tensors="pt")
        with m._torch.inference_mode():
            out = m._model(inputs["input_values"]).mean(dim=0)
        return dict(zip(mood.MODEL_OUTPUTS, (float(x) for x in out.numpy().astype(np.float64))))

    def test_long_replies_score_the_same(self):
        for seconds in (34, 74, 100):
            audio = _speech(seconds, seconds)
            new, old = self.model.score(audio), self.batched(audio)
            for k in mood.MODEL_OUTPUTS:
                self.assertAlmostEqual(new[k], old[k], delta=1e-5, msg=f"{seconds}s {k}: {new[k]} vs {old[k]}")


if __name__ == "__main__":
    unittest.main()
