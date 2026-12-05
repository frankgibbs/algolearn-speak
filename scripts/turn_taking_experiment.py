"""Offline experiment for docs/DESIGN_TURN_TAKING.md: Smart Turn v3 end of turn, and what kept
audio and call events say about barge-in. Runs on a workstation in the repo's .venv, on the CPU,
never in the container.

Inputs (all copied read-only off patrick; none of them go into git, `replies/` is ignored):
  REPLIES_DIR   reply clips (design 12.8), `docker cp speak-telegram:/var/lib/speak/replies`
  MODEL         smart-turn-v3.2-cpu.onnx from huggingface.co/pipecat-ai/smart-turn-v3
  VOICEPRINT    `docker cp speak-telegram:/var/lib/speak/voiceprint.json`
  EVENTS        the daemon's `call-event` log lines from Loki, one JSON [ts, line] per row

Parts:
  1. End of turn. Each clip is replayed through the daemon's VAD exactly as _capture runs it
     (speak_telegram.silero_vad_factory's settings: Silero VADIterator, threshold 0.5,
     min_silence 2.0 s, 32 ms blocks), after 0.5 s of the clip's own noise floor (the pre-roll)
     and followed by 2.5 s of it (a clip ends at Whisper's last word: the 2 s of silence that
     ended the real capture is not kept). Whenever the VAD's current silence (_SileroVad.silence)
     first reaches a beat, Smart Turn scores the capture so far (its last 8 s). A silence that
     speech resumes after is a mid-reply pause: a score at or over the threshold there is a false
     end. The silence after the last word is the true end: a score at or over the threshold ends
     the turn at the beat instead of at 2.0 s.
  2. Speaker check on short snippets: Frank's speech and other voices cut into windows of each
     length in SNIPPET_SECONDS, scored with the production embedder (CPU) against every print.
  3. Barge-in: the watch_candidate events (VAD utterances heard while the daemon spoke) and the
     playback they came during, from the call events.
  4. Cost: Smart Turn's load memory and per-call latency on this CPU, one thread.
  --part cost | end_of_turn | watch runs one part alone (all: 1-3).

    .venv/bin/python scripts/turn_taking_experiment.py REPLIES_DIR MODEL VOICEPRINT EVENTS OUT_DIR
"""

from __future__ import annotations

import argparse
import ast
import collections
import glob
import json
import math
import os
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import speak_speakers as spk  # noqa: E402

RATE = 16_000
BLOCK = 512                       # speak_telegram.VAD_BLOCK
SILENCE_SECONDS = 2.0             # SPEAK_LISTEN silence_seconds default: today's end of turn
PRE_ROLL_SECONDS = 0.5            # speak_telegram.PRE_ROLL_SECONDS
TAIL_SECONDS = 2.5                # past SILENCE_SECONDS, so the VAD's end event always fires
WINDOW_SECONDS = 8                # Smart Turn's input: the last 8 s, zero-padded at the front
BEATS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98)
SNIPPET_SECONDS = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
SNIPPETS_PER_CLIP = 3
OTHER_LABELS = ("not Frank",)
EXCLUDED_LABELS = ("not Frank", "mixed")


class SmartTurn:
    """pipecat-ai/smart-turn inference.py, with the session on one thread."""

    def __init__(self, path: str, threads: int = 1) -> None:
        import onnxruntime as ort
        from transformers import WhisperFeatureExtractor

        so = ort.SessionOptions()
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.inter_op_num_threads = 1
        so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
        self.features = WhisperFeatureExtractor(chunk_length=WINDOW_SECONDS)

    def __call__(self, audio: np.ndarray) -> float:
        n = WINDOW_SECONDS * RATE
        audio = audio[-n:] if len(audio) > n else np.pad(audio, (n - len(audio), 0))
        f = self.features(audio, sampling_rate=RATE, return_tensors="np", padding="max_length",
                          max_length=n, truncation=True, do_normalize=True)
        x = f.input_features.squeeze(0).astype(np.float32)[None]
        return float(self.session.run(None, {"input_features": x})[0][0].item())


NOISE_PROB = 0.1                  # a block Silero scores under this is the call's line noise


def call_noise(clips: list, vad_model) -> dict[str, np.ndarray]:
    """{call: its line noise}: every 32 ms block of the call's clips that Silero scores under
    NOISE_PROB, in order. The tail and pre-roll are cut from the clip's own call, so the VAD and
    Smart Turn hear that call's real background, not a synthetic one."""
    import torch

    bank = collections.defaultdict(list)
    for _name, audio, _segs, side in clips:
        vad_model.reset_states()
        for i in range(0, len(audio) - BLOCK + 1, BLOCK):
            block = audio[i:i + BLOCK]
            if vad_model(torch.from_numpy(block.copy()), RATE).item() < NOISE_PROB:
                bank[side["call"]].append(block)
    vad_model.reset_states()
    return {c: np.concatenate(b) for c, b in bank.items() if len(b) * BLOCK >= RATE // 2}


def noise(bank: np.ndarray | None, seconds: float, rng: np.random.Generator) -> np.ndarray:
    """`seconds` of `bank` from a random start, looped; digital silence when `bank` is None."""
    n = int(seconds * RATE)
    if bank is None:
        return np.zeros(n, dtype=np.float32)
    start = int(rng.integers(0, len(bank)))
    return np.resize(np.roll(bank, -start), n).astype(np.float32)


def replay(audio: np.ndarray, bank: np.ndarray | None, vad_model, turn: SmartTurn, rng: np.random.Generator) -> dict:
    """One clip through the VAD and Smart Turn (part 1). Returns the silences: each with where it
    began (s, from the clip's start), its length, whether it is the final one, and the score at
    each beat it reached."""
    from silero_vad import VADIterator
    import torch

    pre = noise(bank, PRE_ROLL_SECONDS, rng)
    stream = np.concatenate([pre, audio, noise(bank, TAIL_SECONDS, rng)])
    speech_end = len(pre) + len(audio)
    it = VADIterator(vad_model, threshold=0.5, sampling_rate=RATE,
                     min_silence_duration_ms=int(SILENCE_SECONDS * 1000), speech_pad_ms=300)
    silences, cur, ended_early, started = [], None, False, False
    for i in range(0, len(stream) - BLOCK + 1, BLOCK):
        event = it(torch.from_numpy(stream[i:i + BLOCK].copy()), return_seconds=False)
        fed = i + BLOCK
        if event and "start" in event:
            started = True
        q = (int(it.temp_end), int(it.current_sample - it.temp_end)) if it.triggered and it.temp_end else None
        if cur is not None and (q is None or q[0] != cur["start_sample"]):
            silences.append(cur)
            cur = None
        if q is not None:
            if cur is None:
                cur = {"start_sample": q[0], "scores": {}}
            cur["samples"] = q[1]
            for b in BEATS:
                if b not in cur["scores"] and q[1] >= b * RATE:
                    t0 = time.perf_counter()
                    cur["scores"][b] = turn(stream[:fed])
                    cur.setdefault("ms", []).append((time.perf_counter() - t0) * 1000)
        if event and "end" in event:
            if fed < speech_end:
                ended_early = True
            break
    if cur is not None:
        silences.append(cur)
    out = []
    for s in silences:
        final = s["start_sample"] >= speech_end - int(0.25 * RATE) or s is silences[-1]
        out.append({"start": round((s["start_sample"] - len(pre)) / RATE, 3), "seconds": round(s["samples"] / RATE, 3),
                    "final": final, "scores": {str(b): round(p, 5) for b, p in s["scores"].items()},
                    "ms": s.get("ms", [])})
    return {"silences": out, "split": ended_early, "speech_started": started}


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def end_of_turn(clips: list, model_path: str, tail: str, out: dict) -> dict:
    """Part 1. `tail` "call_noise": pre-roll and tail from the call's own noise (call_noise; a
    clip whose call has under 0.5 s of it is left out and counted); "zeros": digital silence."""
    from silero_vad import load_silero_vad

    vad_model = load_silero_vad()
    banks = call_noise(clips, vad_model) if tail == "call_noise" else {}
    turn = SmartTurn(model_path)
    rng = np.random.default_rng(20261205)
    rows, ms = [], []
    out["no_call_noise"] = 0
    for name, audio, segs, side in clips:
        if tail == "call_noise" and side["call"] not in banks:
            out["no_call_noise"] += 1
            continue
        r = replay(audio, banks.get(side["call"]), vad_model, turn, rng)
        for s in r["silences"]:
            ms.extend(s.pop("ms"))
        rows.append({"clip": name, "call": side["call"], "label": side["label"], "seconds": side["seconds"],
                     "split": r["split"], "speech_started": r["speech_started"], "silences": r["silences"]})
    out["replay_rows"] = rows
    out["inference_ms_in_replay"] = {"n": len(ms), "median": float(np.median(ms)), "p95": float(np.percentile(ms, 95))}
    return summarize(rows)


def summarize(rows: list) -> dict:
    # the true end is the first silence after the last word (a later one in the tail follows a
    # VAD blip on the line noise, which the real capture would have ended before)
    for r in rows:
        r["end"] = next((s for s in r["silences"] if s["final"]), None)
    usable = [r for r in rows if not r["split"] and r["speech_started"] and r["end"] is not None]
    res = {"clips": len(rows), "usable": len(usable),
           "dropped_split": sum(r["split"] for r in rows),
           "dropped_no_speech": sum(not r["speech_started"] for r in rows),
           "grid": []}
    for subset, pick in (("all", lambda r: True),
                         ("pause_ge_1s", lambda r: max([s["seconds"] for s in r["silences"] if not s["final"]] or [0]) >= 1.0)):
        rs = [r for r in usable if pick(r)]
        for b in BEATS:
            for th in THRESHOLDS:
                fe = pz = pf = 0
                waits = []
                for r in rs:
                    mids = [s for s in r["silences"] if not s["final"] and str(b) in s["scores"]]
                    pz += len(mids)
                    hits = [s for s in mids if s["scores"][str(b)] >= th]
                    pf += len(hits)
                    if hits:
                        fe += 1
                        continue
                    fin = r["end"]["scores"].get(str(b))
                    waits.append(b if fin is not None and fin >= th else SILENCE_SECONDS)
                n = len(rs)
                lo, hi = wilson(fe, n)
                early = sum(w < SILENCE_SECONDS for w in waits)
                res["grid"].append({"subset": subset, "beat": b, "threshold": th, "replies": n,
                                    "false_end_replies": fe, "false_end_rate": fe / n if n else float("nan"),
                                    "false_end_ci95": [lo, hi], "pauses_reaching_beat": pz,
                                    "false_end_pauses": pf,
                                    "true_end_early": early, "true_end_early_rate": early / len(waits) if waits else float("nan"),
                                    "mean_saved_s": float(np.mean([SILENCE_SECONDS - w for w in waits])) if waits else float("nan"),
                                    "median_wait_s": float(np.median(waits)) if waits else float("nan")})
        res[f"replies_{subset}"] = len(rs)
    fin = [r["end"]["scores"] for r in usable]
    res["true_end_score_quantiles"] = {str(b): [float(np.quantile([f[str(b)] for f in fin if str(b) in f], q))
                                                for q in (0.1, 0.25, 0.5, 0.75, 0.9)] for b in BEATS}
    mid = [s for r in usable for s in r["silences"] if not s["final"]]
    res["mid_pause_count"] = len(mid)
    res["mid_pause_seconds_quantiles"] = [float(np.quantile([s["seconds"] for s in mid], q)) for q in (0.5, 0.9, 0.99)] if mid else []
    longest = [max([s["seconds"] for s in r["silences"] if not s["final"]] or [0]) for r in usable]
    res["replies_with_pause_ge"] = {str(t): float(np.mean([x >= t for x in longest])) for t in (0.4, 0.6, 0.8, 1.0, 1.2, 1.5)}
    return res


def snippets(clips: list, voiceprint: str) -> dict:
    """Part 2: best score over the prints, per snippet length, Frank's clips and the other voices."""
    from speak_engines import SpeakerEmbedder

    with open(voiceprint, encoding="utf-8") as f:
        data, _ = spk.read_voiceprint(json.load(f))
    prints = [np.asarray(p["embedding"], dtype=np.float32) for p in data["prints"]]
    emb = SpeakerEmbedder("cpu")
    res = {}
    for group, pick in (("frank", lambda s: s["label"] == "Frank" and s["authenticated"]),
                        ("other", lambda s: s["label"] in OTHER_LABELS)):
        scores = collections.defaultdict(list)
        for _name, audio, segs, side in clips:
            if not pick(side):
                continue
            speech = spk._speech(audio, segs)
            for L in SNIPPET_SECONDS:
                n = int(L * RATE)
                for k in range(min(SNIPPETS_PER_CLIP, len(speech) // n)):
                    v = emb.embed(speech[k * n:(k + 1) * n])
                    scores[L].append(max(spk.cosine(v, p) for p in prints))
        res[group] = {str(L): {"n": len(s), "quantiles": [float(np.quantile(s, q)) for q in (0.01, 0.05, 0.1, 0.5, 0.9, 0.99)],
                               "share_ge_reject": float(np.mean(np.array(s) >= spk.REJECT)),
                               "share_ge": {str(t): float(np.mean(np.array(s) >= t)) for t in (0.7, 0.75, 0.8, 0.85, 0.9)}}
                      for L, s in scores.items() if s}
    return res


def watch_events(path: str) -> dict:
    """Part 3: VAD utterances heard during playback, per call, against the playback queued."""
    calls = collections.defaultdict(lambda: {"played_ms": 0, "utterances": []})
    for line in open(path, encoding="utf-8"):
        _ts, text = json.loads(line)
        try:
            d = ast.literal_eval(text.split("call-event ", 1)[1])
        except (ValueError, SyntaxError):
            continue            # a line with numpy reprs (opener stats): not one of the events used here
        c = d.get("call_id")
        if c is None:
            continue
        if d["event"] == "playback_queued":
            calls[c]["played_ms"] += d["audio_ms"]
        elif d["event"] == "watch_candidate" and d.get("mode") == "playing":
            calls[c]["utterances"].append(d)
    calls = {c: v for c, v in calls.items() if v["played_ms"] > 0}
    hours = sum(v["played_ms"] for v in calls.values()) / 3.6e6
    utt = [u for v in calls.values() for u in v["utterances"]]
    cover = [sum(u["length_ms"] for u in v["utterances"]) / v["played_ms"] for v in calls.values() if v["played_ms"] >= 60_000]
    res = {"calls": len(calls), "playback_hours": hours, "utterances": len(utt),
           "results": dict(collections.Counter(u.get("reason") or u["result"] for u in utt)),
           "length_ms_quantiles": [float(np.quantile([u["length_ms"] for u in utt], q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)],
           "calls_over_1min": len(cover),
           "speech_share_of_playback_quantiles": [float(np.quantile(cover, q)) for q in (0.1, 0.5, 0.75, 0.9, 1.0)],
           "calls_over_1min_with_no_utterance": sum(x == 0 for x in cover),
           "per_hour_by_min_length": {}}
    for L in (0.3, 0.5, 0.8, 1.0, 1.5, 2.0):
        # an utterance this long (VAD speech; length_ms excludes the 0.4 s end silence)
        res["per_hour_by_min_length"][str(L)] = sum(u["length_ms"] >= L * 1000 for u in utt) / hours
    # The barge-in rule of docs/DESIGN_TURN_TAKING.md: the watch's leading pause and at least L of
    # speech. What would have cut playback, per playback hour and per call (calls over 1 min).
    long_calls = [v for v in calls.values() if v["played_ms"] >= 60_000]
    res["barge_in_with_leading_pause"] = {}
    for L in (0.5, 0.8, 1.0, 1.5, 2.0):
        def cuts(us, L=L):
            return sum(u["length_ms"] >= L * 1000 and u["leading_silence_ms"] >= 800 for u in us)
        per_min = [cuts(v["utterances"]) / (v["played_ms"] / 60_000) for v in long_calls]
        res["barge_in_with_leading_pause"][str(L)] = {
            "per_playback_hour": cuts(utt) / hours,
            "per_playback_minute_by_call_quantiles_50_75_90_99": [float(np.quantile(per_min, q))
                                                                  for q in (0.5, 0.75, 0.9, 0.99)],
            "calls_with_none": sum(x == 0 for x in per_min) / len(per_min)}
    texts = [u["text"] for u in utt if "text" in u]
    res["transcribed_with_debug_on"] = len(texts)
    # The words themselves are not written: these results go into git (printed to stderr only).
    print("transcribed while debug on, most common:", collections.Counter(t.strip() for t in texts).most_common(8),
          file=sys.stderr)
    return res


def cost(model_path: str) -> dict:
    """Part 4, in this fresh process before anything else loads: RSS before and after the Smart
    Turn session and feature extractor, and 200 calls on 8 s of noise, one thread."""
    import onnxruntime  # noqa: F401  (imported first, so the delta is the session and model)
    import transformers  # noqa: F401

    def rss_mb() -> float:
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 1e6 if sys.platform == "darwin" else r / 1e3

    before = rss_mb()
    t0 = time.perf_counter()
    turn = SmartTurn(model_path)
    load_s = time.perf_counter() - t0
    x = (np.random.default_rng(0).standard_normal(8 * RATE) * 0.01).astype(np.float32)
    ms = []
    for _ in range(200):
        t0 = time.perf_counter()
        turn(x)
        ms.append((time.perf_counter() - t0) * 1000)
    return {"cpu": os.uname().machine, "load_s": load_s, "rss_before_mb": before, "rss_after_mb": rss_mb(),
            "ms_median": float(np.median(ms)), "ms_p95": float(np.percentile(ms, 95)), "threads": 1,
            "model_bytes": os.path.getsize(model_path)}


def load_clips(directory: str) -> list:
    clips = []
    for wav in sorted(glob.glob(os.path.join(directory, "*.wav"))):
        audio, segs, side = spk.read_clip(wav)
        clips.append((os.path.basename(wav)[:-4], audio, segs, side))
    return clips


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("replies")
    ap.add_argument("model")
    ap.add_argument("voiceprint")
    ap.add_argument("events")
    ap.add_argument("out")
    ap.add_argument("--part", choices=("all", "cost", "end_of_turn", "watch"), default="all")
    ap.add_argument("--tail", choices=("call_noise", "zeros"), default="call_noise")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.part == "cost":
        json.dump(cost(a.model), open(os.path.join(a.out, "cost.json"), "w"), indent=1)
        return
    if a.part == "watch":
        json.dump(watch_events(a.events), open(os.path.join(a.out, "watch_events.json"), "w"), indent=1)
        return
    clips = load_clips(a.replies)
    frank = [c for c in clips if c[3]["authenticated"] and c[3]["label"] not in EXCLUDED_LABELS]
    raw: dict = {}
    t0 = time.time()
    eot = end_of_turn(frank, a.model, a.tail, raw)
    eot["tail"] = a.tail
    eot["no_call_noise"] = raw["no_call_noise"]
    eot["inference_ms_in_replay"] = raw["inference_ms_in_replay"]
    eot["clip_set"] = {"copied": len(clips), "frank_calls_not_other_or_mixed": len(frank),
                       "first": clips[0][0], "last": clips[-1][0]}
    print(f"end of turn: {time.time() - t0:.0f}s", flush=True)
    json.dump(eot, open(os.path.join(a.out, f"end_of_turn-{a.tail}.json"), "w"), indent=1)
    # per-silence scores without words or audio, for re-grading other rules later
    json.dump([{k: r[k] for k in ("clip", "call", "seconds", "split", "silences")} for r in raw["replay_rows"]],
              open(os.path.join(a.out, f"silences-{a.tail}.json"), "w"))
    if a.part == "end_of_turn":
        return
    json.dump(watch_events(a.events), open(os.path.join(a.out, "watch_events.json"), "w"), indent=1)
    t0 = time.time()
    json.dump(snippets(clips, a.voiceprint), open(os.path.join(a.out, "speaker_snippets.json"), "w"), indent=1)
    print(f"snippets: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
