"""IndexTTS2 latency benchmark for speak (DESIGN_REMOTE_DAEMON.md section 13.4).

Runs as a gpuq wrapper job (image jaidyn/jaidyn-render, client jaidyn) against the
warm comfyui-video service, the same path as Jaidyn's voice jobs. Standard library
only. It measures, through the IndexTTS2Advanced node exactly as Jaidyn uses it:

- model load: the warm-up sentence right after POST /free (which unloads the cached
  IndexTTS2 model through the node's unload hook) minus the same sentence run warm
  at the end with another seed;
- per sentence: ComfyUI execution time (execution_start to execution_success, server
  timestamps) and the client wall time (POST /prompt to /history done), the audio
  length and the real-time factor, with the emotion vector off and on;
- peak VRAM: /system_stats sampled every 100 ms (torch reserved in the service, and
  device used);
- the GPU and the precision (use_fp16 false = FP32).

    python bench.py --service http://gpuq-svc-comfyui-video:8188 \
        --ref /gpuq/in/<set>/jaidyn_voice_ref.wav

Writes every WAV and results.json to /gpuq/out. Any error exits non-zero.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave
from datetime import datetime, timezone

OUT_DIR = "/gpuq/out"

WARMUP = "Okay, let me pull that up for you right now."
# Eight typical Lester sentences, 5 to 25 words.
SENTENCES = [
    "Sure, I can do that.",
    "The job finished about ten minutes ago, and it passed.",
    "That one is blocked on you, so here is the question.",
    "I checked the logs on patrick and nothing restarted overnight.",
    "Two of the three forex pairs came in, and the third one is still running on Mattie.",
    "Before we change anything, I want to measure how fast it is, because nobody has timed it yet.",
    "The short answer is yes, but the cost is about four hundred milliseconds before you hear the first word.",
    "If that sounds right to you, I will start the agents now and come back on the call when the numbers land.",
]
# Emotion on: an amused, light reading. Order: happy, angry, sad, afraid, disgusted,
# melancholic, surprised, calm (IndexTTS2EmotionVector).
EMOTION_ON = {"happy": 0.7, "angry": 0.0, "sad": 0.0, "afraid": 0.0, "disgusted": 0.0,
              "melancholic": 0.0, "surprised": 0.1, "calm": 0.2}
EMOTION_WEIGHT = 0.8


class BenchError(RuntimeError):
    pass


def request(method, url, body=None, headers=None, timeout_s=60.0):
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.read()
    except urllib.error.HTTPError as err:
        raise BenchError(f"{method} {url} -> {err.code}: {err.read()[:2000].decode('utf-8', 'replace')}") from err


def get_json(url):
    return json.loads(request("GET", url))


def upload(service, path):
    name = os.path.basename(path)
    boundary = uuid.uuid4().hex
    with open(path, "rb") as f:
        data = f.read()
    body = b"".join([
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n".encode(),
        (f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{name}\"\r\n"
         f"Content-Type: audio/wav\r\n\r\n").encode(),
        data,
        f"\r\n--{boundary}--\r\n".encode(),
    ])
    resp = json.loads(request("POST", f"{service}/upload/image", body=body,
                              headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                              timeout_s=600.0))
    if resp.get("name") != name:
        raise BenchError(f"upload stored as {resp!r}, not {name!r}")
    return name


class VramSampler(threading.Thread):
    """Samples /system_stats every 100 ms; peak torch-reserved and device-used per phase."""

    def __init__(self, service):
        super().__init__(daemon=True)
        self.service = service
        self.stop = threading.Event()
        self.phase = "idle"
        self.peaks = {}
        self.samples = 0
        self.errors = []

    def run(self):
        while not self.stop.is_set():
            try:
                dev = get_json(f"{self.service}/system_stats")["devices"][0]
                torch_mib = (dev["torch_vram_total"]) / 2**20
                used_mib = (dev["vram_total"] - dev["vram_free"]) / 2**20
                p = self.peaks.setdefault(self.phase, {"torch_reserved_mib": 0.0, "device_used_mib": 0.0})
                p["torch_reserved_mib"] = max(p["torch_reserved_mib"], torch_mib)
                p["device_used_mib"] = max(p["device_used_mib"], used_mib)
                self.samples += 1
            except Exception as err:  # recorded, never hidden
                self.errors.append(repr(err))
            self.stop.wait(0.1)


def graph(ref_name, text, seed, emotion, prefix):
    g = {
        "1": {"class_type": "LoadAudio", "inputs": {"audio": ref_name}},
        "3": {"class_type": "IndexTTS2Advanced", "inputs": {
            "audio": ["1", 0], "text": text, "seed": seed,
            "emotion_control_weight": EMOTION_WEIGHT if emotion else 1.0,
            "temperature": 0.8, "top_p": 0.85, "speech_speed": 1.0, "use_fp16": False}},
        "4": {"class_type": "IndexTTS2SaveAudio", "inputs": {"audio": ["3", 0], "name": prefix, "format": "wav"}},
    }
    if emotion:
        g["2"] = {"class_type": "IndexTTS2EmotionVector", "inputs": dict(EMOTION_ON)}
        g["3"]["inputs"]["emotion_vector"] = ["2", 0]
    return g


def run_one(service, g, label):
    t0 = time.monotonic()
    resp = json.loads(request("POST", f"{service}/prompt",
                              body=json.dumps({"prompt": g, "client_id": "speak-tts-bench"}).encode(),
                              headers={"Content-Type": "application/json"}))
    if resp.get("node_errors"):
        raise BenchError(f"{label}: node_errors {json.dumps(resp['node_errors'])[:3000]}")
    pid = resp["prompt_id"]
    deadline = t0 + 900
    while True:
        entry = get_json(f"{service}/history/{pid}").get(pid)
        if entry is not None:
            st = entry.get("status", {})
            if st.get("status_str") == "error":
                raise BenchError(f"{label}: prompt failed {json.dumps(st.get('messages', []))[:3000]}")
            if st.get("completed"):
                break
        if time.monotonic() > deadline:
            raise BenchError(f"{label}: no completion in 900 s")
        time.sleep(0.02)
    wall_ms = (time.monotonic() - t0) * 1000
    ts = {m[0]: m[1].get("timestamp") for m in entry["status"]["messages"]}
    if "execution_cached" in ts and entry["status"]["messages"]:
        cached = [m[1].get("nodes") for m in entry["status"]["messages"] if m[0] == "execution_cached"]
    else:
        cached = []
    exec_ms = ts["execution_success"] - ts["execution_start"]
    files = [f for out in entry["outputs"].values() for f in (out.get("audio") or []) if f.get("type", "output") == "output"]
    if len(files) != 1:
        raise BenchError(f"{label}: expected one audio output, got {files}")
    f = files[0]
    q = urllib.parse.urlencode({"filename": f["filename"], "subfolder": f.get("subfolder", ""), "type": "output"})
    data = request("GET", f"{service}/view?{q}", timeout_s=120)
    dest = os.path.join(OUT_DIR, "wav", f"{label}.wav")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "wb") as out:
        out.write(data)
    with wave.open(dest, "rb") as w:
        audio_s = w.getnframes() / w.getframerate()
    rec = {"label": label, "prompt_id": pid, "exec_ms": exec_ms, "wall_ms": round(wall_ms, 1),
           "audio_s": round(audio_s, 3), "rtf": round(exec_ms / 1000 / audio_s, 3),
           "cached_nodes": cached, "wav": os.path.relpath(dest, OUT_DIR)}
    print(json.dumps(rec), flush=True)
    return rec


def p95(xs):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))]


def summary(recs):
    ex = [r["exec_ms"] for r in recs]
    return {"n": len(recs), "exec_ms_min": min(ex), "exec_ms_median": statistics.median(ex),
            "exec_ms_p95_nearest_rank": p95(ex), "exec_ms_max": max(ex),
            "rtf_median": statistics.median(r["rtf"] for r in recs),
            "rtf_max": max(r["rtf"] for r in recs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--service", required=True)
    ap.add_argument("--ref", required=True)
    a = ap.parse_args()
    service = a.service.rstrip("/")
    if not os.path.isdir(OUT_DIR):
        raise BenchError(f"{OUT_DIR} is not mounted")
    for s in SENTENCES:
        n = len(s.split())
        if not 5 <= n <= 25:
            raise BenchError(f"sentence has {n} words: {s}")
    started = datetime.now(timezone.utc).isoformat()
    stats_before = get_json(f"{service}/system_stats")
    with wave.open(a.ref, "rb") as w:
        ref_s = w.getnframes() / w.getframerate()
    ref_name = upload(service, a.ref)

    sampler = VramSampler(service)
    sampler.start()
    request("POST", f"{service}/free", body=json.dumps({"unload_models": True, "free_memory": True}).encode(),
            headers={"Content-Type": "application/json"})
    time.sleep(5)  # /free is applied by ComfyUI's queue loop; let it land
    sampler.phase = "after_free"
    time.sleep(2)
    stats_after_free = get_json(f"{service}/system_stats")

    sampler.phase = "cold_load"
    cold = run_one(service, graph(ref_name, WARMUP, 1001, False, "bench_cold"), "00_warmup_cold")
    sampler.phase = "emotion_off"
    off = [run_one(service, graph(ref_name, s, 4242 + i, False, f"bench_off_{i}"), f"off_{i + 1}")
           for i, s in enumerate(SENTENCES)]
    sampler.phase = "emotion_on"
    on = [run_one(service, graph(ref_name, s, 4242 + i, True, f"bench_on_{i}"), f"on_{i + 1}")
          for i, s in enumerate(SENTENCES)]
    sampler.phase = "warm_repeat"
    warm = run_one(service, graph(ref_name, WARMUP, 1002, False, "bench_warm"), "99_warmup_warm")
    sampler.stop.set()
    sampler.join()
    stats_end = get_json(f"{service}/system_stats")

    result = {
        "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": stats_before["devices"][0]["name"],
        "precision": "FP32 (IndexTTS2Advanced use_fp16=false, the node default)",
        "node_settings": {"num_beams": 3, "max_text_tokens_per_segment": 120, "temperature": 0.8,
                          "top_p": 0.85, "top_k": 30, "do_sample": True, "use_cuda_kernel": False},
        "emotion_on": {"vector": EMOTION_ON, "emotion_control_weight": EMOTION_WEIGHT},
        "reference": {"file": os.path.basename(a.ref), "seconds": round(ref_s, 3)},
        "model_load_ms_estimate": cold["exec_ms"] - warm["exec_ms"],
        "cold": cold, "warm_repeat": warm,
        "emotion_off": {"runs": off, "summary": summary(off)},
        "emotion_on_runs": {"runs": on, "summary": summary(on)},
        "vram_peaks_mib": sampler.peaks, "vram_samples": sampler.samples, "vram_sample_errors": sampler.errors[:20],
        "system_stats": {"before": stats_before, "after_free": stats_after_free, "end": stats_end},
        "sentences": SENTENCES, "warmup_sentence": WARMUP,
    }
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: result[k] for k in ("gpu", "model_load_ms_estimate", "vram_peaks_mib")}), flush=True)
    print(json.dumps(result["emotion_off"]["summary"]), flush=True)
    print(json.dumps(result["emotion_on_runs"]["summary"]), flush=True)


if __name__ == "__main__":
    try:
        main()
    except BenchError as err:
        print(f"bench failed: {err}", file=sys.stderr, flush=True)
        sys.exit(1)
