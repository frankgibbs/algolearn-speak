"""Qwen3-TTS voice probe: what changes loudness/brightness and what the instruction does
(DESIGN_REMOTE_DAEMON.md 13.4, "Qwen3-TTS: soft voice and weak emotion, 2026-12-04").

Runs as a gpuq job on patrick's pool GPU (an RTX 3060), in the image built from
bench/qwen3tts_latency.Dockerfile. It never runs in the speak container.

One sentence (sentence 7 of bench/qwen3tts_latency.py, the one Frank heard on the call),
synthesized as the 2026-12-03 variant F does (bf16, SDPA, CUDA-graph loop, first chunk 2
frames, then 4-frame chunks with 25 frames of left context) unless a case says otherwise.
Every case is one WAV (24 kHz, 16-bit mono) and one row of results.json; the
measurements (level, brightness, pitch, mood scores) are made afterwards on the Mac by
bench/qwen3tts_probe_analyze.py.

--plan custom (a CustomVoice model):
- parity: greedy decoding with an instruction through qwen-tts's own talker.generate and
  through the CUDA-graph loop (do the two paths give the same frames?), and greedy with
  and without the instruction on the graph loop (does the instruction reach the talker?);
- decode: the same frames decoded in 4-frame chunks and in one pass;
- speakers: every preset speaker, no instruction;
- sampling: talker temperature / top-p, and the code predictor's temperature (its 15
  codebooks carry the fine acoustic detail);
- instructions: none, the two the bench used, model-card-style ones ("Very happy."), and
  stronger ones, each over several seeds and two speakers, on the graph loop; a subset
  again on qwen-tts's own loop (the baseline path, variant A).

--plan design (the VoiceDesign model): one voice description with each emotion appended,
over several seeds, on the graph loop.

    python qwen3tts_voice_probe.py --model /gpuq/in/<set>/<model dir> --plan custom --out /gpuq/out/custom

Any error exits non-zero.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import soundfile as sf
import torch

from qwen_tts import Qwen3TTSModel

from qwen3tts_graphs import GraphGenerate
from qwen3tts_latency import SENTENCES, Streamer

TEXT = SENTENCES[6]
SEEDS = [1240, 1241, 1242, 1243]   # 1240 is the seed the 2026-12-03 bench gave this sentence
FIRST_CHUNK, CHUNK, LEFT_CONTEXT, MAX_SEQ_LEN = 2, 4, 25, 1024
MAX_FRAMES = 400   # 32 s; the sentence takes 64 to 81 frames in the 2026-12-03 runs

# name -> instruction. "bench_*" are the two the 2026-12-03 bench used. "card_*" follow the
# model card's CustomVoice examples: "Very happy." and 用特别愤怒的语气说 (say it in a very
# angry tone), in English and in Chinese.
INSTRUCTIONS = {
    "none": "",
    "bench_warm": "Speak in a warm, friendly and reassuring tone.",
    "bench_amused": "Speak with dry amusement, wry and lightly amused, as if holding back a smile.",
    "card_happy": "Very happy.",
    "card_angry": "Speak in a very angry tone.",
    "card_sad": "Very sad.",
    "card_happy_zh": "用特别开心的语气说",
    "card_angry_zh": "用特别愤怒的语气说",
    "strong_warm": "Speak in a very warm, gentle and affectionate tone, smiling as you talk.",
    "strong_amused": "Speak in a very amused tone, laughing as you talk, as if you can barely hold back your laughter.",
    "strong_excited": "Speak very fast and very excitedly, at a high pitch, almost shouting.",
    "strong_serious": "Speak very slowly, in a low, deep, serious voice.",
    "whisper": "Whisper.",
    "crisp": "Speak loudly and clearly, with crisp articulation and a bright, energetic voice.",
}
HF_SUBSET = ["none", "bench_warm", "bench_amused", "card_happy", "card_angry", "strong_amused"]
SAMPLING = {  # name -> (talker overrides, code-predictor overrides)
    "t0.9_default": ({}, {}),
    "t0.7": ({"temperature": 0.7}, {}),
    "t0.5": ({"temperature": 0.5}, {}),
    "t0.3": ({"temperature": 0.3}, {}),
    "top_p0.8": ({"top_p": 0.8}, {}),
    "sub_t0.5": ({}, {"subtalker_temperature": 0.5}),
    "sub_greedy": ({}, {"subtalker_dosample": False}),
    "t0.5_sub_t0.5": ({"temperature": 0.5}, {"subtalker_temperature": 0.5}),
}
VOICE = ("A British man in his forties with a clear, bright, crisp baritone voice, close to the "
         "microphone, speaking at a brisk pace.")
DESIGN_EMOTIONS = {
    "none": "",
    "warm": " He speaks in a very warm, gentle and affectionate tone, smiling as he talks.",
    "amused": " He speaks in a very amused tone, laughing as he talks, as if he can barely hold back his laughter.",
    "happy": " He is very happy.",
    "angry": " He speaks in a very angry tone.",
    "sad": " He is very sad.",
    "excited": " He speaks very fast and very excitedly, at a high pitch, almost shouting.",
    "serious": " He speaks very slowly, in a low, deep, serious voice.",
}


class ProbeError(RuntimeError):
    pass


class Probe:
    def __init__(self, model_dir: str, out: str):
        self.out = out
        self.tts = Qwen3TTSModel.from_pretrained(model_dir, device_map="cuda:0", dtype=torch.bfloat16,
                                                 attn_implementation="sdpa", local_files_only=True)
        self.talker = self.tts.model.talker
        self.hf_generate = self.talker.generate
        self.sr = self.tts.model.speech_tokenizer.get_output_sample_rate()
        self.streamer = Streamer(self.tts, FIRST_CHUNK, CHUNK, LEFT_CONTEXT, hook_forward=False)
        self.graphs: dict[tuple, GraphGenerate] = {}
        self.rows: list[dict] = []
        self.prefill_len = None
        orig_forward = self.talker.forward

        def forward(*args, **kwargs):   # records the prefill length (instruction + text + tags)
            emb = kwargs.get("inputs_embeds")
            if emb is not None and emb.shape[1] > 1:
                self.prefill_len = int(emb.shape[1])
            return orig_forward(*args, **kwargs)

        self.talker.forward = functools.wraps(orig_forward)(forward)

    def graph_for(self, kw: dict) -> GraphGenerate:
        key = (kw["subtalker_dosample"], kw["subtalker_top_k"], kw["subtalker_top_p"], kw["subtalker_temperature"])
        if key not in self.graphs:
            g = GraphGenerate(self.talker, dtype=torch.bfloat16, device=torch.device("cuda", 0),
                              max_seq_len=MAX_SEQ_LEN, capture=True,
                              sub_sampling=dict(do_sample=key[0], top_k=key[1], top_p=key[2], temperature=key[3]))
            g.on_frame = self.streamer.on_frame
            self.graphs[key] = g
        return self.graphs[key]

    def codes(self, *, loop: str, instruct: str, speaker: str | None, seed: int, overrides: dict):
        """-> (codec frames [T, 16], streamed waveform or None)."""
        kw = self.tts._merge_generate_kwargs(max_new_tokens=MAX_FRAMES, **overrides)
        self.talker.generate = self.graph_for(kw) if loop == "graph" else self.hf_generate
        torch.manual_seed(seed)
        self.streamer.reset(time.perf_counter())
        self.prefill_len = None
        input_ids = self.tts._tokenize_texts([self.tts._build_assistant_text(TEXT)])
        instruct_ids = [self.tts._tokenize_texts([self.tts._build_instruct_text(instruct)])[0]] if instruct else [None]
        args = dict(input_ids=input_ids, instruct_ids=instruct_ids, languages=["English"],
                    non_streaming_mode=True, **kw)
        if speaker is not None:
            args["speakers"] = [speaker]
        codes_list, _ = self.tts.model.generate(**args)
        codes = codes_list[0]
        wav = None
        if loop == "graph":
            self.streamer.flush()
            if codes.shape[0] != len(self.streamer.frames):
                raise ProbeError(f"streamed {len(self.streamer.frames)} frames, generate returned {codes.shape[0]}")
            wav = np.concatenate(self.streamer.chunks)
        return codes, wav, kw

    def one_shot(self, codes) -> np.ndarray:
        return self.tts.model.speech_tokenizer.decode([{"audio_codes": codes}])[0][0]

    def case(self, group: str, name: str, *, loop: str = "graph", instruct: str = "", speaker: str | None,
             seed: int, overrides: dict | None = None, decode: str = "chunked") -> torch.Tensor:
        codes, wav, kw = self.codes(loop=loop, instruct=instruct, speaker=speaker, seed=seed,
                                    overrides=overrides or {})
        if loop == "hf" or decode == "one_shot":
            wav, decode = self.one_shot(codes), "one_shot"
        fname = f"{group}__{name}.wav"
        sf.write(os.path.join(self.out, fname), wav, self.sr, subtype="PCM_16")
        self.rows.append({
            "group": group, "name": name, "wav": fname, "loop": loop, "decode": decode,
            "speaker": speaker, "instruct": instruct, "seed": seed,
            "sampling": {k: kw[k] for k in ("do_sample", "temperature", "top_k", "top_p", "repetition_penalty",
                                           "subtalker_dosample", "subtalker_temperature", "subtalker_top_k",
                                           "subtalker_top_p")},
            "prefill_tokens": self.prefill_len, "frames": int(codes.shape[0]),
            "hit_max_frames": bool(codes.shape[0] >= MAX_FRAMES),   # no end-of-speech: runaway generation
            "audio_s": round(len(wav) / self.sr, 3),
            "float_peak": round(float(np.abs(wav).max()), 4),
        })
        print(f"{group}/{name}: {codes.shape[0]} frames, prefill {self.prefill_len}, peak {self.rows[-1]['float_peak']}",
              flush=True)
        return codes


def plan_custom(p: Probe) -> dict:
    speakers = sorted(p.tts.get_supported_speakers())
    greedy = {"do_sample": False, "subtalker_dosample": False}
    warm = INSTRUCTIONS["bench_warm"]

    # Parity and reach of the instruction (greedy, so sampling noise is out of it).
    g_plain = p.case("parity", "graph_greedy_none", speaker="aiden", seed=SEEDS[0], overrides=greedy)
    g_warm = p.case("parity", "graph_greedy_warm", speaker="aiden", seed=SEEDS[0], overrides=greedy, instruct=warm)
    h_warm = p.case("parity", "hf_greedy_warm", loop="hf", speaker="aiden", seed=SEEDS[0], overrides=greedy,
                    instruct=warm)
    h_plain = p.case("parity", "hf_greedy_none", loop="hf", speaker="aiden", seed=SEEDS[0], overrides=greedy)

    def same(a, b):
        n = min(a.shape[0], b.shape[0])
        first_diff = next((i for i in range(n) if not torch.equal(a[i], b[i])), None)
        return {"frames_a": int(a.shape[0]), "frames_b": int(b.shape[0]), "identical": bool(torch.equal(a, b)),
                "first_differing_frame": first_diff,
                "codebook0_agreement": round(float((a[:n, 0] == b[:n, 0]).float().mean()), 3)}

    parity = {"graph_vs_hf_with_instruction": same(g_warm, h_warm),
              "graph_vs_hf_without_instruction": same(g_plain, h_plain),
              "graph_with_vs_without_instruction": same(g_warm, g_plain),
              "hf_with_vs_without_instruction": same(h_warm, h_plain)}
    print("parity", json.dumps(parity), flush=True)

    # Decode: the same frames in 4-frame chunks and in one pass.
    for seed in SEEDS[:2]:
        codes = p.case("decode", f"chunked_s{seed}", speaker="aiden", seed=seed)
        sf.write(os.path.join(p.out, f"decode__one_shot_s{seed}.wav"), p.one_shot(codes), p.sr, subtype="PCM_16")
        row = dict(p.rows[-1], name=f"one_shot_s{seed}", wav=f"decode__one_shot_s{seed}.wav", decode="one_shot")
        p.rows.append(row)

    for spk in speakers:
        for seed in SEEDS[:2]:
            p.case("speaker", f"{spk}_s{seed}", speaker=spk, seed=seed)

    for name, (talker_kw, sub_kw) in SAMPLING.items():
        for seed in SEEDS[:3]:
            p.case("sampling", f"{name}_s{seed}", speaker="aiden", seed=seed, overrides={**talker_kw, **sub_kw})

    for spk in ("aiden", "ryan"):
        for name, instruct in INSTRUCTIONS.items():
            for seed in SEEDS:
                p.case(f"instruct_{spk}", f"{name}_s{seed}", speaker=spk, seed=seed, instruct=instruct)

    for name in HF_SUBSET:
        for seed in SEEDS:
            p.case("instruct_hf_aiden", f"{name}_s{seed}", loop="hf", speaker="aiden", seed=seed,
                   instruct=INSTRUCTIONS[name])
    return {"parity": parity, "speakers": speakers}


def plan_design(p: Probe) -> dict:
    for name, emotion in DESIGN_EMOTIONS.items():
        for seed in SEEDS:
            p.case("design", f"{name}_s{seed}", speaker=None, seed=seed, instruct=VOICE + emotion)
    return {"voice": VOICE}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--plan", required=True, choices=["custom", "design"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise ProbeError("CUDA is not available")
    os.makedirs(args.out, exist_ok=True)

    p = Probe(args.model, args.out)
    kind = p.tts.model.tts_model_type
    if (args.plan == "custom") != (kind == "custom_voice"):
        raise ProbeError(f"--plan {args.plan} on a {kind} model")
    print(f"loaded {os.path.basename(args.model.rstrip('/'))} ({kind}, {p.tts.model.tts_model_size}) on "
          f"{torch.cuda.get_device_name(0)}", flush=True)
    # One warm-up through the default graph, not saved.
    if args.plan == "custom":
        p.codes(loop="graph", instruct="", speaker="aiden", seed=SEEDS[0], overrides={})
    else:
        p.codes(loop="graph", instruct=VOICE, speaker=None, seed=SEEDS[0], overrides={})
    extra = plan_custom(p) if args.plan == "custom" else plan_design(p)

    out = {
        "run_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": os.path.basename(args.model.rstrip("/")), "model_type": kind,
        "gpu": torch.cuda.get_device_name(0), "precision": "bf16", "text": TEXT,
        "streaming": {"first_chunk_frames": FIRST_CHUNK, "chunk_frames": CHUNK, "left_context_frames": LEFT_CONTEXT},
        "instructions": INSTRUCTIONS if args.plan == "custom" else {k: VOICE + v for k, v in DESIGN_EMOTIONS.items()},
        **extra, "cases": p.rows,
    }
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(f"{len(p.rows)} cases written", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
