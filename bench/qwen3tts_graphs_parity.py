"""CPU parity check for bench/qwen3tts_graphs.py (run locally, not on gpuq).

Greedy decoding (talker and code predictor) through qwen-tts's own talker.generate and
through GraphGenerate with capture=False (the same static-cache loops, run eagerly)
must give the same codec frames. Sampling cannot be compared frame for frame (the
random draws are consumed in a different order), so greedy is the check of the
static cache, masks, positions, repetition penalty and suppression.

    python bench/qwen3tts_graphs_parity.py --model <dir of Qwen3-TTS-12Hz-0.6B-CustomVoice>

Exits non-zero on any mismatch.
"""

from __future__ import annotations

import argparse
import sys
import time

import torch
from qwen_tts import Qwen3TTSModel

from qwen3tts_graphs import GraphGenerate

TEXTS = [
    ("Sure, I can do that.", ""),
    ("The job finished about ten minutes ago, and it passed.", "Speak in a warm, friendly and reassuring tone."),
]


def codes_for(tts, text, instruct):
    input_ids = tts._tokenize_texts([tts._build_assistant_text(text)])
    instruct_ids = [tts._tokenize_texts([tts._build_instruct_text(instruct)])[0]] if instruct else [None]
    kw = tts._merge_generate_kwargs(do_sample=False, subtalker_dosample=False, max_new_tokens=200)
    codes, _ = tts.model.generate(input_ids=input_ids, instruct_ids=instruct_ids, languages=["English"],
                                  speakers=["Aiden"], non_streaming_mode=True, **kw)
    return codes[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    torch.manual_seed(0)
    tts = Qwen3TTSModel.from_pretrained(args.model, device_map="cpu", dtype=torch.float32,
                                        attn_implementation="sdpa", local_files_only=True)
    talker = tts.model.talker
    hf_generate = talker.generate
    graph = GraphGenerate(talker, dtype=torch.float32, device=torch.device("cpu"), max_seq_len=512,
                          capture=False,
                          sub_sampling=dict(do_sample=False, top_k=50, top_p=1.0, temperature=0.9))
    frames_seen = []
    graph.on_frame = lambda f: frames_seen.append(f.clone())
    failed = False
    for text, instruct in TEXTS:
        talker.generate = hf_generate
        t0 = time.perf_counter()
        ref = codes_for(tts, text, instruct)
        t1 = time.perf_counter()
        talker.generate = graph
        frames_seen.clear()
        got = codes_for(tts, text, instruct)
        t2 = time.perf_counter()
        same = ref.shape == got.shape and bool(torch.equal(ref, got))
        streamed = torch.stack(frames_seen) if frames_seen else None
        stream_ok = streamed is not None and streamed.shape == got.shape and bool(torch.equal(streamed, got))
        print(f"{text!r}: hf {tuple(ref.shape)} {t1 - t0:.1f} s, graph-eager {tuple(got.shape)} {t2 - t1:.1f} s, "
              f"equal={same}, on_frame equal={stream_ok}", flush=True)
        if not same:
            n = min(ref.shape[0], got.shape[0])
            diff = (ref[:n] != got[:n]).any(dim=1).nonzero()
            print(f"  first differing frame: {int(diff[0]) if len(diff) else 'none (length differs)'}")
        failed |= not (same and stream_ok)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
