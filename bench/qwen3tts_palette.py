"""Qwen3-TTS emotion palette: can it say a reply sarcastically, annoyed, amused, happy?
(Frank, 2026-12-04: "I think we want sarcasm... sarcastic, annoyed, happy". Bench only.)

Runs as a gpuq job, in the image built from bench/qwen3tts_latency.Dockerfile. It never
runs in the speak container. Synthesis is bench/qwen3tts_voice_probe.py's (bf16, SDPA,
CUDA-graph loop, 4-frame chunks), with these differences:
- the text is a Lester-style pushback reply whose words already carry the emotion
  (LINES), not the neutral sentence 7, so an instruction is tested on text that asks
  for that delivery;
- each emotional line is also synthesized with no instruction (the control), so the
  instruction's effect is told apart from the words' effect;
- the instructions are short and strong, as the model card's ("Very happy.") moved
  Ryan 3 to 5 spreads on 2026-12-04, where the mild ones did nothing.

One job, both models, one after the other, each into its own folder with the probe's
results.json layout, so bench/qwen3tts_probe_analyze.py measures them unchanged:

    python qwen3tts_palette.py --custom /gpuq/in/<set>/<CustomVoice dir> \
        --design /gpuq/in/<set>/<VoiceDesign dir> --out /gpuq/out

Any error exits non-zero.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from datetime import datetime, timezone

import torch

import qwen3tts_voice_probe as vp

SEEDS = [2240, 2241, 2242]
SPEAKER = "ryan"   # the CustomVoice speaker that follows instructions (2026-12-04 probe)

# Lester-style replies; each pushes back rather than apologises.
LINES = {
    "sarcastic": "Oh, sure. Because the last time we skipped the test, that went beautifully.",
    "annoyed": "No. I checked the log twice. The job finished. The problem is the config, not the queue.",
    "amused": "Ha, fair enough, you caught me. I did say it was done, and it clearly isn't.",
    "happy": "That's it, that's the one. The spool comes in five hundred RPM earlier.",
    "calm": "The job finished at nine forty. All three pairs are in, and the draft is up.",
}

# condition -> (line, instruction) on the CustomVoice speaker. "*_none" is the control.
CUSTOM = {
    "calm_none": ("calm", ""),
    "sarcastic_none": ("sarcastic", ""),
    "sarcastic_card": ("sarcastic", "Very sarcastic."),
    "sarcastic_strong": ("sarcastic", "Speak in a very sarcastic, mocking tone, drawing out the words, deadpan."),
    "annoyed_none": ("annoyed", ""),
    "annoyed_card": ("annoyed", "Very annoyed."),
    "annoyed_strong": ("annoyed", "Speak in an irritated, exasperated tone, clipped and impatient."),
    "amused_none": ("amused", ""),
    "amused_strong": ("amused", "Very amused, chuckling as you talk."),
    "happy_card": ("happy", "Very happy."),
}

# VoiceDesign: the probe's voice description with the emotion appended.
DESIGN = {
    "calm_none": ("calm", ""),
    "sarcastic": ("sarcastic", " He speaks with heavy, dry sarcasm, mocking and deadpan, drawing out the words."),
    "annoyed": ("annoyed", " He is very annoyed, irritated and impatient, his words clipped."),
    "amused": ("amused", " He is very amused, chuckling as he talks."),
}


def run(model_dir: str, plan: str, out: str) -> None:
    os.makedirs(out, exist_ok=True)
    p = vp.Probe(model_dir, out)
    kind = p.tts.model.tts_model_type
    if (plan == "custom") != (kind == "custom_voice"):
        raise vp.ProbeError(f"{model_dir}: plan {plan} on a {kind} model")
    print(f"loaded {os.path.basename(model_dir.rstrip('/'))} ({kind}) on {torch.cuda.get_device_name(0)}", flush=True)
    speaker = SPEAKER if plan == "custom" else None
    conds = CUSTOM if plan == "custom" else DESIGN
    instructions = {}
    first = True
    for cond, (line, extra) in conds.items():
        instruct = extra if plan == "custom" else vp.VOICE + extra
        instructions[cond] = instruct
        # Probe.codes reads the module's TEXT: set it to this condition's line.
        vp.TEXT = LINES[line]
        if first:   # one warm-up through the default graph, not saved
            p.codes(loop="graph", instruct=instruct, speaker=speaker, seed=SEEDS[0], overrides={})
            first = False
        for seed in SEEDS:
            p.case(f"palette_{plan}", f"{cond}_s{seed}", speaker=speaker, seed=seed, instruct=instruct)
            p.rows[-1]["line"] = line
            p.rows[-1]["text"] = LINES[line]
    result = {"run_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "model": os.path.basename(model_dir.rstrip("/")), "model_type": kind,
              "gpu": torch.cuda.get_device_name(0), "precision": "bf16", "speaker": speaker,
              "lines": LINES, "instructions": instructions, "cases": p.rows}
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    print(f"{plan}: {len(p.rows)} cases written", flush=True)
    del p
    gc.collect()
    torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--custom", required=True)
    ap.add_argument("--design", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise vp.ProbeError("CUDA is not available")
    run(args.custom, "custom", os.path.join(args.out, "custom"))
    run(args.design, "design", os.path.join(args.out, "design"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
