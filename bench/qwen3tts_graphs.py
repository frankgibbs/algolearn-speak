"""CUDA-graph decode loop for Qwen3-TTS (bench only; DESIGN_REMOTE_DAEMON.md 13.4).

qwen-tts 0.1.1 generates through transformers' generate twice per 80 ms codec frame:
the talker (28 layers) makes codebook 0, then the code predictor (5 layers) runs a
whole nested generate() for codebooks 1-15. At batch 1 that is about 16 small forward
passes per frame, each one launch-bound, plus generate()'s Python set-up per frame.

This module replaces talker.generate with a plain loop on transformers StaticCache:
- the code predictor's 15 steps (prefill of 2, then 14 single-token steps, sampling
  included) are captured as one CUDA graph;
- the talker's single-token decode step is captured as a second CUDA graph;
- the talker prefill (variable length) still runs eagerly through the model's own
  forward, and its KV is copied into the static cache.

Adapted from faster-qwen3-tts 0.5.4 (MIT, Andres Marafioti), predictor_graph.py,
talker_graph.py, generate.py and sampling.py, ported to transformers 4.57.3 and
qwen-tts 0.1.1 (StaticLayer.lazy_initialization takes the key only), with an
on_frame callback so each codec frame reaches the streamer as it is made.

Sampling matches the talker.generate call in qwen-tts 0.1.1
(Qwen3TTSForConditionalGeneration.generate): repetition penalty over the generated
codebook-0 tokens, end-of-speech suppressed for the first min_new_tokens frames, the
top 1024 ids except end-of-speech suppressed, then temperature, top-k and top-p.

capture=False runs the same loops eagerly (no graph): it exists for the CPU parity
check in bench/qwen3tts_graphs_parity.py.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Callable

import torch
import torch.nn.functional as F
from transformers import StaticCache


def sample_logits(logits: torch.Tensor, *, temperature: float, top_k: int, top_p: float,
                  do_sample: bool, suppress_mask: torch.Tensor | None = None) -> torch.Tensor:
    """logits [1, vocab] -> token [1]. HF order: suppress, temperature, top-k, top-p, sample.
    Works in float32, as transformers' generate does."""
    logits = logits.float()
    if suppress_mask is not None:
        logits = logits.masked_fill(suppress_mask, float("-inf"))
    if not do_sample:
        return torch.argmax(logits, dim=-1)
    logits = logits / temperature
    if top_k > 0:
        kth = torch.topk(logits, min(top_k, logits.size(-1))).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        cum = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cum > top_p
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
    return torch.multinomial(F.softmax(logits, dim=-1), 1).squeeze(-1)


def _init_static_layers(cache: StaticCache, config, dtype, device):
    """StaticCache layers allocate lazily on first update; allocate them before capture."""
    n_kv = getattr(config, "num_key_value_heads", config.num_attention_heads)
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    dummy = torch.zeros(1, n_kv, 1, head_dim, dtype=dtype, device=device)
    for layer in cache.layers:
        if not layer.is_initialized:
            layer.lazy_initialization(dummy)


def _additive_mask(allowed: torch.Tensor, dtype) -> torch.Tensor:
    zero = torch.zeros((), dtype=dtype, device=allowed.device)
    neg = torch.full((), torch.finfo(dtype).min, dtype=dtype, device=allowed.device)
    return torch.where(allowed, zero, neg)


class PredictorGraph:
    """The code predictor's 15-step loop (codebooks 1-15) as one CUDA graph."""

    def __init__(self, code_predictor, talker_hidden_size: int, *, dtype, device,
                 do_sample: bool, top_k: int, top_p: float, temperature: float, capture: bool):
        cfg = code_predictor.config
        self.device = device
        self.dtype = dtype
        self.n_cb = cfg.num_code_groups - 1  # 15
        self.max_seq = 2 + self.n_cb
        self.sampling = dict(do_sample=do_sample, top_k=top_k, top_p=top_p, temperature=temperature)
        self.small_to_mtp = code_predictor.small_to_mtp_projection
        self.model = code_predictor.model
        self.heads = code_predictor.lm_head
        self.embeds = code_predictor.model.codec_embedding
        if "sliding_attention" in getattr(self.model.config, "layer_types", []):
            raise NotImplementedError("code predictor with sliding-window layers")
        self.cache = StaticCache(config=self.model.config, max_cache_len=self.max_seq)
        _init_static_layers(self.cache, self.model.config, dtype, device)
        self.prefill_pos = torch.arange(2, device=device)
        self.decode_pos = [torch.tensor([2 + i], device=device) for i in range(self.n_cb - 1)]
        keys = torch.arange(self.max_seq, device=device)
        mask = lambda pos: {"full_attention": _additive_mask(
            keys.unsqueeze(0) <= pos.unsqueeze(1), dtype).unsqueeze(0).unsqueeze(0)}
        self.prefill_mask = mask(self.prefill_pos)
        self.decode_mask = [mask(p) for p in self.decode_pos]
        self.input_buf = torch.zeros(1, 2, talker_hidden_size, dtype=dtype, device=device)
        self.out_tokens = torch.zeros(self.n_cb, dtype=torch.long, device=device)
        self.graph = None
        if capture:
            self._capture()

    def _loop(self):
        h = self.small_to_mtp(self.input_buf)
        out = self.model(inputs_embeds=h, attention_mask=self.prefill_mask, past_key_values=self.cache,
                         cache_position=self.prefill_pos, use_cache=True)
        tok = sample_logits(self.heads[0](out.last_hidden_state[:, -1, :]), **self.sampling)
        self.out_tokens[0] = tok[0]
        for cb in range(1, self.n_cb):
            emb = self.small_to_mtp(self.embeds[cb - 1](tok.unsqueeze(0)))
            out = self.model(inputs_embeds=emb, attention_mask=self.decode_mask[cb - 1],
                             past_key_values=self.cache, cache_position=self.decode_pos[cb - 1],
                             use_cache=True)
            tok = sample_logits(self.heads[cb](out.last_hidden_state[:, -1, :]), **self.sampling)
            self.out_tokens[cb] = tok[0]

    @torch.inference_mode()
    def _capture(self):
        for _ in range(3):
            self.cache.reset()
            self._loop()
        torch.cuda.synchronize()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self.cache.reset()
            self._loop()
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            self.cache.reset()
            with torch.cuda.graph(self.graph):
                self._loop()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

    @torch.inference_mode()
    def run(self, pred_input: torch.Tensor) -> torch.Tensor:
        """pred_input [1, 2, talker_hidden] -> [15] codebook ids (a fresh tensor)."""
        self.input_buf.copy_(pred_input)
        self.cache.reset()
        if self.graph is None:
            self._loop()
        else:
            self.graph.replay()
        return self.out_tokens.clone()


class TalkerGraph:
    """The talker's single-token decode step as one CUDA graph, on a StaticCache."""

    def __init__(self, talker_model, *, dtype, device, max_seq_len: int, capture: bool):
        cfg = talker_model.config
        if cfg.sliding_window is not None:
            raise NotImplementedError("talker with a sliding window")
        self.model = talker_model
        self.device = device
        self.dtype = dtype
        self.max_seq_len = max_seq_len
        self.n_layers = cfg.num_hidden_layers
        self.cache = StaticCache(config=cfg, max_cache_len=max_seq_len)
        _init_static_layers(self.cache, cfg, dtype, device)
        keys = torch.arange(max_seq_len, device=device)
        # Row i: query at position i sees keys 0..i (batch 1, no padding).
        self.mask_table = _additive_mask(keys.unsqueeze(0) <= keys.unsqueeze(1), dtype)
        self.mask = self.mask_table[0].view(1, 1, 1, -1).clone()
        self.input_buf = torch.zeros(1, 1, cfg.hidden_size, dtype=dtype, device=device)
        self.output_buf = torch.zeros(1, 1, cfg.hidden_size, dtype=dtype, device=device)
        self.cache_position = torch.zeros(1, dtype=torch.long, device=device)
        self.position_ids = torch.zeros(3, 1, 1, dtype=torch.long, device=device)
        self.graph = None
        if capture:
            self._capture()

    def _step(self):
        out = self.model(inputs_embeds=self.input_buf, attention_mask=self.mask,
                         past_key_values=self.cache, cache_position=self.cache_position,
                         position_ids=self.position_ids, use_cache=True)
        self.output_buf.copy_(out.last_hidden_state)

    def _set_position(self, pos: int):
        self.cache_position.fill_(pos)
        self.position_ids.fill_(pos)
        self.mask.copy_(self.mask_table[pos].view(1, 1, 1, -1))

    @torch.inference_mode()
    def _capture(self):
        self._set_position(64)
        for _ in range(3):
            self._step()
        torch.cuda.synchronize()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self._step()
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self._step()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        self.cache.reset()

    def load_prefill(self, dyn_cache) -> int:
        """Copy the eager prefill's DynamicCache into the static cache; returns its length."""
        self.cache.reset()
        seq_len = None
        for li in range(self.n_layers):
            layer = dyn_cache.layers[li]
            k, v = layer.keys, layer.values
            seq_len = k.shape[2]
            if seq_len >= self.max_seq_len:
                raise RuntimeError(f"prefill of {seq_len} tokens does not fit max_seq_len {self.max_seq_len}")
            self.cache.update(k, v, li, {"cache_position": torch.arange(seq_len, device=self.device)})
        return seq_len

    @torch.inference_mode()
    def run(self, inputs_embeds: torch.Tensor, pos: int) -> torch.Tensor:
        self.input_buf.copy_(inputs_embeds)
        self._set_position(pos)
        if self.graph is None:
            self._step()
        else:
            self.graph.replay()
        return self.output_buf


class GraphGenerate:
    """Drop-in for talker.generate (as qwen-tts 0.1.1 calls it) on the two graphs."""

    def __init__(self, talker, *, dtype, device, max_seq_len: int, sub_sampling: dict, capture: bool):
        self.talker = talker
        self.cfg = talker.config
        self.predictor = PredictorGraph(talker.code_predictor, self.cfg.hidden_size, dtype=dtype,
                                        device=device, capture=capture, **sub_sampling)
        self.talker_graph = TalkerGraph(talker.model, dtype=dtype, device=device,
                                        max_seq_len=max_seq_len, capture=capture)
        self.on_frame: Callable[[torch.Tensor], None] | None = None

    @torch.inference_mode()
    def __call__(self, *, inputs_embeds, attention_mask, trailing_text_hidden, tts_pad_embed,
                 max_new_tokens, min_new_tokens, do_sample, top_k, top_p, temperature,
                 subtalker_dosample, subtalker_top_k, subtalker_top_p, subtalker_temperature,
                 eos_token_id, repetition_penalty, suppress_tokens, output_hidden_states,
                 return_dict_in_generate):
        if inputs_embeds.shape[0] != 1:
            raise NotImplementedError("batch 1 only")
        if bool((attention_mask == 0).any()):
            raise NotImplementedError("padded prefill")
        sub = self.predictor.sampling
        if (subtalker_dosample, subtalker_top_k, subtalker_top_p, subtalker_temperature) != (
                sub["do_sample"], sub["top_k"], sub["top_p"], sub["temperature"]):
            raise ValueError("subtalker sampling differs from the captured predictor graph")
        talker = self.talker
        device = inputs_embeds.device
        vocab = self.cfg.vocab_size
        suppress = torch.zeros(1, vocab, dtype=torch.bool, device=device)
        suppress[0, list(suppress_tokens)] = True
        suppress_eos = suppress.clone()
        suppress_eos[0, eos_token_id] = True
        sampling = dict(do_sample=do_sample, top_k=top_k, top_p=top_p, temperature=temperature)
        codec_embed = talker.get_input_embeddings()
        pred_embeds = talker.code_predictor.get_input_embeddings()

        out = talker(inputs_embeds=inputs_embeds, attention_mask=attention_mask, use_cache=True,
                     trailing_text_hidden=trailing_text_hidden, tts_pad_embed=tts_pad_embed,
                     generation_step=None, past_hidden=None, past_key_values=None)
        past_hidden = out.past_hidden
        gen_step = out.generation_step
        token = sample_logits(out.logits[:, -1, :], suppress_mask=suppress_eos if min_new_tokens > 0 else suppress,
                              **sampling)
        prefill_len = self.talker_graph.load_prefill(out.past_key_values)

        steps = [((past_hidden,), None)]
        history: list[torch.Tensor] = []
        for i in range(max_new_tokens):
            if int(token.item()) == eos_token_id:
                break
            last_id_hidden = codec_embed(token.unsqueeze(1))  # [1, 1, H]
            cb = self.predictor.run(torch.cat((past_hidden, last_id_hidden), dim=1))
            codes = torch.cat([token.view(1), cb]).unsqueeze(0)  # [1, 16]
            if self.on_frame is not None:
                self.on_frame(codes[0])
            hidden = [last_id_hidden] + [pred_embeds[j](cb[j].view(1, 1)) for j in range(self.cfg.num_code_groups - 1)]
            emb = torch.cat(hidden, dim=1).sum(1, keepdim=True)
            if gen_step < trailing_text_hidden.shape[1]:
                emb = emb + trailing_text_hidden[:, gen_step].unsqueeze(1)
            else:
                emb = emb + tts_pad_embed
            pos = prefill_len + i
            if pos >= self.talker_graph.max_seq_len:
                raise RuntimeError(f"generation passed max_seq_len {self.talker_graph.max_seq_len}")
            h = self.talker_graph.run(emb, pos)
            past_hidden = h[:, -1:, :].clone()
            steps.append(((past_hidden,), codes))
            history.append(token)
            logits = talker.codec_head(past_hidden[:, -1, :]).float()  # [1, vocab]
            if repetition_penalty != 1.0:
                ids = torch.cat(history).unique()
                picked = logits[:, ids]
                logits[:, ids] = torch.where(picked < 0, picked * repetition_penalty, picked / repetition_penalty)
            mask = suppress_eos if len(history) < min_new_tokens else suppress
            token = sample_logits(logits, suppress_mask=mask, **sampling)
            gen_step += 1
        # The shape talker.generate returns with output_hidden_states and
        # return_dict_in_generate: per step (layer hidden states, codec ids or None).
        return SimpleNamespace(hidden_states=steps)
