# GPU memory growth on GPU 0: diagnosis and proposed fix (2026-12-05)

Status: diagnosis done, fix PROPOSED only. Nothing in the daemon has been changed, rebuilt or
restarted. Whisper stays at float32 (owner instruction 2026-12-05: no precision reduction).

## Symptom

`speak-telegram` on patrick, GPU 0 (RTX 3060, 12 GB), measured by nvidia-smi on 2026-12-05:

| When | nvidia-smi, speak process | Note |
|---|---|---|
| after the 09:10 restart | 8225 MiB | daemon log: PyTorch allocated 1567 MiB, reserved 4190 MiB |
| after the 34.1 s reply (09:12) | 8829 MiB | +604 MiB |
| after the 74.2 s reply (09:18) | 10145 MiB | +1316 MiB, never returns |
| shorter replies | no change | memory sits at the high-water mark |
| 100.6 s reply (09:31) | OOM | see below |

Earlier the same morning, before the restart, speech aborted twice with
`RuntimeError: CUDA failed with error out of memory` (09:05, 09:08), followed by
`parallel_for failed: cudaErrorInvalidDevice: invalid device ordinal` (09:08:29). The driver
(580.196.07) logged no Xid and is ruled out.

## Root cause

**The mood model scores a long reply in one batched forward pass, so its GPU memory grows
linearly with the reply's length (about 25 MiB per second of speech). PyTorch's caching
allocator keeps the freed blocks reserved, so every new longest reply raises the process's
footprint for good. CTranslate2 (Whisper) allocates from the driver separately and cannot use
PyTorch's cached blocks, so once the cache has grown, Whisper's own allocations fail.**

### 1. The mood pass grows with reply length

`speak_mood.windows()` (speak_mood.py) cuts a reply into k windows of at most 10 s, which bounds
attention, but `MoodModel.score()` then runs all k windows as ONE batch:

```python
batch = windows(audio.astype(np.float32))
inputs = self._extractor(list(batch), sampling_rate=RATE, return_tensors="pt")
...
out = self._model(inputs["input_values"].to(self.device)).mean(dim=0)
```

The wav2vec2 convolutional feature encoder's first layer emits a (k, 512, samples/5) float32
tensor, and several tensors of that size are live at once. Total activation memory is therefore
proportional to the reply length, whatever the window size.

Measured on the Mac (CPU, the real model at the pinned revision, the repo's own `MoodModel`,
peak live tensor bytes from torch.profiler memory events during one `score()` call):

| Reply length | 10 s | 20 s | 34 s | 52 s | 74 s | 100 s |
|---|---|---|---|---|---|---|
| Peak live tensors, current code | 250 MiB | 500 MiB | 850 MiB | 1300 MiB | 1850 MiB | 2500 MiB |

The forward pass allocates the same tensors on CUDA, so the CUDA activation peak scales the
same way.

### 2. The OOM allocation is this tensor

At 09:31:19 the 100.6 s reply logged, between the speaker line (09:31:19.593) and the mood line
(09:31:20.053, "in 460 ms"), i.e. during the mood pass:

```
CUDACachingAllocator.cpp:3934] memory allocation failed with OOM on device 0 while trying to
allocate 643825664 bytes (free: 560791552, total: 12486246400).
```

643,825,664 bytes is exactly 307 x 2 MiB (PyTorch rounds large requests up to 2 MiB). It
matches the (k, 512, samples/5) float32 conv output for about 98 s of speech (k = 10 windows of
about 9.8 s): 10 x 512 x ~31,400 x 4 bytes, about 614 MiB. The local repro's largest single
module output at 100 s was 625 MiB. PyTorch recovered on that call (on an OOM it frees its own
unused cached blocks and retries), which is why the mood line still printed.

### 3. Why it is never released

- PyTorch's caching allocator keeps freed blocks reserved for reuse; per the PyTorch CUDA notes,
  "the unused memory managed by the allocator will still show as if used in nvidia-smi", and
  only `torch.cuda.empty_cache()` "releases all unused cached memory from PyTorch so that those
  can be used by other GPU applications"
  (https://docs.pytorch.org/docs/2.15/notes/cuda.html, "Memory management").
- With the default allocator (expandable_segments off) each large allocation is its own segment.
  A longer reply needs bigger blocks than the cached ones, so it calls cudaMalloc for new
  segments; a shorter reply fits inside blocks already cached and adds nothing. That is the
  observed ratchet to the high-water mark of the longest reply.
- The cache was already large before any reply: at load the daemon warms and times the mood
  model on up to 30 s of audio (`MOOD_TIMING_SECONDS`), which leaves 4190 MiB reserved against
  1567 MiB allocated (daemon log 09:10:50).

### 4. Why Whisper is the one that fails

- The speech-time errors read `CUDA failed with error out of memory`, CTranslate2's CUDA_CHECK
  format (PyTorch's own message differs). While a persona speaks, the only GPU work is Kokoro
  (PyTorch) and the interrupt watch's Whisper `classify()` → `Engines.transcribe()`
  (speak_telegram_daemon.py, `classify`). `parallel_for failed: cudaErrorInvalidDevice` is a
  Thrust error from CTranslate2's CUDA kernels after the failed allocation.
- CTranslate2 4.8.3 on CUDA >= 11.2 defaults to the `cuda_malloc_async` allocator
  (https://opennmt.net/CTranslate2/environment_variables.html, `CT2_CUDA_ALLOCATOR`;
  `resolve_cuda_allocator()` in src/cuda/allocator.cc). It calls `cudaMallocAsync`/`cudaFreeAsync`
  on the device's default memory pool and never sets `cudaMemPoolAttrReleaseThreshold`, so the
  pool keeps the CUDA default threshold of 0 and gives freed memory back at synchronization. CT2
  is therefore not the component that holds memory. The `cub_caching` settings
  (`CT2_CUDA_CACHING_ALLOCATOR_CONFIG`, bin_growth 4, min_bin 3, max_bin 12, max_cached_bytes
  200 MB) do not apply: that allocator is not in use.
- The two allocators do not share. CT2's cudaMallocAsync sees only what the driver has free;
  PyTorch's reserved-but-unused blocks are invisible to it, and nothing makes PyTorch release
  them when CT2 is short.

### 5. Components ruled out

| Component | How it processes a long reply | Grows with length? |
|---|---|---|
| Whisper (faster-whisper 1.2.1, CT2) | `WhisperModel.transcribe` (sequential, not `BatchedInferencePipeline`): log-mel computed in numpy on the CPU, encoder fed one 30 s window at a time, batch 1, `beam_size` 1, `vad_filter` False; word alignment per window | No: fixed 30 s windows |
| CT2 allocator | `cuda_malloc_async`, release threshold 0 | No caching across calls |
| Speaker model (WavLM base plus SV) | one pass per chunk (Whisper segments joined to at least 3 s) and per segment; batch 1 | Per chunk, not per reply: 30 s chunk peaks at 562 MiB (local repro: 3 s 56, 10 s 187, 20 s 375, 30 s 562 MiB). Largest chunk seen today 29.74 s |
| Kokoro | one sentence at a time | No: bounded by sentence length |
| Mood model | all windows of the reply in one batch | **Yes, 25 MiB per second** |

Process footprint check: 8225 MiB at start minus 4190 MiB PyTorch reserved leaves about
4035 MiB, which is the CUDA context with cuBLAS/cuDNN handles plus Whisper large-v3-turbo's
float32 weights (about 809 M parameters, about 3.1 GiB). Nothing unexplained remains.

## Recommended fix

Score the mood windows one at a time and average the window outputs, instead of one batch of
all k windows. In `speak_mood.MoodModel.score()` (speak_mood.py), replace

```python
        batch = windows(audio.astype(np.float32))
        inputs = self._extractor(list(batch), sampling_rate=RATE, return_tensors="pt")
        cudnn = self._torch.backends.cudnn
        with self._lock, self._torch.inference_mode(), cudnn.flags(
                enabled=cudnn.enabled, benchmark=cudnn.benchmark, benchmark_limit=cudnn.benchmark_limit,
                deterministic=cudnn.deterministic, allow_tf32=False):
            out = self._model(inputs["input_values"].to(self.device)).mean(dim=0)
```

with

```python
        batch = windows(audio.astype(np.float32))
        cudnn = self._torch.backends.cudnn
        with self._lock, self._torch.inference_mode(), cudnn.flags(
                enabled=cudnn.enabled, benchmark=cudnn.benchmark, benchmark_limit=cudnn.benchmark_limit,
                deterministic=cudnn.deterministic, allow_tf32=False):
            # One window per pass: GPU memory is bounded by one WINDOW_SECONDS window, not by the reply.
            outs = [self._model(self._extractor([w], sampling_rate=RATE, return_tensors="pt")["input_values"]
                                .to(self.device))[0] for w in batch]
            out = self._torch.stack(outs).mean(dim=0)
```

and update the `windows()` docstring ("one batched pass") to say the windows are scored one at a
time. Everything else stays: fp32 weights, TF32 off, the same windows, the same per-window
normalization (the extractor already normalized each window on its own), the same mean.

### Expected effect

Measured locally (CPU, same model, same code path apart from the loop):

| Reply length | Batched peak (now) | One window at a time | Max abs difference of the 3 outputs |
|---|---|---|---|
| 34 s | 850 MiB | 212 MiB | 3.0e-07 |
| 74 s | 1850 MiB | 231 MiB | 1.2e-07 |
| 100 s | 2500 MiB | 250 MiB | 1.2e-07 |

- The mood model's peak becomes about 250 MiB for any reply length, against 1850 MiB at 74 s and
  2500 MiB at 100 s now. The ratchet that took the process from 8225 to 10145 MiB, and the 614
  MiB allocation that hit OOM, both come from this pass.
- The startup timing loop (up to 30 s) also stops reserving the 3-window batch, so the cache at
  start should fall by roughly 500 MiB (30 s batched peak about 750 MiB vs about 250 MiB).
- After the fix the largest remaining PyTorch transient is the speaker model's chunk pass, about
  560 MiB for a 30 s chunk. The process should then level off near its startup footprint plus
  that, instead of growing with every new longest reply.
- The outputs differ from the batched pass by about 1e-7 (float32 rounding from a different
  kernel order). Against the baseline spreads (about 0.05) that is a z-score shift of about 2e-6:
  no effect on labels and no recalibration needed. This is not a precision change: everything
  stays float32.

## Trade-offs

- Latency: k small passes instead of one batched pass. On the 3060 the load-time timing shows a
  single window at about 30 ms, so a 100 s reply (10 windows) is expected around 300 ms, against
  460 ms batched today, which ran into the OOM retry. Short replies (one window) are unchanged.
  The release target (p95 <= 100 ms) is about typical replies and is not affected for replies up
  to about 30 s.
- The PyTorch cache is still not returned to the driver: the fix bounds what it can grow to; it
  does not hand memory to CTranslate2. A `torch.cuda.empty_cache()` after each listen would do
  that, at the cost of fresh cudaMalloc calls on the next reply. It is not part of this proposal:
  with the peak bounded it should not be needed, and the verification below shows whether it is.
- Residual risk: the speaker model's chunk length is bounded by Whisper's segments (at most about
  30 s) plus the joining of short segments; a long run of sub-3 s segments could make a longer
  chunk. Its embedding window is calibrated (`speak_speakers.ACCEPT`), so it is left as is.
- Not recommended: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (would reduce
  fragmentation but not the linear peak) and CT2 allocator settings (CT2 is not holding memory).

## How to verify

1. Locally (no GPU, already done for this report): load `MoodModel("cpu")`, score 34, 74 and
   100 s of audio with the current code and with the loop, and compare the torch.profiler peak
   live bytes and the outputs (table above). Add a unit test in `tests/` that scores a long
   synthetic clip both ways on CPU and asserts the outputs agree within 1e-5.
2. On GPU 0 after the owner approves and rebuilds: no new test process on patrick is needed. The
   daemon already logs PyTorch allocated/reserved after the startup timing; extend that same log
   line (or a log line after each mood pass) with `torch.cuda.max_memory_reserved(0)`.
3. Watch nvidia-smi for the speak process (the existing 30 s sampler) through a call with a
   34 s, a 74 s and a 100 s reply. Pass: the footprint stays within about 600 MiB of its value
   after startup and does not step up on each new longest reply; no
   `memory allocation failed with OOM` warning and no `CUDA failed with error out of memory` on
   speech.
4. Mood lines on long replies keep labels and values consistent with before (compare against the
   turn log, `SPEAK_MOOD_TURNS_FILE`).

GPU repro note: a GPU A/B of the allocator itself was not run. GPU 0 is production (speak), GPU 1
is in use by another process and GPU 2 belongs to gpuq (Mattie). A direct CUDA measurement would
be the same script run with device "cuda" in a scratch venv on a free GPU, reading
`torch.cuda.max_memory_allocated()` and `max_memory_reserved()` per length, and it should be run
only when a GPU is free, never inside the `speak-telegram` container.

## Evidence sources

- Daemon log, `docker --context patrick logs speak-telegram`, 2026-12-05 08:59 to 09:31 (reply
  lengths, speaker chunk lengths, mood timings, the OOM warning, the speech-stream errors).
- nvidia-smi samples, 30 s apart, 09:13 to 09:18.
- Local CPU repros against the repo's `.venv` (torch 2.14.0, transformers 5.16.1,
  faster-whisper 1.2.1, ctranslate2 4.8.3) and the cached models at their pinned revisions.
- PyTorch CUDA semantics, memory management: https://docs.pytorch.org/docs/2.15/notes/cuda.html
- CTranslate2 environment variables: https://opennmt.net/CTranslate2/environment_variables.html
- CTranslate2 allocator source: https://github.com/OpenNMT/CTranslate2/blob/master/src/cuda/allocator.cc
