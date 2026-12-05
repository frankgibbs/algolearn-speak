"""Kokoro (TTS) and Whisper (STT) on CUDA, both at full precision, for the speak
daemon (docs/DESIGN_REMOTE_DAEMON.md section 6).

- TTS: kokoro's reference PyTorch `KPipeline` (hexgrad/Kokoro-82M), fp32 on the GPU.
- STT: faster-whisper (CTranslate2) large-v3-turbo, compute_type float32 on the GPU,
  greedy decoding, no built-in VAD (Silero has already gated the audio), and no prompt from
  the previous window (WHISPER_OPTIONS).

Owner decision 2026-10-15: both models run at full precision. No CPU fallback:
`device="cuda"` raises when no GPU is visible, and a model that loads in any other
dtype fails the load.

Voices (docs/DESIGN_PERSONAS.md, owner decisions 2026-10-22): the English voice packs of
the Kokoro repo, exactly ENGLISH_VOICES, are loaded on the CPU at start; each synthesis takes
a Voice (a pack, one voice or a weighted blend, and a speed) resolved from the speaking
project's persona. The British voices (bf_, bm_) speak with American pronunciation: the one
KPipeline is lang_code "a" (owner decision 2026-10-22; a British path may come later).

End of turn (docs/DESIGN_TURN_TAKING.md 4.1, DECISION (Frank, 2026-12-05)): Smart Turn v3.2
(pipecat-ai/smart-turn-v3, BSD 2-Clause, Copyright (c) 2025 Daily) on the CPU, its published
fp32 CPU ONNX file through onnxruntime on one thread, so nothing is added to GPU 0. The
feature step is pipecat's inference.py: the last 8 s at 16 kHz, zero-padded at the front,
through transformers' WhisperFeatureExtractor(chunk_length=8). A load failure stops the
daemon: there is no 2 s-only mode.
"""

from __future__ import annotations

import collections
import logging
import os
import re
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

import speak_mood
from speak_speakers import EMBEDDING_DIM

log = logging.getLogger("speak.engines")

TTS_RATE = 24_000              # Kokoro output rate
STT_RATE = 16_000              # Whisper input rate
SENTENCE_SPLIT = r"(?<=[.!?])\s+"
WHISPER_COMPUTE_TYPE = "float32"
WHISPER_DEVICE = "cuda"        # also reported by the daemon's GET /health (port 9000)
# The speaker-embedding model of the speaker labels (owner decision 2026-12-02,
# docs/DESIGN_REMOTE_DAEMON.md section 12): WavLM base plus fine-tuned for speaker
# verification, an x-vector head with a 512-d embedding, fp32 on the GPU. Pinned to a
# revision because speak_speakers.ACCEPT and ENROL_WINDOW_MIN_SCORE were calibrated on it (scripts/calibrate_speaker.py).
SPEAKER_MODEL = "microsoft/wavlm-base-plus-sv"
SPEAKER_REVISION = "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e"
# Audio lengths (s) the mood model is timed on at load: replies of 2 to 30 s, 20 passes.
MOOD_TIMING_SECONDS = (2, 3, 3, 4, 4, 5, 5, 5, 6, 6, 7, 8, 9, 10, 12, 15, 18, 20, 25, 30)
BLEND_CACHE_SIZE = 64          # voice blends kept (docs/DESIGN_PERSONAS.md 4.5)
# The English voices of hexgrad/Kokoro-82M (ids starting af_, am_, bf_, bm_; owner decision 14),
# the full set the daemon must load (owner decision 2026-10-22): load_voices fetches exactly
# these and refuses to start, naming the missing ones, when the snapshot (from the Hub, or the
# HF cache when the Hub is unreachable) lacks any. Listed from the repo 2026-10-22: 28 of its
# 54 voices.
ENGLISH_VOICES = (
    "af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica", "af_kore", "af_nicole", "af_nova",
    "af_river", "af_sarah", "af_sky",
    "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael", "am_onyx", "am_puck",
    "am_santa",
    "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
    "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
)


def split_sentences(text: str) -> list[str]:
    """`text` split into the sentences Kokoro synthesizes one by one: the same
    re.split(SENTENCE_SPLIT, text.strip()) KPipeline does (kokoro 0.9.4 pipeline.py:366),
    so Result.text_index indexes this list. Raises on text with nothing to say."""
    pieces = re.split(SENTENCE_SPLIT, text.strip())
    if not all(p.strip() for p in pieces):
        raise ValueError(f"text has an empty sentence: {text!r}")
    return pieces


@dataclass(frozen=True)
class Voice:
    """What Kokoro speaks with: a voice pack (a CPU float32 torch.FloatTensor, one voice or a
    blend from Engines.voice_pack) and a speed. Built per persona by the daemon
    (docs/DESIGN_PERSONAS.md 4.5)."""

    pack: Any
    speed: float


def blend_key(blend: Iterable[tuple[str, float]]) -> tuple[tuple[str, float], ...]:
    """The canonical cache key of a blend: its (id, weight) pairs sorted, so input order does not matter."""
    return tuple(sorted(blend))


class SpeakerEmbedder:
    """SPEAKER_MODEL at SPEAKER_REVISION: 16 kHz mono float32 -> a unit-norm 512-d float32
    embedding (the model's x-vector). fp32 only; `device` "cuda" in the daemon, "cpu" in the
    calibration script. No fallback device: a missing GPU fails the load."""

    def __init__(self, device: str) -> None:
        import torch
        from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector

        self.device = device
        self._torch = torch
        self._extractor = Wav2Vec2FeatureExtractor.from_pretrained(SPEAKER_MODEL, revision=SPEAKER_REVISION)
        if self._extractor.sampling_rate != STT_RATE:
            raise RuntimeError(f"{SPEAKER_MODEL} expects {self._extractor.sampling_rate} Hz, the capture is {STT_RATE}")
        self._model = WavLMForXVector.from_pretrained(SPEAKER_MODEL, revision=SPEAKER_REVISION,
                                                      torch_dtype=torch.float32).to(device).eval()
        dtypes = {p.dtype for p in self._model.parameters()}
        if dtypes != {torch.float32}:
            raise RuntimeError(f"{SPEAKER_MODEL} loaded with parameter dtypes {dtypes}; fp32 is required")
        self._lock = threading.Lock()

    def embed(self, audio: np.ndarray) -> np.ndarray:
        if audio.ndim != 1 or len(audio) < STT_RATE // 10:
            raise ValueError(f"speaker embedding needs mono audio of at least 0.1s, got shape {audio.shape}")
        inputs = self._extractor(audio.astype(np.float32), sampling_rate=STT_RATE, return_tensors="pt")
        with self._lock, self._torch.inference_mode():
            vector = self._model(input_values=inputs["input_values"].to(self.device)).embeddings[0]
            vector = self._torch.nn.functional.normalize(vector, dim=-1)
        out = vector.detach().cpu().numpy().astype(np.float32)
        if out.shape != (EMBEDDING_DIM,):
            raise RuntimeError(f"{SPEAKER_MODEL} returned an embedding of shape {out.shape}, not ({EMBEDDING_DIM},)")
        return out


# Whisper's decoding options for every transcription (transcribe, transcribe_timed): greedy, no
# built-in VAD (Silero has already gated the audio), and condition_on_previous_text off.
# docs/DESIGN_REMOTE_DAEMON.md 16.1: with the previous window's text as the prompt, Whisper's
# no-speech probability on a capture's trailing silence falls to about 0, so the no-speech gate
# (no_speech_threshold 0.6) cannot drop that window; the temperature fallback then samples text
# for it and the prompt repeats it ("So maybe I'll see you next time." six times, 2026-12-02 19:05).
WHISPER_OPTIONS = {"beam_size": 1, "vad_filter": False, "condition_on_previous_text": False}


def word_span(segment: Any) -> tuple[float, float, str]:
    """One faster-whisper segment transcribed with word_timestamps -> (start, end, text). With
    word timing faster-whisper already spans a segment from its first word's start to its last
    word's end; this takes the words' own times. A segment with no timed word is given no time
    (start == end) only when its text has no letter or digit (punctuation that
    merge_punctuations emptied); words with no times raise."""
    words = segment.words
    if words:
        return float(words[0].start), float(words[-1].end), segment.text
    if any(ch.isalnum() for ch in segment.text):
        raise RuntimeError(f"Whisper returned the segment {segment.text!r} with no word times")
    return float(segment.start), float(segment.start), segment.text


TURN_WINDOW_SECONDS = 8   # Smart Turn's input: the last 8 s, zero-padded at the front


def parse_turn_model(spec: str) -> tuple[str, str, str]:
    """SPEAK_END_OF_TURN_MODEL "<repo>@<revision>:<file>" -> (repo, revision, file). The revision
    is required: the threshold was measured on that exact file (docs/DESIGN_TURN_TAKING.md 3)."""
    m = re.fullmatch(r"([\w.-]+/[\w.-]+)@([0-9a-f]{40}):([\w./-]+\.onnx)", spec)
    if m is None:
        raise ValueError(f"end-of-turn model {spec!r} is not <owner>/<repo>@<40-hex revision>:<file>.onnx")
    return m.group(1), m.group(2), m.group(3)


class TurnModel:
    """Smart Turn v3.2 on the CPU (pipecat-ai/smart-turn, BSD 2-Clause, Copyright (c) 2025
    Daily): its inference.py with the onnxruntime session on one thread. Loaded and warmed at
    start; any failure raises."""

    def __init__(self, spec: str) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from transformers import WhisperFeatureExtractor

        repo, revision, filename = parse_turn_model(spec)
        path = hf_hub_download(repo, filename, revision=revision)
        so = ort.SessionOptions()
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.inter_op_num_threads = 1
        so.intra_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
        if self._session.get_providers() != ["CPUExecutionProvider"]:
            raise RuntimeError(f"the end-of-turn model runs on {self._session.get_providers()}, not the CPU only")
        self._features = WhisperFeatureExtractor(chunk_length=TURN_WINDOW_SECONDS)
        self._lock = threading.Lock()   # one session, one thread at a time
        t0 = time.perf_counter()
        p = self(np.zeros(TURN_WINDOW_SECONDS * STT_RATE, dtype=np.float32))
        log.info("end-of-turn model %s loaded from %s; warm-up p %.3f in %.0f ms", spec, path, p,
                 (time.perf_counter() - t0) * 1000)

    def __call__(self, audio: np.ndarray) -> float:
        n = TURN_WINDOW_SECONDS * STT_RATE
        audio = audio[-n:] if len(audio) > n else np.pad(audio, (n - len(audio), 0))
        f = self._features(audio, sampling_rate=STT_RATE, return_tensors="np", padding="max_length",
                           max_length=n, truncation=True, do_normalize=True)
        x = f.input_features.squeeze(0).astype(np.float32)[None]
        with self._lock:
            p = float(self._session.run(None, {"input_features": x})[0][0].item())
        if not 0.0 <= p <= 1.0:
            raise RuntimeError(f"the end-of-turn model returned {p}, not a probability")
        return p


class Engines:
    """Loaded once, synchronously, at daemon start (before Telegram connects and before
    the port is bound), so a reachable daemon always has its models.

    The voice and speed are not settings of the engines: every synthesis takes a Voice,
    resolved from the speaking project's persona (docs/DESIGN_PERSONAS.md 4.5)."""

    def __init__(self, kokoro_model: str, whisper_model: str, language: str) -> None:
        self.kokoro_model = kokoro_model
        self.whisper_model = whisper_model
        self.language = language
        self.packs: dict[str, Any] = {}     # English voice id -> CPU float32 pack, filled by load
        self._blends: collections.OrderedDict[tuple, Any] = collections.OrderedDict()
        self._blends_lock = threading.Lock()
        self._kokoro = None
        self._whisper = None
        self._speaker: SpeakerEmbedder | None = None
        self._mood: speak_mood.MoodModel | None = None
        self._turn: TurnModel | None = None

    @property
    def voices(self) -> list[str]:
        """The English voice ids this daemon can speak with, sorted."""
        return sorted(self.packs)

    def load(self, default_voice: str, default_speed: float, turn_model: str) -> None:
        """Load and warm both models and every English voice pack. `default_voice` (SPEAK_VOICE)
        must be one of the English voices; the warm-up speaks with it. `turn_model` is
        SPEAK_END_OF_TURN_MODEL, "<repo>@<revision>:<file>" (TurnModel)."""
        import torch
        from faster_whisper import WhisperModel
        from kokoro import KPipeline

        t0 = time.time()
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available to torch; the speak daemon needs the GPU")
        self.load_voices(default_voice)
        # lang_code "a" (American English) for every voice, the British ones included: owner
        # decision 2026-10-22 (docs/DESIGN_PERSONAS.md 4.5). Kokoro only warns "Language
        # mismatch" for that in load_single_voice, which this daemon does not call.
        self._kokoro = KPipeline(lang_code="a", repo_id=self.kokoro_model, device="cuda")
        # KPipeline swallows an espeak-ng failure (a warning, fallback=None) and then silently
        # drops every out-of-vocabulary word from speech. Fail the load instead.
        if self._kokoro.g2p.fallback is None:
            raise RuntimeError("Kokoro's espeak-ng fallback did not load (is espeak-ng installed?); "
                               "out-of-vocabulary words would be skipped silently")
        dtypes = {p.dtype for p in self._kokoro.model.parameters()}
        if dtypes != {torch.float32}:
            raise RuntimeError(f"Kokoro loaded with parameter dtypes {dtypes}; fp32 is required")
        self._whisper = WhisperModel(self.whisper_model, device=WHISPER_DEVICE, device_index=0,
                                     compute_type=WHISPER_COMPUTE_TYPE)
        # Warm both so the first speak/listen does not pay CUDA kernel selection.
        self.synthesize("Ready.", Voice(self.voice_pack(((default_voice, 1.0),)), default_speed))
        self.transcribe(np.zeros(STT_RATE, dtype=np.float32))
        self.transcribe_timed(np.zeros(STT_RATE, dtype=np.float32))   # the word-timing path listen uses
        self._speaker = SpeakerEmbedder("cuda")
        self.embed(np.zeros(STT_RATE, dtype=np.float32))
        # The input mood model (design 13.3): fp32 on GPU0 beside the speaker model. A load
        # failure stops the daemon. Warmed, then timed on MOOD_TIMING_SECONDS of audio so the
        # log shows the per-reply cost on this GPU (the release target is p95 <= 100 ms).
        self._mood = speak_mood.MoodModel("cuda")
        rng = np.random.default_rng(0)
        for seconds in (3, 10):
            self.mood_scores((0.05 * rng.standard_normal(seconds * STT_RATE)).astype(np.float32))
        timings = []
        for seconds in MOOD_TIMING_SECONDS:
            audio = (0.05 * rng.standard_normal(seconds * STT_RATE)).astype(np.float32)
            t1 = time.perf_counter()
            self.mood_scores(audio)
            timings.append((time.perf_counter() - t1) * 1000)
        log.info("mood model %s@%s: %d timed passes of %s s, p50 %.0f ms, p95 %.0f ms, max %.0f ms; "
                 "GPU memory allocated %.0f MiB, reserved %.0f MiB, peak reserved %.0f MiB",
                 speak_mood.MOOD_MODEL, speak_mood.MOOD_REVISION[:8], len(timings), MOOD_TIMING_SECONDS,
                 np.percentile(timings, 50), np.percentile(timings, 95), max(timings),
                 torch.cuda.memory_allocated(0) / 2**20, torch.cuda.memory_reserved(0) / 2**20,
                 torch.cuda.max_memory_reserved(0) / 2**20)
        self.release_reply_memory("startup")
        self._turn = TurnModel(turn_model)
        log.info("engines ready in %.1fs (kokoro=%s, %d English voices, default %s, whisper=%s %s, speaker=%s, mood=%s, "
                 "turn=%s on the CPU, on %s)",
                 time.time() - t0, self.kokoro_model, len(self.packs), default_voice, self.whisper_model,
                 WHISPER_COMPUTE_TYPE, SPEAKER_MODEL, speak_mood.MOOD_MODEL, turn_model, torch.cuda.get_device_name(0))

    def turn_end(self, audio: np.ndarray) -> float:
        """The probability that the owner has finished his turn, from the capture so far (16 kHz
        float32 mono; design 4.1). Raises if the turn model is not loaded."""
        if self._turn is None:
            raise RuntimeError("the end-of-turn model is not loaded (Engines.load)")
        return self._turn(audio)

    def load_voices(self, default_voice: str) -> None:
        """Fetch the ENGLISH_VOICES packs of the Kokoro repo (snapshot_download into the HF
        cache; when the Hub is unreachable it serves the packs already in the cache) and load
        each once on the CPU as float32 into self.packs. Raises, loading nothing, when
        `default_voice` is not one of ENGLISH_VOICES, when the fetch fails, or when any of
        ENGLISH_VOICES is missing from the snapshot (named in the error): no partial list."""
        import torch
        from huggingface_hub import snapshot_download

        if default_voice not in ENGLISH_VOICES:
            raise RuntimeError(f"SPEAK_VOICE {default_voice!r} is not an English voice of {self.kokoro_model}; "
                               f"English voices: {', '.join(ENGLISH_VOICES)}")
        root = snapshot_download(self.kokoro_model, allow_patterns=[f"voices/{vid}.pt" for vid in ENGLISH_VOICES])
        directory = os.path.join(root, "voices")
        files = {vid: os.path.join(directory, f"{vid}.pt") for vid in ENGLISH_VOICES}
        missing = [vid for vid, path in files.items() if not os.path.isfile(path)]
        if missing:
            raise RuntimeError(f"{len(missing)} of the {len(ENGLISH_VOICES)} English voice packs of "
                               f"{self.kokoro_model} are missing from {directory} (the Hub unreachable and the "
                               f"HF cache incomplete?): {', '.join(missing)}")
        packs = {}
        for vid in ENGLISH_VOICES:
            # As KPipeline.load_single_voice does for a .pt path (kokoro 0.9.4 pipeline.py:136-148),
            # without its per-voice hub call: the snapshot already holds the file.
            pack = torch.load(files[vid], weights_only=True, map_location="cpu").float()
            if not isinstance(pack, torch.FloatTensor):
                raise RuntimeError(f"voice pack {vid} loaded as {pack.type()}, not a CPU torch.FloatTensor")
            packs[vid] = pack
        self.packs = packs

    def voice_pack(self, blend: Iterable[tuple[str, float]]):
        """The pack for a blend of (voice id, weight) pairs (weights summing to 1, from the
        persona store): the loaded pack itself for a single voice, else the weighted sum on the
        CPU in float32, checked to be a torch.FloatTensor (KPipeline takes it as voice= unchanged,
        kokoro 0.9.4 pipeline.py:157-167). Blends are kept in an LRU of BLEND_CACHE_SIZE."""
        import torch

        key = blend_key(blend)
        if not key:
            raise ValueError("a voice blend needs at least one voice")
        if len(key) == 1:
            return self.packs[key[0][0]]
        with self._blends_lock:
            pack = self._blends.get(key)
            if pack is not None:
                self._blends.move_to_end(key)
                return pack
        pack = sum(float(weight) * self.packs[vid] for vid, weight in key).float()
        if not isinstance(pack, torch.FloatTensor):
            raise RuntimeError(f"voice blend {key} is {pack.type()}, not a CPU torch.FloatTensor")
        with self._blends_lock:
            self._blends[key] = pack
            self._blends.move_to_end(key)
            while len(self._blends) > BLEND_CACHE_SIZE:
                self._blends.popitem(last=False)
        return pack

    def synthesize_segments(self, text: str, voice_of: Callable[[], Voice]) -> Iterator[tuple[int, np.ndarray]]:
        """`text` as mono float32 at TTS_RATE, one array per Kokoro segment, each with the index
        of its sentence in split_sentences(text), yielded as soon as Kokoro has made it. Kokoro
        is called once per sentence and `voice_of()` is asked before each one, so a persona
        change lands on the next sentence synthesized (docs/DESIGN_PERSONAS.md 4.5); Kokoro
        infers each sentence independently anyway (kokoro 0.9.4 pipeline.py:369-383). A sentence
        over 510 phonemes gives several segments with the same index; a sentence with no
        phonemes gives none. speak plays each segment while the next is synthesized
        (docs/DESIGN_STREAMED_SPEECH.md) and uses the index to cut and resume at a sentence
        (docs/DESIGN_INTERRUPT.md). Raises if Kokoro yields nothing for the whole text."""
        produced = False
        for index, sentence in enumerate(split_sentences(text)):
            voice = voice_of()
            for result in self._kokoro(sentence, voice=voice.pack, speed=voice.speed, split_pattern=SENTENCE_SPLIT):
                if result.text_index != 0:
                    raise RuntimeError(f"Kokoro split sentence {index} of {text!r} again "
                                       f"(text_index {result.text_index})")
                produced = True
                yield index, result.audio.detach().cpu().numpy().astype(np.float32).reshape(-1)
        if not produced:
            raise RuntimeError(f"Kokoro produced no audio for {text!r}")

    def synthesize(self, text: str, voice: Voice) -> np.ndarray:
        """All of `text` as one mono float32 array at TTS_RATE, in one voice: the call greeting
        (one opener file of at least OPENER_MIN_SECONDS, measured before dialing), the switch
        announcement and the warm-up. Speech on a connected call streams instead
        (synthesize_segments). Raises if Kokoro yields nothing."""
        pieces = [result.audio.detach().cpu().numpy().astype(np.float32).reshape(-1)
                  for result in self._kokoro(text, voice=voice.pack, speed=voice.speed, split_pattern=SENTENCE_SPLIT)]
        if not pieces:
            raise RuntimeError(f"Kokoro produced no audio for {text!r}")
        return np.concatenate(pieces)

    def transcribe(self, audio: np.ndarray) -> str:
        """16 kHz mono float32 -> text. Used by the hold check and by the daemon's POST / (port 9000).
        No word timing: nothing here needs the times, and the hold check is latency-bound."""
        segments, _info = self._whisper.transcribe(audio, language=self.language, **WHISPER_OPTIONS)
        return "".join(s.text for s in segments).strip()

    def transcribe_timed(self, audio: np.ndarray) -> list[tuple[float, float, str]]:
        """16 kHz mono float32 -> Whisper's segments as (start, end, text), seconds from the
        start of `audio`, each span from its first word's start to its last word's end
        (word_timestamps; word_span). listen labels the speaker per segment group
        (speak_speakers), and the label's rules are about seconds of speech
        (docs/DESIGN_REMOTE_DAEMON.md 12.7, third amendment): without word timing the spans are
        padded, a 0.3 s "Yes." came back as 0.0 to 2.0 s."""
        segments, _info = self._whisper.transcribe(audio, language=self.language, word_timestamps=True,
                                                   **WHISPER_OPTIONS)
        return [word_span(s) for s in segments]

    def embed(self, audio: np.ndarray) -> np.ndarray:
        """16 kHz mono float32 -> the unit-norm speaker embedding (SpeakerEmbedder)."""
        if self._speaker is None:
            raise RuntimeError("the speaker model is not loaded")
        return self._speaker.embed(audio)

    def release_reply_memory(self, what: str) -> None:
        """After each reply's processing (DECISION (Frank, 2026-12-05), docs/gpu-memory-diagnosis-20261205.md):
        log PyTorch's peak reserved GPU memory since the last release (the reply's speaker and
        mood passes, and any synthesis since the previous reply), then hand its unused cached
        blocks back to the driver (torch.cuda.empty_cache), so Whisper (CTranslate2, its own
        allocator) can use them, and start a new peak. Logged so a call shows the per-reply peak."""
        import torch
        peak = torch.cuda.max_memory_reserved(0) / 2**20
        t0 = time.perf_counter()
        torch.cuda.empty_cache()
        ms = (time.perf_counter() - t0) * 1000
        torch.cuda.reset_peak_memory_stats(0)
        log.info("gpu memory after %s: peak reserved since the last release %.0f MiB; empty_cache in %.1f ms, then allocated %.0f MiB, "
                 "reserved %.0f MiB", what, peak, ms, torch.cuda.memory_allocated(0) / 2**20,
                 torch.cuda.memory_reserved(0) / 2**20)

    def mood_scores(self, audio: np.ndarray) -> dict[str, float]:
        """16 kHz mono float32 speech -> the mood model's raw arousal, dominance and valence (speak_mood.MoodModel)."""
        if self._mood is None:
            raise RuntimeError("the mood model is not loaded")
        return self._mood.score(audio)
