# Turn taking: a model end of turn

Status 2026-12-05: the end of turn and its continuation (section 4) are built,
with the ear-open beep on a continuation (4.4) and the kept tail after his last
word (4.5).
Barge-in (section 5) is deferred by Frank's decision. The extended rule for
the overstay (section 3.5) was measured offline and is not built.

This document covers turn taking in the speak daemon (`speak-telegram` on
patrick).
- **End of turn (built).** A small model, Smart Turn v3.2, predicts from the
  owner's voice that he has finished. A confident "finished" ends the turn
  after 1.0 s of silence instead of today's fixed 2.0 s, and speech that
  resumes within the old 2.0 s window continues the same turn.
- **Barge-in (deferred).** Real speech from the owner stopping playback.
  Section 5 records why it is not built.

Companion documents, referenced and not repeated:
- `docs/DESIGN_REMOTE_DAEMON.md` section 14 (latency: the 2.0 s silence wait
  and the rejected early Whisper) and section 15 ("let me interrupt").
- `docs/DESIGN_INTERRUPT.md` (the watch while Angie speaks, the echo gate in
  8.1, pump health in 8.2, and foovox's echo technique in 9).

## 1. Owner decision

**DECISION (Frank, 2026-12-05, call).** Frank reverses the decision of
2026-12-02 to "stick with turns", which is recorded in DESIGN_REMOTE_DAEMON.md
14.8. That earlier decision kept the 2.0 s silence wait fixed and turns
strictly alternating. Two changes replace it:
1. A model predicts the end of his turn. When it is confident, Lester answers
   after a short beat; when it is not, the wait stays up to 2.0 s.
2. Barge-in. While Lester speaks, real speech from Frank stops playback and
   flips to listening, keeping what he said. A cough, another voice in the
   room, or Lester's own echo must not trigger it.

His stated basis: a wrong end-of-turn guess must cost nothing, because he
keeps talking and Lester yields.

**DECISION (Frank, 2026-12-05, call): what is built.** After the measurements
of section 3, Frank decided:
1. **Build the early end of turn** with Smart Turn v3.2 on the CPU. It scores
   once, 1.0 s into a silence, and ends the turn if p is at or above 0.95. The
   2.0 s silence rule stays as the ceiling. A low score changes nothing.
2. **A wrong early end loses nothing.** The ear stays open after a
   model-ended turn. Speech that starts within 2.0 s of his last word
   continues the same turn: Lester's reply is not played, and Claude gets his
   continued words (section 4.3).
3. **Do not build speech barge-in.** It is deferred, because the voiceprint
   cannot verify on 1 s of speech and room sound would cause about 53 false
   stops per playback hour (section 3.4). "hold on" and "let me interrupt"
   stay exactly as they are.
4. **Measure the overstay**, then measure an extended rule offline on the same
   clips with real call noise. Build it only if its false-end rate is at or
   under about 3% of replies; otherwise build only items 1 to 3. The result is
   section 3.5: no variant met 3%, so only items 1 to 3 are built.

Constraints Frank set with it: the model runs on the CPU and adds nothing
meaningful to GPU 0; no new packages; no precision change to any model; no
fallback, so a model load failure stops the daemon at startup instead of
reverting to the 2.0 s rule.

This is a decision, not a measured property of the system. Section 3 holds the
measurements; section 4.3 is how the design makes a wrong guess cost nothing.

## 2. The system today (verified at commit 99b46fd)

**The capture.**
- The capture, `TelegramLink._capture` (speak_telegram.py:1624-1662), feeds
  32 ms blocks at 16 kHz to a Silero `VADIterator`. It is built by
  `silero_vad_factory` (speak_telegram.py:424) with threshold 0.5,
  `min_silence_duration_ms = silence_seconds*1000` and `speech_pad_ms=300`.
- The capture returns on the VAD's end event. `silence_seconds` is 2.0 on
  every call today.
- `_SileroVad.silence()` (speak_telegram.py) gives the silence the end
  event is counting, as (start sample, samples so far). The capture
  (`_capture`) already reads it after every block for its "capture: ..." log
  line.

**The incoming audio.** Incoming call frames are queued only while
`_listening` or `_watching` is set (speak_telegram.py:652). `record` and
`play_watched` both empty the queue before they start (:1616-1617, :1502-1503). So
anything the owner says between the end of one capture and the start of the
next op is dropped today.

**The listen.**
- `_listen` (speak_telegram_daemon.py:1009) runs:
  1. the capture;
  2. Whisper (`_capture`, :992);
  3. the queued chime;
  4. the speaker label;
  5. mood;
  6. the reply clip.
- `converse` (:1204) is `_speak` then `_listen`.

**The watch.** `_Watcher` (speak_telegram.py:174) runs during
`play_watched` (:1482).
- It cuts the owner's audio into VAD utterances, which end after 0.4 s of
  quiet.
- It keeps a 0.5 s pre-roll.
- It records each utterance as a `watch_candidate` event (`_candidate`,
  :252).
- It sends only an utterance of 0.3 to 2.0 s after a leading pause of at
  least 0.8 s (DESIGN_INTERRUPT.md 4.4) to Whisper for the command phrases.

**The cut.** A command cuts playback through `_cut` and `_stream_cut`
(:1543, :1550), which records `playback_cut`.

**After "let me interrupt".**
- `_speak` returns the interruption built by `_interrupted`
  (speak_telegram_daemon.py:909). It holds `command: "interrupted"`, `during`,
  `cut_index`, `sentence_count`, `cut_sentence` and `unspoken`.
- `converse` then calls `_listen_after_interrupt` (:919), and
  `_interrupt_reply` returns the interruption with his words.

The continuation in section 4.3 reuses this whole path.

**Packages.** `onnxruntime` 1.31.0 is already installed: uv.lock has it as a
dependency of faster-whisper. `transformers` is already a daemon dependency.
Smart Turn's inference needs no new package.

## 3. Measurements (offline, 2026-12-05)

Script: `scripts/turn_taking_experiment.py`, run on the Mac's CPU in the repo
`.venv`. Results: `bench/results-turn-taking-20261205/`, which holds numbers
only, with no audio and no words.

### 3.1 Data

- **Reply clips.** 734 kept reply clips (DESIGN_REMOTE_DAEMON.md 12.8), copied
  read-only from patrick. They span 2026-12-02 19:00Z to 2026-12-05 18:52Z.
  - The set used is the 404 clips on authenticated calls not labelled "not
    Frank" or "mixed".
  - 15 of those came from calls with too little non-speech to build a noise
    bank, and 4 had no speech for the VAD. That leaves **385 replies**.
  - 1,505 mid-reply pauses: median 0.19 s, p90 0.70 s, p99 1.34 s.
  - Replies with a pause of at least 1.0 s: **52, 13.5%**.
- **Call events.** 132,075 `call-event` log lines from Loki, 2026-11-05 to
  2026-12-05: 767 calls and 48.1 hours of playback.
- **Voiceprint.** The installed voiceprint set: prints `healthy` and `cold`.

**Not synthetic, with one exception.** A kept clip runs from the first word
to the last. The 2.0 s silence that ended the real capture is not kept
(speak_speakers.py:781-865). The replay therefore pads each clip with that
call's own non-speech:
- 0.5 s before (the pre-roll);
- 2.5 s after.

The padding is built from blocks the VAD scored under 0.1 in that call's
clips. A second run pads with digital zeros instead (`--tail zeros`). The two
runs agree within 1 point (section 3.2).

### 3.2 End of turn

**Method.** Each clip is replayed through the daemon's VAD, with the same
settings as `_capture`. At the moment a silence first reaches the beat, Smart
Turn scores the capture so far (its last 8 s).
- **False end:** a score at or over the threshold in a pause that speech
  resumes after.
- **Early true end:** the same at the final silence.
- **Saved:** 2.0 s minus the wait, over replies without a false end.

All replies, 385 (call-noise padding):

| beat | threshold | replies with a false end | 95% CI | true ends caught early | mean saved |
|---|---|---|---|---|---|
| 0.5 s | 0.95 | 10.4% | 7.7-13.8% | 58.6% | 0.88 s |
| 0.6 s | 0.95 | 8.1% | 5.7-11.2% | 59.3% | 0.83 s |
| 0.6 s | 0.98 | 3.9% | 2.4-6.3% | 38.4% | 0.54 s |
| **0.8 s** | **0.95** | **4.7%** | **3.0-7.3%** | **59.1%** | **0.71 s** |
| 0.8 s | 0.90 | 5.2% | 3.4-7.9% | 67.4% | 0.81 s |
| 1.0 s | 0.95 | 2.1% | 1.1-4.0% | 60.2% | 0.60 s |
| 1.0 s | 0.98 | 0.5% | 0.1-1.9% | 37.9% | 0.38 s |

Replies with a pause of at least 1.0 s, 52:

| beat | threshold | replies with a false end | 95% CI | mean saved |
|---|---|---|---|---|
| 0.8 s | 0.95 | 25.0% | 15.2-38.2% | 0.34 s |
| 1.0 s | 0.95 | 15.4% | 8.0-27.5% | 0.30 s |
| 1.0 s | 0.98 | 3.8% | 1.1-13.0% | 0.08 s |

The zero-padding run at 0.8 s / 0.95: 5.0% false ends (CI 3.3-7.6%) and
0.82 s saved.

**The true-end score at a 0.8 s beat:**
- p10 0.27;
- p25 0.87;
- median 0.974.

So about a quarter of real ends are scored "not finished". Those wait the full
2.0 s, exactly as today.

**Reading.**
- Smart Turn separates most of Frank's ends from his pauses.
- His long thinking pauses, the 13.5% with a pause of 1 s or more, are where
  it errs. At any useful setting about one in four or five of those replies
  sees a false end.
- That is why section 4.3 makes a false end lose no words.

**Setting built (Frank's decision, section 1): beat 1.0 s, threshold 0.95.**
- 2.1% of replies see a false end (CI 1.1-4.0%), about 1 in 48.
- 60% of turns end 1.0 s sooner.
- The mean saving is 0.60 s per reply (0.64 s in the section 3.5 run, which
  also credits the overstays it ends), less Smart Turn's 76 ms on patrick.
- The 0.8 s beat saves 0.11 s more per reply at more than twice the false
  ends (4.7%).

The full grid (beats 0.1 to 1.0 s, thresholds 0.5 to 0.98, both subsets, both
paddings) is in `end_of_turn-*.json`.

### 3.3 Cost on the CPU

Smart Turn v3.2 CPU, measured with one intra-op thread on 8 s of audio:

| host | features + model, median | p95 | memory added |
|---|---|---|---|
| patrick (i5-9600K, host venv, not the container) | 76.0 ms | 82.5 ms | +59 MB RSS |
| Mac M1 Pro | 49 ms | 54 ms | not comparable (peak RSS includes the imports) |

The model is `pipecat-ai/smart-turn-v3`, file `smart-turn-v3.2-cpu.onnx`:
- revision f766f81d3cfdf7737ac64aad813d91bbfd56bf93;
- sha256 2bb02631…967e4f;
- 8.68 MB, int8, BSD-2-Clause.

It runs once per silence that reaches the beat, about 1.3 times per reply. It
uses nothing on GPU 0.

### 3.4 Barge-in: what the daemon hears while Lester speaks

**The kept data.** These counts come from the `watch_candidate` events. They
hold VAD utterances during playback: length and leading pause, but no audio.

| | |
|---|---|
| Utterances during playback | 7,864 in 48.1 playback hours |
| Utterance length, p25 / median / p75 / p90 | 0.27 / 0.88 / 2.03 / 3.62 s |
| Share of playback that is VAD speech, per call over 1 min (542 calls) | median 0.4%, p75 4.7%, p90 21.5%, max 61% |
| Calls over 1 min with no utterance at all | 109 (20%) |

**Would-be barge-ins.** Applying the barge-in rule that was considered (leading
pause of at least 0.8 s, speech of at least L) to the same events:

| L | per playback hour | per call, playback minutes: median / p75 / p90 | calls with none |
|---|---|---|---|
| 0.5 s | 73 | 0 / 1.19 / 3.91 per min | 51% |
| 1.0 s | 53 | 0 / 0.75 / 2.69 per min | 58% |
| 1.5 s | 39 | 0 / 0.56 / 1.93 per min | 64% |
| 2.0 s | 29 | 0 / 0.35 / 1.54 per min | 68% |

None of these were attempts to interrupt. Barge-in did not exist, and Frank
interrupted with the command phrases only. So the counts measure the false-stop
exposure as the room behaved, and they are concentrated in a minority of
calls.

The 70 utterances transcribed while debug was on were mostly short:
- "Thank you." (27), Whisper's usual output on noise;
- "Okay", "Sorry", "So", "All right";
- a few garbled phrases.

**Echo.**
- The near-zero median speech share argues against Lester's voice coming back
  systematically.
- Utterance onsets show no peak at a fixed delay after playback starts.
- But no audio from during playback is kept anywhere. The high-share calls
  cannot be attributed to Frank, to the room, or to echo.
- Echo is therefore **not measurable** from kept data. DESIGN_INTERRUPT.md 8.1
  is the measurement, and it has not been run.

**The speaker check on short snippets.** The production WavLM embedder (CPU)
scored windows of Frank's labelled speech and of the "not Frank" clips
against the prints:

| window | Frank at or above REJECT 0.80 | "not Frank" at or above 0.80 |
|---|---|---|
| 0.5 s (n 801 / 66) | 14% | 2% |
| 1.0 s (n 690 / 38) | 60% | 39% |
| 1.5 s (n 611 / 31) | 82% | 48% |
| 2.0 s (n 556 / 17) | 91% | 65% |

- At 1.0 s, a voiceprint gate would stop 40% of Frank's own barge-ins and
  still pass about 4 in 10 other windows.
- The "not Frank" set is small and was itself labelled by this embedder at
  chunk level, so its other-voice rate is not a reliable measure. Another
  voice in the room cannot be measured from kept data.
- A voiceprint gate on barge-in is therefore not workable; this is one of the
  reasons barge-in is deferred (section 5).

### 3.5 The overstay, and an extended rule for it

**The overstay.** The VAD can keep hearing "speech" after his last word (line
noise, breath, room sound), so the 2.0 s silence starts late. Each kept clip
(first word to last, by Whisper) was joined to the capture line logged just
before it was saved, which gives the VAD's speech length and its final
silence. Overstay = the VAD's speech, pre-roll included, minus the pre-roll
and the clip. Ear open after the last word = overstay + final silence.

316 clips joined (30 calls, 2026-12-02 19:59 to 2026-12-05 11:44, the same
authenticated "Frank" set):

| quantile | p10 | p25 | p50 | p75 | p90 | p95 | p99 |
|---|---|---|---|---|---|---|---|
| overstay | 0.16 s | 0.20 s | 0.24 s | 0.33 s | 0.90 s | 1.66 s | 3.35 s |
| ear open after his last word | 2.18 s | 2.22 s | 2.26 s | 2.35 s | 2.92 s | 3.68 s | 5.37 s |

| ear open longer than | replies | share |
|---|---|---|
| 2.5 s | 49 | 15.5% |
| 3.0 s | 31 | 9.8% |
| 4.0 s | 10 | 3.2% |
| 5.0 s | 4 | 1.3% |

- 14 of the 30 calls have a reply with the ear open over 3 s.
- Every capture line reads "ended after 2.02s of silence": the long waits are
  the VAD holding on after the last word, not the silence rule. At the time
  of this measurement the audio after his last word was not kept, so what
  held the VAD could not be heard afterwards; section 4.5 now keeps it.
- The overstay replies are not the noisy ones: their calls' median noise floor
  is -60 dBFS against -45 dBFS for the rest.
- The p50 overstay of 0.24 s is mostly the VAD's own `speech_pad_ms` of 0.3 s.

**The extended rule.** Item 1 scores only inside a silence the VAD has found,
so it cannot end a turn the VAD still hears as speech. The extended rule also
scores at every whole 1.0 s of a "quiet run", where a block counts as quiet
when Silero's probability is under 0.5, or (variants) when its level is more
than d dB under the reply's median speech level. Scores are at least 0.3 s
apart; threshold 0.95.

Replay on 389 replies with call-noise padding, the same rng and clips as
section 3.2. 21 replies had a VAD that did not end inside the 2.5 s tail
(replayed overstays):

| rule | false ends | rate | 95% CI | early true ends | mean saved | replayed overstays ended | scores per reply |
|---|---|---|---|---|---|---|---|
| **item 1 (built)** | **8** | **2.1%** | **1.0-4.0%** | **246** | **0.64 s** | **10 of 21** | **1.18** |
| quiet = Silero under 0.5 | 14 | 3.6% | 2.2-5.9% | 273 | 0.68 s | 9 | 2.15 |
| also 25 dB under speech | 17 | 4.4% | 2.7-6.9% | 270 | 0.69 s | 10 | 2.18 |
| also 20 dB under speech | 20 | 5.1% | 3.4-7.8% | 271 | 0.70 s | 9 | 2.21 |
| also 15 dB under speech | 18 | 4.6% | 2.9-7.2% | 274 | 0.72 s | 9 | 2.25 |

**Result.** Every variant is over the 3% bar Frank set, for at most 0.08 s
more saved per reply, and none ends more of the replayed overstays than item 1
does. Under his decision the extended rule is not built. Item 1 alone already
ends 10 of the 21 replayed overstays, because the model's score at the 1.0 s
beat of a silence the VAD does find ends the turn before the noise matters.

Rows: `overstay.json`, `overstay-rows.json`, `extended.json`,
`extended-rows.json` (numbers only).

## 4. End of turn

### 4.1 The model check inside the capture

`TelegramLink._capture` keeps its loop. Where it reads `vad.silence()` after
each block, one step is added.
- **When:** the current silence first reaches `SPEAK_END_OF_TURN_BEAT`
  seconds. That is once per silence, because a block at or over the VAD
  threshold ends the silence and resets it.
- **What:** the link scores the blocks captured so far with the turn model
  (section 4.2): the last 8 s, zero-padded at the front.
- **p at or above `SPEAK_END_OF_TURN_THRESHOLD`:** the capture returns now,
  exactly as on the VAD's end event. The audio is all blocks so far, and the
  "capture: ..." log line says `ended by the turn model (p P)` where the
  silence rule's says `ended after Zs of silence`. The link then opens
  the continuation (section 4.3).
- **p below the threshold:** nothing changes. The capture waits for the VAD's
  2.0 s end event or for speech, as today.

The score runs synchronously on the request thread (76 ms on patrick).
Frames keep queueing in `_incoming` meanwhile and are read on the next loop
pass, so no audio is lost.

`max_seconds`, `start_timeout_seconds` and the 2.0 s `silence_seconds` keep
their meaning. Every turn capture gets the model check (listen, converse,
call, play_clip, the final play_set item, and the capture after an interrupt
or a continuation): `SpeakService._listen` passes `turn=self.end_of_turn`.
`enrol_voice` passes `turn=None`. Its 45 s capture ends after 4 s of silence
and is a recording, not a turn.

A scorer failure propagates out of the capture as an error of the op. There is
no fallback to the 2.0 s wait.

### 4.2 The turn model is an engine

`Engines` (speak_engines.py:150) gains the turn model, loaded in
`Engines.load` with the others.
- **Download:** `huggingface_hub.hf_hub_download` at the pinned revision of
  section 3.3, into the `speak_models` volume (docker-compose.yml:39).
- **Session:** an onnxruntime session with `CPUExecutionProvider`, one
  intra-op and one inter-op thread, `ORT_SEQUENTIAL`.
- **Features:** `transformers.WhisperFeatureExtractor(chunk_length=8)`.
- **Call:** `Engines.turn_end(audio) -> float` returns the sigmoid
  probability. It is the inference in pipecat's `inference.py` (BSD-2),
  inlined with attribution.
- **Warm-up:** one call on 8 s of zeros at load. A load failure stops the
  daemon, like every engine (CLAUDE.md "Rules": failures raise).

The link receives the scorer as it receives `_vad_factory`, so link tests
inject a stub.

### 4.3 The continuation: a false end loses nothing

A false end is speech that resumes after the model ended the turn.
- The design gives that speech exactly the treatment today's 2.0 s wait gives
  it: speech that starts within 2.0 s of the start of the silence continues
  the turn.
- Speech that starts later starts a new turn, as today. The owner loses no
  words, and the turn still ends on the same rule.

**Mechanism.** It uses only the link's existing queue and flags.
1. **Keep listening.** When the model ends a capture, the link records the
   continuation: the monotonic time the final silence began (`t_quiet`), the
   capture's last 0.5 s of frames, and the capture's `silence_seconds` as
   the window. `_listening` stays set, so frames keep queueing with their
   arrival time (the frame handler in `_start`). The 0.5 s kept is the
   silence before the end, since the beat is longer; the continued words'
   own lead-in comes from the queued frames, which start at the model end.
   - The queue is bounded: frames stop queueing `silence_seconds +
     max_seconds` after `t_quiet`.
   - The continuation ends with the call (`_ended`).
2. **The next voiced op resolves it first** (`resolve_continuation`). That is
   `speak`, `converse`, `listen`, `play_clip`, a `play_set` item or
   `enrol_voice`, right after its call check and before `_take_turn`. It runs
   a fresh VAD (the capture's `silence_seconds`) over the queued frames.
   - **Wait out the window.** It reads frames until one arrived after
     `t_quiet + silence_seconds`, or until that time has passed with the queue
     empty: playback never starts inside the window.
   - **No speech start within the window:** the continuation is dropped, the
     ear closes, the queue is emptied as today, and the op runs normally.
   - **A speech start within the window:** the turn continued. The op plays
     nothing.
   - **Another session's op** (the floor passed to a session other than the
     one whose listen it was) drops it at once, unread: his words were for
     the session that listened, and today's ear would have closed.
   - `play`, `play_watched`, `watch_for` and a new `record` raise while a
     continuation is open, so no path can play over it unresolved. The
     captured chime (`queue_cue`) is exempt: it marks the end it follows.
3. **What a continued turn returns.** The op returns the interruption of
   section 15, built by `_interrupted`:
   - `command: "interrupted"`;
   - `during: "before_playing"`, a new value of `during` beside
     `DURING_PLAYING` and `DURING_HELD` (speak_protocol.py:212);
   - `cut_index: 1` and `unspoken`, the whole text it was given;
   - his continued words, labelled like any reply.

   Those words come from `_listen_after_interrupt`. Its capture starts on the
   queued frames (pre-roll included) without the ear-open beep, then reads
   live frames. It is an ordinary capture, so it has the model check and can
   itself open a continuation.
4. **`listen` with a continued turn** returns his continued words as its
   reply. It plays no beep; there is nothing unspoken.
5. **A clip** (`play_clip`, or a `play_set` item without an intro) is not
   played. The reply is an interrupt at 0.0 s of the clip, marked `continued`
   (`REPLY_CONTINUED`), with his words. A `play_set` item with an intro
   returns the intro as unspoken, as in 3.

The client renders these as "[his turn continued before this was played;
nothing was spoken; he has the turn]" and "[his turn continued before the
N s clip was played; it was not played; he has the turn]". The protocol
version is unchanged: an older client renders them as an interrupt.

**What a false end still costs** (consequences of the design, not
measurements):
- Claude receives the words up to the pause and composes a reply that is
  never played.
- The continued words reach Claude when its next voiced op arrives. If Frank
  finishes before Claude's first reply is ready, his words wait until it is.
- Claude may act on the partial instruction before that next op arrives.
- The captured chime plays at the false end, while he is still mid-thought.

### 4.4 The ear-open beep on a continuation

**DECISION (Frank, 2026-12-05, call).** His cue that he has been cut off is
the "heard you" chime. When he keeps talking through it and the daemon
catches the continuation (4.3), the daemon tells him the ear is open again by
playing the existing ear-open beep: the same high beep (880 Hz, 0.2 s,
`ear_open_pcm` in speak_telegram_daemon.py) that already means "listening". No
new sound. What he hears on a wrong early end: chime, he keeps talking, beep.

**Mechanism.** `resolve_continuation` takes the cue from the daemon. On a
speech start within the window, after setting the carried frames, it queues
the beep with `_queue_cue` (the same path as the chime) and records
`turn_continued` with `ear_open_beep_ms`. It does not wait for the beep to
finish. `_listen_after_interrupt` then captures without a beep of its own, as
before.

**Why the beep cannot be taken for his speech or end his capture** (from the
code):
- `_queue_cue` does not empty `_incoming` and `_listening` stays set, so his
  frames keep queueing while the beep plays.
- The resumed capture starts on the carried frames, which hold his speech
  start, so it is already in speech. An echo of the beep could only read as
  more speech: it could lengthen the capture, never start or end one.
- Silero's probability on the beep itself, measured in the venv through the
  16 kHz VAD at gain 1.0, 0.3 and 0.1: at most 0.013, against the 0.5
  threshold.
- Not covered: unlike an ordinary `record`, which empties the queue after its
  cue, the resumed capture keeps whatever echo of the beep returns from his
  phone, and that audio goes on to Whisper, the speaker label, mood and the
  kept clip. The phone's echo cancellation should remove it; whether it does
  is not measured. A tail or kept clip of a continued turn is where to hear it.

**Exactly once.** Only the speech-start branch of `resolve_continuation`
queues it, and that branch clears the continuation, so a second op finds none.
A dropped continuation plays no beep. Tests: `TestEndOfTurn` in
tests/test_speak_telegram.py (one 0.2 s beep, his words during it kept, none
on a second resolve or a drop) and `TestContinuedTurn` in tests/test_hold.py.

**When it plays (a consequence of 4.3, not a measurement).** The beep plays
when the continuation is resolved, which is when Claude's next voiced op
arrives, not the instant he resumes. On the call of 2026-12-05 12:26 the next
ops arrived 8.4 s and 3.6 s after the two model ends. `turn_continued` carries
`detected_ms`, from the start of the silence to the beep, so the live delay
is measured.

### 4.5 The tail after his last word (diagnostic)

Section 3.5 found the ear open more than 3 s after his last word on about 10%
of replies, with the VAD still reporting speech. To make the cause audible,
every kept reply clip also keeps its tail. This changes nothing about how a
turn ends.

- **What is kept.** The capture's audio from the end of his last transcribed
  word (the last Whisper segment's end, word timestamps) to the end of the
  capture, as `tails/<clip>.wav` (16 kHz mono 16-bit) in the reply clips
  directory. The subdirectory keeps the tails out of tools that read `*.wav`
  in the clips directory.
- **The VAD trace.** The link keeps Silero's probability for every 32 ms block
  of the capture (`last_capture_vad`, trimmed with the audio to the
  pre-roll). Over the tail, each block is `speech` (p at or above 0.5),
  `hold` (between 0.35, the VAD's end threshold, and 0.5: it neither starts
  nor ends speech) or `quiet` (under 0.35). Consecutive blocks are joined into
  runs.
- **Sidecar.** The clip's .json gains `tail`: `file`, `seconds`, `vad_block`,
  `vad_threshold`, `vad_end_threshold`, `vad` (the runs as `[state, from_ms,
  to_ms]`) and `vad_probs` (per block, 3 decimals).
- **Log.** Per capture, logger `speak.daemon`: `reply tail: Xs after his last
  word, VAD speech 0-420 ms, hold 420-610 ms, quiet 610-2620 ms`. The
  `reply_clip_saved` event carries `tail_seconds` and `tail_vad`.
- **Retention.** The same `ReplyClips` store and its one 500 MB cap: a tail
  counts toward the cap and is pruned with its clip, oldest first.
- **Size.** 32 KB per second of tail. At the 3.5 median of about 2.3 s of ear
  open after his last word (the tail adds the VAD's trailing speech to the 2 s
  silence) and about 250 replies a day, that is about 19 MB a day, so the
  shared cap holds a few days fewer of clips than before.

## 5. Barge-in: deferred

**DECISION (Frank, 2026-12-05, call): speech barge-in is not built.** Playback
stops on the owner's voice only through the command phrases, exactly as
before: "hold on" holds, "let me interrupt" gives him the turn
(DESIGN_REMOTE_DAEMON.md section 15), and "continue" resumes.

The reasons, from section 3.4:
- **The voiceprint cannot verify on 1 s of speech.** At 1.0 s, 60% of Frank's
  own windows reach the 0.80 reject score and 39% of "not Frank" windows do
  too. A gate there would stop 4 in 10 of his own barge-ins and still pass
  about 4 in 10 other voices.
- **Room sound would stop Lester about 53 times per playback hour.** That is
  the count of utterances of 1.0 s or more after a 0.8 s pause during the
  48.1 playback hours of call events, none of which was an attempt to
  interrupt.
- **Echo is not measured.** No audio from during playback is kept, and the
  DESIGN_INTERRUPT.md 8.1 echo gate has not been run.

The measured rule that was considered (cut on 1.0 s of VAD speech after a
0.8 s pause, words kept through `_listen_after_interrupt`) is in this
document's history at commit 0aa4e98.

## 6. Settings

All three are required, with no defaults, set in docker-compose.yml like the
others (CLAUDE.md, "Daemon configuration"). Startup validates them and refuses
a bad value.

| Setting | Value | Meaning |
|---|---|---|
| `SPEAK_END_OF_TURN_MODEL` | `pipecat-ai/smart-turn-v3@f766f81d3cfdf7737ac64aad813d91bbfd56bf93:smart-turn-v3.2-cpu.onnx` | The turn model: repo, revision and file |
| `SPEAK_END_OF_TURN_BEAT` | `1.0` | Seconds of silence before the model is asked, from 0.1 up to below the default listen `silence_seconds` (2.0) |
| `SPEAK_END_OF_TURN_THRESHOLD` | `0.95` | The model's probability at or above which the turn ends; above 0, at most 1 |

The model spec must name a 40-hex commit revision and an `.onnx` file
(`parse_turn_model`, speak_engines.py). A listen whose own `silence_seconds`
is at or under the beat never reaches the model: the VAD ends it first.

The continuation window is the listen's `silence_seconds` (2.0). It is not a
setting of its own.

## 7. Logging for live verification

Each item is one `call-event` (link `_event`, speak_telegram.py:609), so it
reaches Loki. Words are in an event only while debug is on
(DESIGN_INTERRUPT.md 4.7).

| Event | Fields | What it verifies |
|---|---|---|
| `end_of_turn` (each silence that reached the beat) | `p`, `beat_ms`, `threshold`, `decision` (`end` or `wait`), `infer_ms`, `speech_ms` | Live score distribution and model latency |
| `turn_continued` (a continuation's speech start) | `gap_ms` (from `t_quiet`), `op` (the op that resolved it), `ear_open_beep_ms` (the beep queued, 4.4), `detected_ms` (from `t_quiet` to the beep) | **The live false-end rate**: `turn_continued` / `end_of_turn` with `decision: end`. Offline: 2.1% of replies |
| `continuation_dropped` | `waited_ms` (time the op waited for the window), `op`, `own`, `reason`: `no_speech`, `other_session`, `call_ended` (the call ended with it open), or `op_failed` (the op that resolved a continued turn failed before hearing it; the next op drops it) | That playback waited for the window; how often another session's op dropped one. With `turn_continued`, every model end is accounted for |
| `end_of_turn` with `decision: error` | `error`, `beat_ms` | A scorer failure; the op fails with it |
| `reply_clip_saved` (existing) | adds `tail_seconds` and `tail_vad` (4.5) | What held the ear open after his last word |

Log lines (speak_telegram.py, logger `speak.telegram`):
- `capture: Xs of speech, first speech Ys after the ear opened, ended by the
  turn model (p P) after Zs of silence (beat 1.0, threshold 0.95, N ms;
  silence_seconds 2.0)`: a model end.
- `capture: turn model p P after Zs of silence, under 0.95: waiting (N ms)`: a
  low score; the turn goes on to the silence rule.
- `capture: ... ended after Zs of silence (silence_seconds S)`: the silence
  rule, worded as before.
- `end of turn: his speech continued Gs after the silence began; detected Ds
  after it, the ear-open beep (N ms) queued; OP hears the rest and plays
  nothing` and `end of turn: no speech within 2.0s of the
  silence; OP runs (waited N ms)`.
- At startup: `end-of-turn model SPEC loaded from PATH; warm-up p P in N ms`
  and the engines-ready line with `turn=SPEC on the CPU`.

A chime echo or a breath right after a model end can read as a speech start
inside the window. Lester's reply is then not played, and if the resumed
capture hears no speech he waits up to the start timeout (45 s) in silence
before the low cue. `turn_continued` with a small `gap_ms` and no words in the
reply is the sign to look for.

The time saved is the existing measure (DESIGN_REMOTE_DAEMON.md 14.4): the
capture line's "ended by the turn model ... after Zs" or "ended after Zs of
silence" over the replies of a day.

## 8. Order of work

1. **Built: the end of turn and the continuation (section 4).**
   - Unit tests with a stub turn model and the scripted VAD: an end at the
     beat, a low score that waits, one score per silence, a scorer failure
     that propagates, a continuation that resumes, one that is dropped, one
     dropped unread for another session, and playback refused over an open
     continuation. Service tests for each op's continued reply, settings
     validation, and the client's wording.
2. **After the deploy, read section 7** for a day of calls: the live
   `end_of_turn` score distribution and `infer_ms`, and `turn_continued`
   against `decision: end`, compared with section 3.2's 2.1%.
3. Barge-in stays deferred (section 5).

## 9. What does not change

- One STT, one TTS, one VAD (CLAUDE.md "Rules"). The turn model is not a
  second VAD: it runs only inside a silence the VAD has already found.
- The 2.0 s silence remains the end of every turn the model does not end.
- The command phrases ("hold on", "continue", "let me interrupt"), holds,
  quiet hours, the opener, cues, speaker labels, mood and reply clips.
- Nothing new runs on GPU 0.
