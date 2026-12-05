# Design: the speak daemon moves to patrick; every computer runs a thin client

Written 2026-10-15. Status: approved and built on 2026-10-15 (branch
`telegram-only`). The image is built on patrick; the container has not been
started. Owner decisions made at build time (full precision, CUDA 12.6, the
patrick deploy directory) are folded into the sections below and listed in
section 10.

Labels used throughout:
- **Owner decision** (2026-10-15 unless dated otherwise): decided by the owner.
  It is a decision, not a claim about how anything behaves today.
- **Decision**: decided in this design, with the reason.
- **Verified**: observed directly on 2026-10-15, by reading code (file:line)
  or by a read-only command on patrick or this Mac.
- **Measured**: a timing taken on 2026-10-15, with how it was taken.
- **Estimate**: not measured. The reasoning is given.
- **Unverified, read before build**: a claim about a library that has not been
  read yet. Per the workspace's System Modification Protocol it is a build
  check, not a design element.

Companion documents, referenced for provenance, not repeated here:
`docs/DESIGN_TELEGRAM_CALL.md` (the outbound call and its spike quirks) and
`docs/DESIGN_INBOUND_CALL.md` (the proposed inbound call). The inbound design
was written for the current layout (a Unix socket and a lock on one host). If
it is built, it has to be rebased onto the TCP protocol and the daemon-held
lock described here.

## 1. What changes

**Owner decisions:**
1. The `speak-telegram` daemon moves to patrick (192.168.86.31) and becomes
   the heavy side. It holds the Telegram login and the call, plus TTS
   (Kokoro) and STT (Whisper) on patrick's GPU. CUDA builds replace the MLX
   builds.
2. Audio is Telegram only. A client machine uses no local audio, no mic and
   no GPU. (The removal of the Mac audio path is already done in the working
   tree; section 2.)
3. Each computer runs only a thin MCP client that talks to the daemon on
   patrick over the LAN.
4. **No authentication, on purpose.** Any agent on any computer on the LAN
   can reach the daemon and hold a spoken conversation with the owner: place
   a call, speak, listen and receive the transcript. That is the capability
   the owner wants. The LAN is the trust boundary.
5. The daemon runs as a Docker container on patrick: docker compose,
   `up --build -d`, like the other services there. It reaches the GPU through
   the NVIDIA container runtime. The Telegram credentials stay in a
   git-ignored `.env` that is passed to the container.
6. **One container holds every dependency the speak service needs, and all
   of it is built from this repo.** The daemon loads its own Whisper
   large-v3-turbo. It does not call the existing `whisper-service` on
   patrick.
7. The daemon shares the RTX 3060 that runs `whisper-service` today (GPU0).
8. **Retire `whisper-service` on patrick once the new daemon is verified
   working.** This is the last cutover step (section 9). Superseded in part by
   the owner decision of 2026-10-16 (section 11): the daemon now serves
   `whisper-service`'s HTTP API on port 9000 itself.
9. **Silero VAD runs on the CPU**, not the GPU.

Before and after:

```
TODAY (one Mac; working tree, section 2)
  speak_server.py (one per Claude Code session)          speak-telegram (launchd, one per Mac)
    Kokoro (MLX), Whisper (MLX), audio lock (flock)  ─ Unix socket ─>  Telethon + py-tgcalls + ntgcalls
    tools, call expectation, quiet hours, cues                         the call, 10 ms pump, Silero VAD (CPU)

AFTER
  speak_server.py (thin; one per session, any LAN computer)   speak-telegram container (patrick, GPU0)
    MCP tools, per-session call expectation  ── TCP, LAN ──>  audio lock, tool logic, quiet hours, cues
    no numpy, no torch, no audio                               Kokoro + Whisper on CUDA, Silero on CPU
                                                               Telethon + py-tgcalls + ntgcalls, pump
                                                                 └── Telegram servers ──> owner's phone
```

## 2. The current split (Verified)

The baseline is the repo's **working tree** on 2026-10-15, on branch
`telegram-only`, not a commit. The last commit is 1347ee0, and Telegram-only
(Owner decision 2026-10-15) is uncommitted on top of it:
- Staged deletions: `speak_audio_worker.py`, `tests/test_speak_audio_worker.py`,
  `docs/AUDIO_LIFECYCLE_AUDIT.md` and `docs/PORTAUDIO_REINIT_NOTES.md`.
- Unstaged edits: `speak_server.py` (807 lines), `speak_tone.py`,
  `speak_telegram.py`, `speak_telegram_daemon.py`, `pyproject.toml`
  (`sounddevice` dropped), `CLAUDE.md` and two test files.

The line numbers below are for the working tree. If those edits change before
they are committed, the line numbers move with them.

### 2.1 speak_server.py: the MCP process, one per Claude Code session

- **Telegram only.** The module docstring states that all audio goes over the
  call and there is no local mic or speaker path (`speak_server.py:1-5`).
  Without a connected call, speak, listen and converse raise
  "`<tool>` needs a connected Telegram call (call state is ...); place one
  with the call tool" (`speak_server.py:92-107`).
- **Engines.** `Engines.load` loads Kokoro through `mlx_audio` and warms both
  models in a background thread: one Kokoro "Ready." and one second of
  silence through `mlx_whisper` (`speak_server.py:162-196`). Its settings are
  `SPEAK_WHISPER_MODEL`, `SPEAK_KOKORO_MODEL`, `SPEAK_VOICE`, `SPEAK_SPEED`,
  `SPEAK_LANGUAGE`, `SPEAK_ACK_TEXT` (removed 2026-10-16) and `SPEAK_QUIET_HOURS`
  (`speak_server.py:54-62`).
- **Audio lock.** There are two layers:
  - `_CrossProcessLock` takes `flock(LOCK_EX)` on `~/.algolearn-speak/audio.lock`
    and writes a JSON sidecar naming the holder (`speak_server.py:209-285`).
  - `_SerializingLock` puts a `threading.Lock` in front of it and counts this
    process's waiters (`speak_server.py:288-353`).

  `status()` documents that `waiting` counts only the caller's own process
  (`speak_server.py:786-789`). The lock spans processes on one host only.
- **The call expectation.** `_call_expected` and `_call_generation` are
  per process (`speak_server.py:76-80`).
  - `_require_call` runs under the lock at the start of each tool. If the
    daemon reports `connected`, the session sets its expectation and goes
    ahead.
  - A call ended by `hang_up` (end reason `hung_up`, same generation) clears
    the expectation.
  - Otherwise an expected call that is gone raises "Telegram call ended
    during ...; call back", and no expectation raises "needs a connected
    Telegram call" (`speak_server.py:92-107`, `85-89`).
  - `_guard_call` re-checks the call state after the work and raises with
    any captured transcript (`speak_server.py:110-132`).
  - `_after_capture` (removed and then restored 2026-10-16, for the rising chime) keeps the words when the owner hangs up right after
    speaking (`speak_server.py:446-457`).
- **TTS.** `_speak_impl` collects every Kokoro sentence chunk and then plays
  them as one buffer through `telegram.play` (`speak_server.py:395-423`,
  `361-363`). Synthesis therefore finishes before any of it is heard.
- **STT.** `_listen_impl` works in this order (`speak_server.py:426-443`):
  1. It sends the ear-open cue with the daemon's `record` op, and the daemon
     returns 16 kHz float32 (`speak_server.py:385-392`).
  2. It plays the ear-closed cue.
  3. Only then does it transcribe with `mlx_whisper`, in this process.
  4. It plays the ack: a rising chime plus Kokoro saying "Processing."
     (Owner decisions 2026-10-16: step 2 is removed, and step 4 keeps only
     the rising chime; the spoken ack and `SPEAK_ACK_TEXT` are gone.)
     (`speak_server.py:370-374`).
- **Call.** `_call_sync` takes the lock and runs these checks in order:
  quiet hours, daemon not running, already connected, then the greeting
  length (≥ 6 s, measured on the synthesized audio). Only then does it call
  `telegram.call(audio, 24000)`. If the call is answered, it listens under
  the same lock hold (`speak_server.py:502-541`). `_hang_up_sync` always
  clears the expectation (`speak_server.py:544-553`). (Amended by owner
  decision 2026-10-23: the daemon's `call` now checks already connected
  first, then quiet hours, so a connected call is "already connected" at
  any hour.)
- **Debug and status.** `call_debug` and `set_call_debug` go to the daemon
  without the lock (`speak_server.py:723-762`). `status()` returns
  `{busy, current_tool, waiting, call}` and never raises
  (`speak_server.py:774-796`).
- **Error mapping.** `_run` turns `TimeoutError`, `RuntimeError` and
  `ValueError` into `ToolError` with the message
  (`speak_server.py:565-578`).
- **Imports.** `speak_server` imports `numpy`, `speak_telegram`,
  `speak_telegram_daemon` and `speak_tone` (`speak_server.py:42-48`).
  `speak_telegram` imports `ntgcalls` at module load
  (`speak_telegram.py:42`), so the speak server loads ntgcalls although it
  never uses it.
- **Result suffix.** Every speak, listen and converse result ends with
  `\n(audio: telegram)` (`speak_server.py:82`). A permission rule in the
  owner's `~/.claude/settings.json` keys on that text: it treats approvals
  the owner speaks on a call as the owner's approval.

### 2.2 speak_telegram_daemon.py: the daemon and its client

Telegram-only changed only the module docstring here (`speak_telegram_daemon.py:24`).

- **Framing.** A 4-byte big-endian header length, a JSON header, then
  `payload_len` raw bytes. Each connection carries one request and one
  reply (`speak_telegram_daemon.py:78-92`, docstring `9-17`).
- **Ops.** `ping`, `state`, `debug`, `set_debug`, `call`, `play`, `record`,
  `hang_up` (`speak_telegram_daemon.py:174-206`). `state`, `debug` and
  `set_debug` never touch the audio lock or the call loop.
- **Single instance.** The daemon holds `flock` on `<socket>.lock`, and the
  socket is mode 0600 (`speak_telegram_daemon.py:226-239`).
- **Restart on audio failure.** After replying with
  `answered but audio failed to connect`, the daemon exits 1 so that
  launchd restarts it (`speak_telegram_daemon.py:171-172`, `246-250`,
  `381-392`). Every exit path goes through `os._exit`
  (`speak_telegram_daemon.py:396-400`).
- **Credentials.** `load_env` parses `TELEGRAM_*` from the repo's `.env`
  *file* (`speak_telegram_daemon.py:60-61`, `351-358`).
- **Client.** `TelegramClient` opens a fresh socket per request, each op
  with its own reply budget.
  - A stalled daemon becomes a `RuntimeError`, never a `TimeoutError`
    (`speak_telegram_daemon.py:269-346`).
  - A missing socket reads as `NOT_RUNNING` (`speak_telegram_daemon.py:294-300`).

### 2.3 speak_telegram.py: the call

- **Opener, then raw frames.** The greeting is written as a 48 kHz WAV and
  played as the opener file. The stream then switches to
  `ExternalMedia.AUDIO` (`speak_telegram.py:180-194`, `415-506`). A greeting
  shorter than `OPENER_MIN_SECONDS` = 6 s raises (`speak_telegram.py:52`,
  `187-188`).
- **Pump.** The 10 ms pump sends one frame every 10 ms, silence when idle,
  and runs on the link's asyncio loop thread (`speak_telegram.py:240-241`).
  When it falls more than 50 ms behind, it resets its clock instead of
  bursting, and records a `pump_stall` event (`speak_telegram.py:56`,
  `587-624`).
- **VAD.** Silero runs on the CPU and is preloaded at link start
  (`speak_telegram.py:197-218`, `282-284`). Capture uses threshold 0.5, a
  0.5 s pre-roll, and 32 ms blocks downsampled from 48 kHz to 16 kHz
  (`speak_telegram.py:57`, `671-718`). The VAD runs on the socket handler
  thread that called `record`, not on the asyncio loop.
- **caffeinate (macOS only).** While a call is connected, the link runs
  `caffeinate -i -w <pid>`. This is still present in the working tree
  (`speak_telegram.py:232`, `239`, `253`, `393-396`, `475`).

### 2.4 Already removed (Verified, working tree; not changed by this design)

- `speak_audio_worker.py` and its tests.
- `sounddevice`, along with the `SPEAK_INPUT_DEVICE`, `SPEAK_OUTPUT_DEVICE`
  and `SPEAK_SAVE_DIR` settings (`CLAUDE.md` configuration table,
  `pyproject.toml` diff).
- The Mac route.
- `docs/AUDIO_LIFECYCLE_AUDIT.md` and `docs/PORTAUDIO_REINIT_NOTES.md`.

## 3. patrick today (Verified, read-only commands, 2026-10-15 ~13:00 PDT)

| Fact | Value |
|---|---|
| CPU / RAM | Intel i5-9600K, 6 cores; 62 GB RAM. Load average 1.16 / 1.27 / 1.32 |
| OS / TZ | Ubuntu 24.04.4, kernel 7.0.0-38; `America/Los_Angeles` (`timedatectl`) |
| GPUs | 2× GeForce RTX 3060, 12288 MiB each, compute capability 8.6 |
| Driver | 580.178.04 (the loaded module matches), reports CUDA 13.0 |
| GPU0 (bus 01:00.0) | 3857 MiB used, 8051 MiB free, 0 % util. One process: `whisper-service` (uvicorn, pid 2871), 3848 MiB |
| GPU1 (bus 03:00.0) | 3037 MiB used, 8873 MiB free, **99 % util, 168 W / 170 W**. One process: `train_kronos.py` in container `kronos_f5_gbpusd_rg_ft_s42`. That container and `aimodels-trainer-p` both reserve `DeviceIDs ["1"]` |
| Docker | 29.4.2, Compose v5.1.3. Runtimes `nvidia` and `runc`; **the default runtime is `nvidia`** (`/etc/docker/daemon.json`). `nvidia-container-toolkit` 1.19.1 |
| GPU in containers | Already works: `whisper-service` (GPU0) and the Kronos trainer (GPU1) run CUDA processes in containers. No setup step is needed |
| Firewall | `ufw` inactive |
| Port 8765 | Nothing listening (`ss -ltnu`) |
| Suspend | No suspend entries in the 30-day journal. Default target `multi-user.target`; GNOME AC sleep is `'nothing'` |
| ffmpeg | Not installed on the host (the image installs its own, section 7) |

**The existing Whisper service on GPU0 (Verified):**
- Container `whisper-service`, compose project `whisper-service`, on port
  9000, with `restart: unless-stopped` and a reservation of `count: 1` GPU
  (it lands on GPU0).
- Source: `algolearn/scratch/whisper-service/`, outside this repo.
- Model: faster-whisper **`large-v3`** (not turbo), fp16, greedy decoding,
  English.
- API: `POST /` takes raw 16 kHz int16 PCM and returns `{"text"}`.
  `GET /health` also exists.
- VRAM: 3848 MiB.
- Use: its log shows **no `POST /` requests in the last 72 h**. Its only
  known caller is `scratch/voice-claude/livekit_agent.py`.

Owner decision 6 rules it out as a dependency, and Owner decision 8 retires it.

**Other GPU tenants (Verified, read in docs):**
- `lan/inventory.md:60-61` says that `llama-server` (disabled today) splits a
  model across both GPUs at ~9 GB each.
- `live/algolearn-ai-models/CLAUDE.md:55-58` records an owner decision of
  2026-10-12: GPU0 is retired from training and "goes to whisper-service and
  the new image-gallery manager". GPU1 is the patrick training GPU.

## 4. The new split

### 4.1 Modules (in the repo's existing nouns)

| Module | Today (working tree) | After |
|---|---|---|
| `speak_server.py` | MCP tools, engines, the two-layer lock, call expectation, tool logic | **Thin MCP client.** Keeps the tool definitions and docstrings, `_run`, and the per-session `_call_expected` / `_call_generation`. Imports only `mcp`, `anyio` and `speak_protocol`: no numpy, no torch, no ntgcalls |
| `speak_telegram_daemon.py` | Unix-socket server, `TelegramClient` | **The daemon:** TCP server and the audio lock. It also takes the tool logic moved from `speak_server`: `_speak_impl`, `_listen_impl`, `_synthesize`, `_call_sync`, `_hang_up_sync`, `_require_call`, `_guard_call`, `_after_capture`, quiet hours, `_plain`, `_ack`, `_cue`. That logic calls `TelegramLink` directly instead of over IPC. `TelegramClient` moves to `speak_server.py` and speaks TCP |
| `speak_engines.py` | (`Engines` is in `speak_server.py:162-196`) | `Engines`, moved: Kokoro and Whisper on CUDA (section 6) |
| `speak_telegram.py` | `TelegramLink` | `caffeinate` removed (section 5). Silero stays on the CPU, as today |
| `speak_protocol.py` | (inside `speak_telegram_daemon.py`) | **New module, justified:** the framing (`send_msg` / `recv_msg`), the op names, and the outcome and state strings (`ANSWERED`, `NOT_ANSWERED`, `CONNECTED`, `END_HUNG_UP`, ...). The client needs these strings without importing `speak_telegram`, which loads ntgcalls at import (`speak_telegram.py:42`). It uses the stdlib only. `speak_telegram.py` imports its constants from it, so each string is still defined once |
| `speak_tone.py` | cue synthesis | Unchanged; used by the daemon only |

### 4.2 Protocol over TCP

**Decision: keep the existing framing and one connection per request, over
a TCP stream.** The framing in `speak_telegram_daemon.py:78-92` does not
depend on the transport. It moves to `speak_protocol.py` unchanged, and
`MAX_HEADER_BYTES` and `MAX_PAYLOAD_BYTES` stay as bounds.

- **Address:** the daemon listens on `0.0.0.0:8765` on patrick (host
  networking, section 7). The client reads `SPEAK_DAEMON`
  (`192.168.86.31:8765`) and has no default. An unset or malformed value
  fails at startup, per the workspace's no-fallback rule.
- **Open to the LAN by design (Owner decision 4).** There is no
  authentication and no TLS. Any agent on any LAN computer that has the thin
  client can call the owner and hold a spoken conversation. This is the
  intended capability.
- **Two reply messages for the tool ops.** Tool ops wait for the audio lock
  inside the daemon. A request can wait in that queue for any length of
  time, as it can today on `flock` (`speak_server.py:240`).
  - The daemon sends `{"ok": true, "phase": "started"}` the moment it holds
    the lock, then the final reply.
  - The client waits for `started` with no timeout, as today's queue never
    rejects.
  - TCP keepalive is on in both directions, so a dead peer is detected.
  - After `started`, the client applies a budget (below). An overrun raises
    `RuntimeError` "daemon did not reply", never a `TimeoutError`, so it is
    never mistaken for listen's "no speech detected". This is the rule in
    `speak_telegram_daemon.py:283-287` today.
- **Ops:**

| Op | Request fields | Lock | Reply |
|---|---|---|---|
| `ping` | none | no | `{}` |
| `status` | none | no | `{busy, current_tool, waiting, call: {state, generation, end_reason}}` |
| `speak` | `text`, `expect_generation` | yes | `{seconds, expect?}` |
| `listen` | `max_seconds`, `silence_seconds`, `start_timeout_seconds`, `expect_generation` | yes | `{text, expect?}` |
| `converse` | `text` + listen fields + `expect_generation` | yes | `{text, expect?}` |
| `call` | `greeting`, `override_quiet_hours` + listen fields + `expect_generation` | yes | `{outcome, text?, expect?}` |
| `hang_up` | none | yes | `{outcome, expect: null}` |

  `expect` is present only when the session's expectation changed: a string
  key, or `null` to clear. An error reply carries it too when it changed. The
  key is `"<boot id>:<call generation>"`; the boot id is random per daemon
  process, because generations restart at 0 after a restart and a key from
  before it must never match a new call.
| `debug` | `lines` | no | as today (`speak_telegram_daemon.py:181-186`) |
| `set_debug` | `enabled` | no | as today (`speak_telegram_daemon.py:187-192`) |

  `play`, `record` and `state` are retired as wire ops. Audio never crosses
  the LAN; only text does.

  Errors come back as `{"ok": false, "error", "kind"}`, with `kind` one of
  `timeout`, `value`, `call_ended` or `runtime`. The client re-raises
  `timeout` as `TimeoutError` (no speech), `value` as `ValueError` (short
  greeting, empty text) and the others as `RuntimeError`. The exception
  types a tool sees stay as they are today (`speak_server.py:565-578`).
- **Client budgets after `started`.** Each one guards against a stalled
  daemon. None of them limits behavior.

  | Op | Budget |
  |---|---|
  | speak | `60 + len(text)/5` s. Speech runs about 15 characters per second, so this gives 3× slack |
  | listen | `start_timeout + max_seconds + 60` |
  | converse | the speak budget plus the listen budget |
  | call | `RING_TIMEOUT_SECONDS (60) + CONNECT_GRACE_SECONDS (30) + len(greeting)/5 + listen budget` |
  | hang_up | 20 s (`QUICK_REPLY_TIMEOUT_SECONDS`, `speak_telegram_daemon.py:52`) |
- **A client that disconnects mid-request** (a closed session, a cancelled
  tool) does not cancel the daemon's work. The op finishes and its reply is
  discarded. This is today's behavior too: the worker thread in `_run`
  cannot be cancelled (`speak_server.py:565-570`). Exception added in
  Release 2 (docs/DESIGN_INTERRUPT.md section 5.2): a cancelled tool call
  closes its socket, and a hold whose client has left ends at once and
  releases the lock; the call stays connected (owner decision 2026-10-16).
- **Protocol version (added in Release 2):** every request carries
  `protocol` = `PROTOCOL_VERSION`; the daemon refuses `ping` and tool ops
  with a missing or different version and serves `status`, `debug` and
  `set_debug` to any client (CLAUDE.md, Protocol).
- **Identity and the switch of session (protocol 3, owner decisions
  2026-10-20):** every tool op also carries `session_id` (generated once per
  client process) and `project` (the basename of the client's working folder
  at startup); a missing or empty one is refused before the lock like a
  missing version. The daemon keeps the last session that played audio on
  the current call; a `speak`, `listen` or `converse` from another session
  is preceded by a two-beep switch cue and the project name, spoken, and its
  reply carries `switched_from`. The call's caller is its first turn, and a
  new call starts fresh. CLAUDE.md, "Switch of session", has the rules.

### 4.3 The audio lock lives in the daemon

**Decision:** one lock, in the daemon process, replaces `_SerializingLock`
and `_CrossProcessLock`. It is a FIFO ticket lock: a `threading.Condition`
with a deque of waiters, plus `current_tool` and the holder's peer address.
- **Why FIFO:** today's ordering comes from the kernel queueing on `flock`
  (`speak_server.py:240`), and a bare `threading.Lock` promises no
  fairness.
- **Waiter count:** every session on every computer queues in one place, so
  `status().waiting` counts every waiting caller. Today it counts only the
  caller's own process (`speak_server.py:786-789`).
- **Removed:** `~/.algolearn-speak/audio.lock`, its sidecar, and the CLAUDE.md
  advice to run tests with a scratch `HOME` because of that lock.

### 4.4 The per-session call expectation

**Decision: the expectation stays per session, in the client, and the check
runs in the daemon under the lock.** The rule that a later drop raises in
every session that talked on the call needs memory per session
(`speak_server.py:76-80`, `92-107`). The thin client keeps `_call_expected`
and `_call_generation`. With every tool op it sends `expect_generation`: its
key, or `null`.

Under the lock, the daemon applies `_require_call`'s rules to that value:

| Call state | What happens |
|---|---|
| `connected` | The op proceeds. The reply carries the `expect` key the session now holds |
| Ended by `hang_up` (`end_reason == hung_up`), key matches | The reply tells the client to clear its expectation. The op raises the no-call error below |
| Not connected, generation given | A `call_ended` error: "Telegram call ended during <tool>; call back ...". The client clears its expectation, as `_call_ended_error` does today (`speak_server.py:85-89`) |
| No call, no expectation | `RuntimeError` "<tool> needs a connected Telegram call (call state is ...); place one with the call tool". The message is unchanged from today |

`_guard_call` and `_after_capture` move into the daemon with their logic
unchanged. They read `link.state()` directly instead of over IPC.

**Decision:** every speak, listen and converse result still ends with
`\n(audio: telegram)`. The permission rule in the owner's settings matches
on that text (section 2.1).

### 4.5 Tool mapping

| Tool (signature unchanged) | Client does | Daemon does |
|---|---|---|
| `speak(text)` | `speak` op; returns `spoke for Ns\n(audio: telegram)` | lock → call check → `_plain` → Kokoro (all chunks) → `link.play` → guard |
| `listen(max, silence, start_timeout)` | `listen` op | lock → call check → ear-open cue + `link.record` → ear-closed cue → Whisper → ack (chime + "Processing.") → guard. Since owner decisions 2026-10-16: ear-open cue + `link.record` → Whisper → rising chime → guard (no ear-closed cue, no spoken ack) |
| `converse(text, ...)` | `converse` op | speak then listen, one lock hold |
| `call(greeting, override_quiet_hours, ...)` | `call` op; sets its expectation from the reply | lock → quiet hours (daemon clock, `TZ=America/Los_Angeles`) → already connected → Kokoro greeting and the ≥ 6 s check → `link.call` → on `answered`, the listen above in the same hold. Outcomes and check order are as in `speak_server.py:502-541`, except that already connected now comes before quiet hours (owner decision 2026-10-23) |
| `hang_up()` | `hang_up` op; always clears its expectation (`speak_server.py:552`) | lock → `link.hang_up()` |
| `status()` | `status` op; never raises | no lock; busy, current_tool, waiting, call |
| `call_debug(lines)` / `set_call_debug(enabled)` | as today | as today, no lock |

**`status()` shape (Decision):** `{busy, current_tool, waiting, call}`, as
today (`speak_server.py:780-796`).
- `call` is `none`, `ringing`, `connected`, or `error: <reason>`.
- When the client cannot reach the daemon, `call` is
  `daemon unreachable: <error>` (today it is `daemon not running`).
- `current_tool` becomes `"<tool> (<peer ip>)"`.

**Daemon not reachable (Decision):**
- Every tool except `status`, `call_debug` and `set_call_debug` raises
  `RuntimeError` "speak daemon at <addr> is not reachable: <error>".
- `call_debug` and `set_call_debug` return
  `{"daemon": "unreachable: <error>"}` (today `{"daemon": "daemon not running"}`,
  `speak_telegram_daemon.py:329-334`).

### 4.6 Opener and raw-frame pump

These are unchanged: the 6 s opener file, the 1 s tail, the switch to raw
frames, the 10 ms pump that never bursts, and teardown on every failure
(`speak_telegram.py:415-506`, `587-643`). On Linux these spike quirks are
**not yet verified**; section 9 re-tests them.

**Decision: inference never overlaps outgoing speech.** Today the daemon
process runs only VAD. After the move, Kokoro and Whisper run in the same
process as the pump's asyncio loop. The Python parts of their work (misaki
and spaCy G2P, faster-whisper's decode loop) compete with the pump for the
GIL. The current sequence already keeps them apart:
- speak synthesizes every chunk before playing any of it
  (`speak_server.py:414-422`);
- `link.play` blocks until the queue drains (`speak_telegram.py:650-667`);
- Whisper runs only after the ear-closed cue has played
  (`speak_server.py:435-438`). (Owner decision 2026-10-16 removed the
  ear-closed cue, the chime and the ack; Whisper now runs right after the
  capture, with nothing queued to play, so the pump still sends only
  silence. Owner decision later on 2026-10-16: the rising chime is back,
  queued only after Whisper has the transcript.)

So while models run, the pump sends only silence frames. The move keeps that
order as a rule.

**Superseded for Kokoro during speak (owner decision 2026-10-16):** speak now
synthesizes each segment while earlier ones play; the greeting is still
synthesized whole, and Whisper still never overlaps outgoing speech. See
`docs/DESIGN_STREAMED_SPEECH.md`.

**Amended again for Silero and Whisper (owner decision 2026-10-16, Release 2
of `docs/DESIGN_INTERRUPT.md`, built in the working tree, not deployed):**
while speak plays, and while the owner holds it, the daemon watches the
owner's audio for "hold on" and "continue". Silero VAD runs during playback,
and Whisper runs during playback on short candidate utterances only (2 s or
less, after a pause). Verified locally on the Mac (CPU, not patrick's CUDA):
CTranslate2 releases the GIL while it transcribes; the live pump-stall check
is section 8.2 of that document. The greeting, the cues and `listen` are
unchanged.

Silero VAD stays on the CPU (Owner decision 9). It runs during capture, when
the pump is sending silence, as it does on the Mac today. Section 9 re-tests
on Linux whether a stall among silence frames is harmless. The pump's
`pump_stall` events (`speak_telegram.py:619-623`) record any stall on every
call.

## 5. What this design deletes

These are additions to what Telegram-only already removed (section 2.4).
- From `speak_server.py`:
  - `Engines` and the MLX imports;
  - `_CrossProcessLock`, `_SerializingLock` and the lock paths;
  - the tool logic, which moves to the daemon (section 4.1).
- `mlx-whisper` and `mlx-audio` from the dependencies.
- `caffeinate` in `speak_telegram.py` (the lines in section 2.3) and
  `tests/fake_caffeinate`. It is macOS only, and patrick does not suspend
  (section 3).
- `launchd/com.algolearn.speak-telegram.plist`, the Unix socket, its `.lock`
  file and `SPEAK_TELEGRAM_SOCKET`.

  **Decision:** on patrick, the TCP bind is the single-instance guard. A
  second daemon gets `EADDRINUSE` on 8765, and compose's fixed
  `container_name` refuses a second container.
- In `CLAUDE.md`: the launchd install steps and the Unix-socket and
  `audio.lock` text, plus the MLX model defaults. These are rewritten to
  match this design in the same change.

## 6. GPU, models and VRAM

### 6.1 Which GPU

**GPU0, pinned with `device_ids: ["0"]`** (Owner decision 7). The verified
state supports this:
- GPU1 is not free. A Kronos training run holds it at 99 % util and 168 W of
  170 W, and it is the patrick training GPU.
- GPU0 is idle (0 % util) with 8051 MiB free, and the owner has assigned it
  to services, not training.

### 6.2 Model packages

**TTS: `kokoro==0.9.4`** (hexgrad's reference PyTorch package).
- Today: `mlx-audio` with `mlx-community/Kokoro-82M-bf16`, voice `af_heart`.
- After: `KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device="cuda")`,
  voice `af_heart`.
- Why:
  - The Kokoro-82M weights and voices are the same, in their reference
    implementation, so the voice stays the same.
  - G2P is the same: `misaki[en]` 0.9.4 is already locked in `uv.lock`.
  - It runs on torch, which Silero needs anyway, so there is one tensor
    stack.
  - `kokoro-onnx` with `onnxruntime-gpu` was rejected: it adds a second GPU
    runtime for an 82M model.
- **Unverified, read before build:** the `KPipeline` constructor arguments
  (`repo_id`, `device`) and `split_pattern` in 0.9.4.

**STT: `faster-whisper==1.2.1`** (CTranslate2).
- Today: `mlx-whisper` with `mlx-community/whisper-large-v3-turbo`.
- After: model `large-v3-turbo`, `device="cuda"`, `compute_type="float32"`
  (Owner decision 2026-10-15: both models at full precision),
  `beam_size=1`, `language="en"`, `vad_filter=False`.
- Why:
  - It is the same model as today (Owner decision 6).
  - faster-whisper is already proven on this card by `whisper-service`
    (Verified, section 3).
  - Greedy decoding matches `mlx_whisper.transcribe`'s default.
  - VAD has already run before Whisper sees the audio, so `vad_filter` is
    off.
- **Unverified, read before build:**
  - that 1.2.1 maps `large-v3-turbo` to a CTranslate2 conversion (its
    `utils._MODELS` table);
  - which CUDA and cuDNN major versions the matching `ctranslate2` wheel
    needs.

**VAD: `silero-vad==6.2.1` on the CPU** (Owner decision 9). It runs in the
daemon, unchanged from `speak_telegram.py:197-218`.
- Each 32 ms block is a tiny model, so moving it to the GPU would add a copy
  and a kernel launch per block for no gain.
- The code is unchanged, so there is nothing new to verify.

**Torch: `torch==2.14.0`** from the PyTorch CUDA 12.6 wheel index on Linux,
PyPI on macOS (`[tool.uv.sources]` with a platform marker).
- Driver 580.178.04 supports CUDA ≤ 13.0 (Verified).
- Verified at build: 2.14.0 has no cu128 build; the cu126 `manylinux_2_28`
  wheel is locked in `uv.lock`. One CUDA major (12) in the process, shared
  with CTranslate2.

**Settings.**
- New defaults: `SPEAK_KOKORO_MODEL` becomes `hexgrad/Kokoro-82M` and
  `SPEAK_WHISPER_MODEL` becomes `large-v3-turbo`.
- These two, plus `SPEAK_VOICE`, `SPEAK_SPEED`, `SPEAK_LANGUAGE`,
  `SPEAK_ACK_TEXT` (removed 2026-10-16) and `SPEAK_QUIET_HOURS`, move to the daemon's compose
  `environment`.
- The client reads only `SPEAK_DAEMON`.

**Daemon startup order (Decision):**
1. Load and warm the engines, as `speak_server.py:179-182` does today.
2. Preload Silero.
3. Connect Telegram.
4. Bind port 8765.

So a refused connection always means "not ready or not running", never
"running without models". A load failure exits non-zero, with no partial
service, and compose restarts the container.

### 6.3 VRAM budget on GPU0

| Component | VRAM | Basis |
|---|---|---|
| whisper-service (existing, large-v3 fp16), until it is retired | 3848 MiB | **Measured** (nvidia-smi, 2026-10-15) |
| CUDA context, daemon process (one per process, shared by torch and CTranslate2) | ~300–500 MiB | **Estimate**: typical for an Ampere card with torch's kernels loaded |
| Whisper large-v3-turbo, fp32 (809 M parameters) | ~3.8–4.5 GB | **Estimate**: ~3.2 GB of weights (809 M × 4 bytes) plus ~0.6–1.3 GB of CTranslate2 buffers for a 30 s window with greedy decoding |
| Kokoro-82M, fp32 | ~0.5–0.8 GB | **Estimate**: ~0.3 GB of weights (82 M × 4 bytes) plus torch's caching allocator for one sentence |
| Silero VAD | 0 | On the CPU (Owner decision 9) |
| **Daemon total** | **~4.6–5.8 GB** | Estimate (the sum of the rows above) |
| **GPU0 during cutover** (both running) | **~8.5–9.7 GB of 12.0 GB used** | 3.85 GB measured + the daemon estimate |
| **GPU0 after whisper-service is retired** | **~4.6–5.8 GB used; ~6.2–7.4 GB free** | Daemon estimate only. That free memory is for the planned image-gallery manager |

Section 9 replaces every estimate here with a measurement:
`nvidia-smi --query-compute-apps` after warm-up and after a 60 s listen.

## 7. Deployment on patrick

The daemon is a compose service, built and started on patrick from this repo
with the `patrick` docker context (owner decision 2026-10-15; no deploy
directory on patrick): `docker --context patrick compose up --build -d`.
Compose reads the git-ignored `.env` from the repo directory and passes it
via `env_file`; `.dockerignore` keeps it out of the image. The
workspace deployment rules apply: always rebuild, never copy files into a
container, never `down` first, and never run tests or interpreters inside
the running container. Every build, restart and stop is an owner action,
approved per change.

Files added to the repo (Owner decision 6: every dependency comes from this
repo):

**`Dockerfile`**
- Base image: `nvidia/cuda:12.6.3-runtime-ubuntu24.04`, the CUDA major of
  the torch cu126 wheel. CTranslate2 needs cuBLAS 12 and cuDNN 9; both come
  from the `nvidia-cublas-cu12` and `nvidia-cudnn-cu12` pip packages torch
  installs, put on `LD_LIBRARY_PATH` so the loader finds them whatever the
  import order.
- apt installs `ffmpeg`, `espeak-ng` and `tzdata`. py-tgcalls plays the
  opener file through ffmpeg (`docs/DESIGN_TELEGRAM_CALL.md`, section 9).
  Kokoro's out-of-vocabulary G2P needs espeak-ng, and the daemon refuses to
  start without it. Without tzdata, glibc silently runs `TZ` as UTC; the
  daemon also resolves `TZ` with `zoneinfo` at startup and refuses to start
  when it does not resolve.
- Python 3.12 comes from `uv` (the repo's tool), via
  `uv sync --locked --extra daemon`.
- The entrypoint is `speak-telegram`.

**`docker-compose.yml`**
- Service `speak-telegram`, with `container_name: speak-telegram` and
  `restart: unless-stopped`.
- `network_mode: host`. **Decision:** the call's WebRTC media is UDP, and
  host networking avoids a second NAT layer in front of ICE. With it, the
  daemon binds 8765 on patrick's LAN address directly.
- `env_file: .env` with `TELEGRAM_API_ID`, `TELEGRAM_API_HASH`,
  `TELEGRAM_SESSION` and `TELEGRAM_CALL_TARGET`.
  - `.env` is already git-ignored (Verified, `.gitignore`).
  - It is also listed in a new `.dockerignore`, so it is never baked into
    an image layer.
- `environment`:
  - `TZ=America/Los_Angeles`, set in compose as the IB bots do (workspace
    `CLAUDE.md`, "IB bot timezone");
  - the `SPEAK_*` model and quiet-hours settings from section 6.2.
- `deploy.resources.reservations.devices`: `driver: nvidia`,
  `device_ids: ["0"]`, `capabilities: [gpu]`.
- Volume `speak_models:/root/.cache/huggingface`, so the models download
  once, not on every rebuild.
- `stop_grace_period: 30s`. A hang-up (≤ 10 s) and a disconnect (≤ 5 s)
  finish before SIGKILL. This carries over the plist's `ExitTimeOut`.

**Code changes that support the deployment**
- **`load_env`** reads the four `TELEGRAM_*` values from the process
  environment, which compose fills from `.env`. It still fails at startup
  and names any value that is missing (`speak_telegram_daemon.py:351-358`).
- **Audio failure ends the call attempt, not the daemon (2026-12-03).**
  `call` replies `answered but audio failed to connect: <error>`, the call is
  torn down (leave_call, phone.discardCall) and the daemon keeps running.
  It used to exit 1 after replying so `restart: unless-stopped` would
  restart it with fresh ntgcalls state; that cost a full model reload per
  media failure (2026-12-03 13:09 PT). The teardown already leaves
  py-tgcalls clean: `_connect_call` drops `_wait_connect` and
  `_p2p_configs` on the way out, and `leave_call` stops the ntgcalls
  connection or raises `NotInCallError` when ntgcalls already dropped it.
  `restart: unless-stopped` still covers crashes.
- **Logs** go to stdout and stderr. Alloy ships them to Loki and Grafana, as
  it does for every patrick container (`lan/inventory.md`, "Containers on
  patrick").

**pyproject split (Decision)**
- The base dependencies become only what the thin client needs: `mcp`, with
  `anyio` coming through mcp.
- An optional extra, `daemon`, holds `telethon==1.45.0`, `py-tgcalls==3.0.0`,
  `ntgcalls==3.0.2`, `torch==2.14.0`, `kokoro==0.9.4`, `misaki[en]==0.9.4`,
  the `en-core-web-sm` wheel, `faster-whisper==1.2.1`, `silero-vad==6.2.1`,
  `numpy` and `scipy`.
- A client computer runs `uv sync`, which installs no torch and no audio
  stack.
- The MCP registration command stays the same. The `speak` entry's `env` in
  `~/.claude.json` becomes `{"SPEAK_DAEMON": "192.168.86.31:8765"}`.

**Telegram pins on Linux**
- `ntgcalls` 3.0.2 publishes a `cp312-manylinux_2_28_x86_64` wheel
  (Verified, PyPI). `py-tgcalls` 3.0.0 and `telethon` 1.45.0 are pure Python
  (Verified, PyPI). Ubuntu 24.04's glibc is newer than 2.28.
- A wheel existing is not the same as private calls working on Linux. Every
  quirk in `docs/DESIGN_TELEGRAM_CALL.md` section 2 was seen on macOS only.
  The pins **need a re-test on Linux** before cutover (section 9).

**One login, one connection.** The Mac's launchd daemon and the patrick
container must never be connected at the same time, because both use the
same `TELEGRAM_SESSION`. Telegram is reported to invalidate an auth key that
is used from two places at once (`AuthKeyDuplicatedError` in Telethon).
**Unverified, read before build.** The cutover order treats it as true.

## 8. Expected latency effect

**Measured on this Mac** (M1 Pro, the repo venv, 2026-10-15). Each figure is
three warm runs on the 12.22 s greeting from the `call` tool's example, with
no audio device involved:
- Kokoro (MLX), full synthesis: **0.83–0.87 s** (1.15 s on the first run).
- Whisper large-v3-turbo (MLX), on the same 12.22 s at 16 kHz: **0.78–0.83 s**.
- Engine load and warm-up: **9.0 s**.

**Measured, LAN:** the ICMP round trip from this Mac to patrick, over 20
pings, averages **3.17 ms** (max 4.03 ms).

**Estimates for patrick.** These are not measured, because measuring would
have meant starting a GPU container.
- Kokoro-82M on an RTX 3060 (torch fp32): **~0.2–0.4 s** for the same 12 s
  of speech. An 82 M model is dominated by kernel launches. G2P runs on the
  CPU on both machines.
- faster-whisper large-v3-turbo fp32 on a 3060: **~0.5–1.0 s** for 12 s of
  audio: one encoder pass over a 30 s window plus 4-layer greedy decoding.
- Engine load at daemon start: **~15–40 s** (CUDA init plus loading models
  from the cache volume). The first start downloads the models and takes
  minutes.
- Wire cost per tool call: **~5–15 ms**, for one TCP connect plus a request
  and reply at about a 3 ms round trip. This estimate is built on the
  measured round trip. Audio no longer crosses any socket.

**Net per converse turn on a call (Estimate): about 0.6–1.2 s faster.**
- TTS saves about 0.85 − 0.3 s, and STT about 0.8 − 0.45 s.
- The wire adds about 10 ms.
- At the low end of the estimates it is no worse than today.
- The fixed parts are unchanged: the 6 s opener, the cues,
  `silence_seconds` of end-of-speech wait, and the "Processing." ack (ack removed 2026-10-16; the rising chime still plays after Whisper).
- An audio failure no longer restarts the daemon (section 7), so it costs
  no engine reload.

## 9. Build plan, checks and cutover

1. **Read-before-build checks.** Each one is resolved by reading code or a
   package index before writing the code that depends on it:
   - kokoro 0.9.4 `KPipeline` arguments;
   - faster-whisper 1.2.1's `large-v3-turbo` mapping, and the CUDA and cuDNN
     major versions of its `ctranslate2`;
   - torch 2.14.0 CUDA wheels (resolved: cu126, section 10);
   - the CUDA base image tag (resolved: `nvidia/cuda:12.6.3-runtime-ubuntu24.04`, section 10);
   - Telethon's behavior when one session is used from two places at once.
2. **Code, built on the Telegram-only working tree once it is committed:**
   - `speak_protocol.py` and `speak_engines.py`;
   - the daemon: TCP server, FIFO lock and the moved tool logic;
   - the thin `speak_server.py`;
   - the section 5 deletions;
   - `Dockerfile`, `docker-compose.yml` and `.dockerignore`;
   - the pyproject split and the `CLAUDE.md` update.
3. **Tests, in a local venv.** No test contacts Telegram or touches a GPU.
   - framing and ops over a localhost TCP socket, against a fake link and
     fake engines (carried over from `tests/test_speak_telegram_daemon.py`);
   - the expectation rules with `expect_generation`: drop, hang-up on
     request, already connected, no call (carried over from
     `tests/test_speak_server_telegram.py`);
   - FIFO order and `waiting` across several concurrent clients;
   - the client's two-message reply, its budgets and its error-kind mapping;
   - a client import test: `import speak_server` imports no numpy, torch or
     ntgcalls.
4. **Independent code review** (code-reviewer), then the owner's approval to
   build the image.
5. **Linux re-test on patrick, before cutover**, after an owner-approved
   `up --build -d`. Boot out the Mac daemon first (section 7). Check that:
   - the 6 s opener to raw-frame switch gives audio both ways;
   - the pump produces no sped-up audio, and `pump_stall` counts stay low,
     including while Whisper and Kokoro run between turns;
   - decline, no answer and an owner hang-up map to today's outcomes;
   - a restart after `answered but audio failed` recovers under compose;
   - host networking carries the media;
   - the VRAM of section 6.3 and the TTS and STT timings of section 8 are
     measured on the same 12.22 s greeting;
   - a three-turn converse works, and two sessions on two LAN computers can
     share one call.
6. **Cutover (owner actions):**
   1. On the Mac: `launchctl bootout gui/$(id -u)/com.algolearn.speak-telegram`.
   2. Start the container on patrick.
   3. Point each computer's `speak` MCP entry at `SPEAK_DAEMON` and
      reconnect its sessions.

   **Rollback:** stop the container
   (`ssh frankg@192.168.86.31 docker stop speak-telegram`), re-bootstrap the plist
   on the Mac, and check out the pre-change commit of this repo. The Mac's
   MLX venv is left in place until the owner retires it.
7. **Retire `whisper-service` (Owner decision 8, an owner action).** Do this
   only after step 6 is verified working:
   - Take it offline from its compose directory:
     `docker --context patrick compose down`, run in
     `algolearn/scratch/whisper-service/`. Taking a service offline is the
     one use of `down` the workspace rules allow.
   - Confirm with `nvidia-smi` that its ~3.8 GB on GPU0 is free.
   - `scratch/voice-claude/livekit_agent.py`, its only known caller, stops
     working at that point, until the daemon's HTTP whisper API (section 11)
     is deployed on the same port.

## 10. Build record (2026-10-15)

Owner decisions given with the build instruction, superseding the earlier
text of this design where they differ (the sections above are updated to
match):
- Both models at full precision: faster-whisper `compute_type="float32"`,
  Kokoro fp32. `Engines.load` refuses a Kokoro load in any other dtype.
- Only the speak daemon runs on GPU0; `whisper-service` is retired later by
  the owner.
- The Linux Telegram re-test of section 9 step 5 is skipped before the build.
- No new tests: the obsolete Mac-daemon and old-client tests are deleted;
  `tests/test_speak_telegram.py` remains.
- The daemon is deployed from the repo with the `patrick` docker context; the
  `.env` stays in the repo directory on the deploying computer, and there is
  no deploy directory on patrick.

Verified while building:
- torch 2.14.0 has no cu128 build; the cu126 wheel is used (section 6.2).
- `nvidia/cuda:12.6.3-runtime-ubuntu24.04` exists, and the image builds on
  patrick with `uv sync --locked --extra daemon`.
- kokoro 0.9.4 `KPipeline` takes `repo_id`, `device` and `split_pattern`.
  It swallows an espeak-ng load failure, which the daemon turns into a load
  error.
- faster-whisper 1.2.1 maps `large-v3-turbo` to
  `mobiuslabsgmbh/faster-whisper-large-v3-turbo`.

Not verified (they need the container running, an owner action): the Linux
call quirks, Telethon's behaviour with one session in two places, the VRAM of
section 6.3, the timings of section 8, and that torch's cuDNN 9 satisfies
CTranslate2 at run time.

## 11. HTTP whisper API on port 9000 (owner decision 2026-10-16)

The owner retired `whisper-service` and decided that the daemon serves its
API, so its clients need no change:
- A second listener in the daemon, on HTTP `0.0.0.0:9000` (stdlib
  `ThreadingHTTPServer`): `POST /` takes raw 16 kHz mono int16 PCM and returns
  `{"text"}`; `GET /health` returns `{"status":"ok","model","device"}`. The
  status codes, bodies and content types are those of the old FastAPI service.
- It reuses the loaded Whisper engine: no new model, container or setting.
- Every transcription queues in the same FIFO audio lock as the tool ops, so
  inference never overlaps call audio; a request may wait a conversational
  turn.
- The port binds after Telegram connects, with 8765.

Differences from the old service (Decision): `/health` reports the model the
daemon actually runs (`large-v3-turbo` fp32, not `large-v3` fp16);
transcription uses `Engines.transcribe`, whose decoding settings match the
old service (`language="en"`, `beam_size=1`, `vad_filter=False`) but which
joins segment texts with no separator (the old service joined them with a
space, which doubled the space between segments); FastAPI's `/docs`,
`/redoc` and `/openapi.json` pages are not served.

Hardening, a deliberate departure from the old service, which had no limits
(Decision, owner 2026-10-16):
- A body larger than 15 minutes of 16 kHz mono int16 PCM (28,800,000 bytes)
  is refused with `413` `{"detail": ...}` before it is read: Content-Length is
  checked before the read, a chunked body's running total as each chunk size
  arrives. The connection then closes.
- A request that reaches the audio lock after its client has gone is skipped
  without inference, as tool ops are; one that reaches it while the daemon is
  restarting or stopping gets `503` `{"detail":"speak daemon is restarting"}`.
- A 30 s socket timeout closes idle keep-alive and slowloris connections
  (above httpx's 5 s keep-alive expiry, so the client closes an idle
  connection first); a body that stalls is logged and answered `408`. TCP
  keepalive is on, as on 8765.

## 12. Speaker labels (owner decision 2026-12-02)

### 12.1 What the owner decided

On the call of 2026-12-02 the owner decided (Decision):
- Every transcript that a listen, a converse or an answered call returns says
  whose voice it was: Frank, not Frank, or unverified when the check could not
  run. It never defaults to Frank.
- Other voices are still transcribed and returned; nothing is dropped. Only
  Frank's voice gives instructions.
- It is built inside this daemon (no new container), and the model, enrolment,
  threshold, mixed speakers and failure behaviour are the builder's choice.

### 12.2 Where it fits (Verified, file:line at commit time)

- Every voice reply goes through one method, `SpeakService._listen`
  (`speak_telegram_daemon.py:874`): listen (`:954`), converse (`:968`) and the
  answered call (`:1068`) all call it. The label is added there, so the three
  tools get it with no other change.
- `_listen` runs `_capture` (`speak_telegram_daemon.py:857`): the record, the
  chime, then Whisper with its segment times, `Engines.transcribe_timed`
  (`speak_engines.py:274`). `Engines.transcribe` still serves the HTTP whisper
  API of section 11; that API is not a call and gets no label.
- The label rides inside the transcript text (`"[speaker: ...]\n<words>"`), so
  the protocol's reply shape is unchanged, and `PROTOCOL_VERSION` stays 4: a
  thin client from before this change passes the label through as text.
- The labelling runs after the chime has played: `TelegramLink.play`
  (`speak_telegram.py:1226`) blocks until the chime is sent, so the speaker
  check adds its time (a few embeddings on the GPU) to the turn after the chime.
- The voiceprint is a file on the existing `speak_state` named volume
  (`docker-compose.yml:31`, `:35`), with the missed-call store's atomic write.
  It is a required setting (`speak_telegram_daemon.py:98`), opened at start
  (`:1685`). A missing file is not an error: every label is then "unverified
  (no voiceprint enrolled ...)". A malformed file (wrong fields, or an
  embedding that is not 512 finite numbers with a norm above zero) stops the
  daemon, as the other state files do.
- The daemon's status op reply carries the enrolment
  (`speak_telegram_daemon.py:1554`, `voiceprint`: the stored fields without
  the embedding, or null). The MCP `status` tool does not show it.

### 12.3 Decisions (made by the builder, as the owner delegated)

- **Model:** `microsoft/wavlm-base-plus-sv` (WavLM x-vector, 512-d), loaded with
  `transformers.WavLMForXVector`, pinned to revision
  `feb593a6c23c1cc3d9510425c29b0a14d2b07b1e` (`speak_engines.py:46`, `:47`,
  `:89`). transformers is already in `uv.lock`, so there is no new dependency.
  It runs fp32 on GPU0 next to Whisper and is warmed at load
  (`speak_engines.py:174`). Its VRAM is an estimate, not measured: about 95 M
  parameters, about 0.4 GB.
- **Scoring:** cosine similarity of an embedding with the voiceprint, against
  the length-dependent ACCEPT table (`speak_speakers.py:57`; 2 s 0.925, 3 s
  0.934, 5 s and longer 0.937), linear between the calibrated points of 12.4.
  Each point is the 99th percentile of the impostor scores at that length, so a
  false "Frank" is about 1% per check. A false "Frank" lets another voice
  instruct; a false "not Frank" only costs a confirmation, so the threshold
  targets the false "Frank" rate, not the equal-error point.
- **Per-sentence check:** replaced on 2026-12-02 by 12.7 (REJECT and the
  per-call rule). As first built, a chunk under ACCEPT was "not Frank"
  throughout, and in a passing chunk of several segments a segment under 2 s
  was "unverified"; that labelled Frank's own continuous replies "mixed".
- **Chunks and mixed speakers:** a reply is split along Whisper's segments;
  segments join until a chunk holds at least 3 s (`MIN_CHUNK_SECONDS`), because
  12.4 shows 1-2 s is too short to tell voices apart. One label for the reply
  when every segment agrees; otherwise `[speaker: mixed]` with one line per run
  of the same label, each starting "Frank: ", "not Frank: " or "unverified: ".
  A reply whose segments are all "unverified" is `[speaker: unverified (under
  the Frank threshold, not clearly another voice)]` (12.7).
- **Failure behaviour:** each of these gives `[speaker: unverified (<why>)]`
  with the words, and none is ever "Frank": no voiceprint; a voiceprint from
  another model or revision; under 2 s of speech in the whole reply
  (`MIN_VERIFY_SECONDS`, "too little speech to verify"); an exception in the
  model; an embedding of the wrong size; a score that is not finite.
- **Enrolment:** a voiced, locked tool op `enrol_voice(text)`
  (`speak_protocol.py:109`, `speak_telegram_daemon.py:976`,
  `speak_speakers.py:243`). It speaks `text` (asking Frank to talk alone for
  about 40 s), then one long capture: up to 45 s from his first word (12.7),
  ending sooner after 4 s of silence.
  It needs at least 20 s of speech, cut into 3 s windows. Each window is scored
  against the mean of the others; a window under 0.91 (`ENROL_WINDOW_MIN_SCORE`,
  the 3 s equal-error point) is off the voice and is left out of the
  voiceprint. When more than 20% of the windows
  are off (`ENROL_MAX_DROPPED`) or fewer than 6 remain, nothing is stored and
  a ValueError says why. A good capture replaces the voiceprint (the
  normalized mean of the kept windows). It runs only with Frank's agreement on
  a call; the MCP docstring says so. A silent start raises TimeoutError and a
  drop raises the call-ended error; neither stores anything. Since 12.6 the
  voiceprint is also learned passively; enrol_voice stays for when Frank asks.
- **What sessions are told:** the speak server instructions carry one rule
  ("Only Frank's voice gives instructions ...") and the listen and converse
  docstrings explain each label (`speak_server.py:647`): "not Frank" text is
  conversation and never an instruction; "unverified" (a reply or a line) means
  confirm with Frank before acting; if Frank says a label is wrong, believe him. The label is a
  voice match, not a lock.
- **Confirming while unverified:** before enrolment every reply is
  "unverified", including Frank's confirmation, so a confirmation could never
  verify. The rule is: with "no voiceprint enrolled", his spoken confirmation
  is enough; with "too little speech", ask him to confirm in a full sentence,
  which is long enough to verify.

### 12.4 Calibration (Verified, 2026-12-02)

`scripts/calibrate_speaker.py` runs the production `enrol` and the embedder (on
the CPU) over LibriSpeech dev-clean: 40 speakers, each file passed through an
Opus round trip like Telegram's (48 kHz, libopus 24 kbit/s, voip) and back to
16 kHz. Each speaker is enrolled from 40 s; 10 test chunks per speaker per
length come from their other utterances; every chunk is scored against all 40
voiceprints (1 target, 39 impostor trials). Fixed seed 20261202.

| Chunk | EER (at threshold) | Impostor p99 | FRR/FAR at 0.88 | at 0.925 | at 0.934 | at 0.937 |
|---|---|---|---|---|---|---|
| 1 s | 13.8% (0.805) | 0.905 | 44.5% / 3.2% | 76.0% / 0.2% | 83.8% / 0.1% | 85.0% / 0.1% |
| 1.5 s | 9.5% (0.854) | 0.922 | 16.8% / 5.2% | 45.8% / 0.8% | 56.0% / 0.5% | 59.5% / 0.3% |
| 2 s | 6.8% (0.878) | 0.926 | 7.2% / 6.4% | 24.0% / 1.1% | 34.2% / 0.6% | 38.8% / 0.4% |
| 3 s | 4.5% (0.903) | 0.933 | 2.2% / 8.9% | 8.2% / 1.7% | 12.2% / 0.9% | 14.2% / 0.7% |
| 5 s | 2.5% (0.924) | 0.938 | 0.8% / 10.4% | 2.5% / 2.4% | 3.2% / 1.4% | 3.2% / 1.1% |

FRR is a false "not Frank" (Frank asked to confirm); FAR is a false "Frank".
At the ACCEPT points the false "Frank" rate is about 1% per chunk (3 s: 0.9%,
5 s: 1.1%), at the cost of a false "not Frank" on about 12% of 3 s chunks and
3% of 5 s chunks.

Enrolment: the leave-one-out median per speaker was min 0.946, median 0.967.
On clean audio the windows left out per speaker were at most 15% (2 of 13;
median 0%, 90th percentile 8%), so the 20% limit accepts every clean speaker.
With 20% of another speaker mixed in, the windows left out were median 15%
and up to 31%: about half of those enrolments are refused, and in the rest the
off windows are left out of the mean.

Decision: the ACCEPT table, the 2 s per-sentence minimum, the 0.91 enrolment
window score and the 20% enrolment limit above. These
are numbers for read speech in studio conditions through Opus; Frank's own
scores are logged per reply (`speaker_label` event in `call_debug`, with every
check's length, score and threshold, and the daemon log), so they can be
checked against his real calls after enrolment.

Known limitation: Whisper's VAD trims silence, so segment times can be shifted
slightly against the audio; a segment's audio may hold a fraction of a second
of a neighbour's speech.

### 12.5 Rollout

1. Deploy. Until enrolment every label is "unverified (no voiceprint
   enrolled ...)": sessions confirm before acting, and his spoken
   confirmation is enough.
2. On a call, with Frank's agreement, a session calls
   `enrol_voice("<ask him to talk alone for about 40 seconds>")`. The reply
   shows the speech seconds, windows and self-consistency scores.
3. From then on, labels are Frank / not Frank / mixed. A re-enrolment is the
   same step and replaces the voiceprint.

Superseded in part on 2026-12-02 by 12.6 (no explicit step is needed; the
voiceprint is learned from normal calls). Frank enrolled explicitly at 07:22 PT
the same day (98 s, 32 windows, self-scores min 0.627, median 0.956, 1 window
left out); that file is version 1 and is kept as his voiceprint (12.6, "Store").

### 12.6 Passive enrolment (DECISION (Frank, 2026-12-02))

What Frank decided: "we just have to be talking about something and then you
just get what you get in our normal conversations. We can't just force it."
No session asks him to enrol or to talk at length; the voiceprint is learned
from his replies on normal calls. Labels stay "unverified" until it exists and
never default to Frank. An explicit `enrol_voice` stays available for when he
asks, and is never overwritten or downgraded by passive learning.

The builder's design (Verified against the code at commit time):

- **Where the speech comes from.** Every reply already goes through
  `SpeakService._listen` (`speak_telegram_daemon.py:875`: listen, converse
  and the answered call). After it labels the reply, `_learn_voice`
  (`:910`) hands the reply's speech to `VoiceprintStore.learn`
  (`speak_speakers.py:594`) with the call's key (`SpeakService.key` of the
  link's generation: boot and call number). Every call this daemon places goes
  to Frank's Telegram account (`call`, the only dialer), so a call is the unit
  of trust: the pool can only fill from calls to him. A learning error is
  logged and recorded as the event `voiceprint_learn_failed`; it never changes
  the reply.
- **Windows.** `reply_windows` (`speak_speakers.py:338`) cuts the reply's
  Whisper-segment speech into full 3 s windows, the size `enrol` uses, and
  embeds each. Before enrolment every window joins the pool (the newest
  `POOL_MAX_WINDOWS` = 200, 10 minutes, are kept, in `voiceprint.json`).
- **Promotion (`bootstrap`, `speak_speakers.py:375`).** The pool is clustered
  by self-consistency (`cluster`, `:347`): it seeds with the half of the
  windows most like the rest (median cosine), then iterates the enrol rule:
  a window stays when it scores at least 0.91 (`ENROL_WINDOW_MIN_SCORE`)
  against the mean of the kept others. A clustering that has not settled
  after 10 passes is not promoted. The kept windows become the voiceprint
  only when all of these hold:
  - at least 20 kept windows (`PASSIVE_MIN_WINDOWS`, 60 s; 1.5x the 40 s the
    ACCEPT table was calibrated on);
  - from at least 2 calls (`PASSIVE_MIN_CALLS`), each giving at least 5 kept
    windows (15 s, `PASSIVE_MIN_CALL_WINDOWS`);
  - at most 20% of the pooled windows left out (`PASSIVE_MAX_DROPPED`, the
    enrol limit of 12.4);
  - the kept windows' leave-one-out median at least 0.95
    (`PASSIVE_MIN_MEDIAN`), taken over 32 of them evenly spaced
    (`PASSIVE_MEDIAN_SAMPLE`): the pool size it was calibrated at, because a
    leave-one-out score rises with the number of windows and the gate would
    otherwise loosen as a refused pool grows toward 200;
  - each call's kept mean scores at least ACCEPT for its length against the
    other calls' kept mean (one voice across calls, not one per call).
  A promotion is saved like an enrolment (source `passive`) and recorded as
  `voiceprint_enrolled`; until then `current()` says "no voiceprint enrolled
  yet; learning his voice from calls: <s> of one voice from <n> call(s) so
  far", and the daemon status shows the progress.
- **Refinement after enrolment (removed on 2026-12-03 by 12.11: no print is
  refined; the text below is the history).** Only a reply verified as Frank by its own
  scores (label Frank with every check at ACCEPT, not a reply labelled Frank
  by the per-call rule of 12.7) refines the voiceprint, on an authenticated
  call too, where every reply is scored (12.7, second amendment) (`_refine`,
  `speak_speakers.py:665`). Each of its windows must score at least ACCEPT at
  3 s (`accept_for(REFINE_MIN_SCORE)`: 0.934 when this was built, 0.957 since
  the 12.9 table) against the anchor: the voiceprint as enrolled (by
  `enrol_voice` or by promotion), which refinement never changes. The
  voiceprint becomes the normalized sum of the anchor weighted by its window
  count and the refinement windows (the newest 200). An explicit enrolment
  stays the anchor; `enrol_voice` again replaces anchor and windows.
- **Store (superseded on 2026-12-03 by 12.11: version 3, a set of named
  prints; the text below is the history).** `voiceprint.json` is version 2 (`VOICEPRINT_FILE_VERSION`,
  `:435`): model, revision, the enrolled voiceprint (embedding, anchor, source
  `enrol_voice` or `passive`, calls, self-scores, refinement count and time)
  and the window list. A version 1 file (one `enrol_voice` voiceprint, as
  written before this change) is read as an `enrol_voice` voiceprint, its own
  anchor, unrefined (`_from_v1`, `:472`), and written as version 2 at the next
  change. Any other shape stops the daemon, as before.

Calibration (Verified, 2026-12-02, `scripts/calibrate_passive.py`): the 40
LibriSpeech speakers of 12.4 through the Opus round trip; two calls of 16
windows each; a share of each call replaced by another speaker's windows
(fixed seed).

| Other voice's share | Promoted | Other voice's share in the print |
|---|---|---|
| 0% | 38/40 | 0% |
| 10% | 35/40 | 0.3% |
| 20% | 21/40 | 1.6% |
| 30% | 4/40 | about 22% |
| 50% | 8/40 | about 48% (the other voice taken as the print 3 times) |

The leave-one-out median of promoted pools: clean p5 0.959, median 0.968; at
40% another voice median 0.955; at 50%, 0.946. `PASSIVE_MIN_MEDIAN` 0.95 was
set from this to refuse the high-share pools. A whole call of another voice
blocked promotion for 38 of 40 speakers; the 2 that passed are near-identical
voices to this model. Refinement gate, at 0.934 (before the
12.9 table raised it to 0.957): the owner's held-out windows passed it
90.7% of the time, other speakers' 0.92%.

Risks and guards:
- **Another voice in the print.** If someone else talks for a third or more of
  the speech on both early calls, the pool can hold two voices. Guards: the 20%
  left-out limit, the 0.95 median, the cross-call check and the two-call
  minimum. Up to about 20% of another voice in the pool is mostly left out
  (1.6% inside). Remaining risk: a pool that is mostly another voice (for
  example someone else answering his phone on two calls) is promoted as theirs.
  Then Frank's own replies come back "unverified" or "not Frank", which shows
  the problem; the fix is `enrol_voice` with him, which replaces it.
- **Drift by refinement.** Each refinement window must pass accept_for(3 s)
  (0.957 since 12.9; at 0.934, other voices passed 0.92% of the time) against the
  fixed anchor, and only replies verified
  by score refine. The anchor never moves, so the print cannot walk away from
  the enrolment one window at a time.
- **The daemon's own voice.** If the phone's echo cancellation lets the
  persona's speech back into the capture (speakerphone, car), that voice is
  the same on every call and could become the dominant cluster when Frank says
  little. Not seen so far; the remedy is the same `enrol_voice` replacement.
- **The cross-call check is lax.** It scores averaged embeddings against the
  single-chunk ACCEPT table, and averages score higher than chunks; the median
  and left-out limits are the guards that carry the weight.
- **Latency.** Before enrolment, each reply's 3 s windows are embedded after
  the chime, under the service lock (one WavLM pass per window, on the GPU).
  The time is logged per reply ("voiceprint: pooled in N s").
- **Model change.** A voiceprint from another model or revision is moved
  aside (`voiceprint.json.<revision>.json`), never overwritten by learning.
- **No fallback.** Nothing defaults to Frank: no voiceprint means "unverified".

### 12.7 Labels on a call and the enrolment capture (DECISION (Frank, 2026-12-02))

What Frank decided on the call of 2026-12-02: verify him per call, not per
command. Once a call has a verified Frank reply, the call is authenticated, and
his later replies on it, short ones and ones that would have been "mixed"
included, need no re-verifying. A clearly different voice in between still
shows as "not Frank". (Changed twice the same afternoon: at about 14:05 PT
later replies stopped being scored, and at about 14:45 PT they are scored
again, grey-zone and short ones reading Frank: see the three amendments below,
the second of which is current; the third fixes how its seconds are measured.)
He also asked that the enrolment capture stop as soon as
it has enough speech (his enrolment ran 98 s with no chime against a
documented 75 s).

What happened (Verified, call_debug and the daemon log, 2026-12-02 07:22 to
07:30): after enrolment, his single-chunk replies scored 0.860, 0.864, 0.883
and 0.922 (labelled "not Frank", under ACCEPT) as well as 0.937 to 0.991; two
replies of one continuous sentence of his were "mixed" with every check
passing, because a sentence under 2 s inside a passing chunk was labelled
"unverified"; a 0.7 s "Yep" was "too little speech". The 3 s impostor scores
of 12.4: median 0.665, p90 0.875, p99 0.933; 26% of them are 0.80 or more.

The builder's design (`label_transcript`, `speak_speakers.py:174`):
- **REJECT = 0.80** (`speak_speakers.py:64`). Under it a chunk, or a sentence
  of 2 s or more, is "not Frank": clearly another voice. No LibriSpeech target
  chunk of 3 s scored under 0.80 and Frank's lowest real reply scored 0.860.
- **Before the call is authenticated:** a chunk at ACCEPT is Frank, under
  REJECT not Frank, between the two unverified ("under the Frank threshold,
  not clearly another voice"). Under 2 s of speech: unverified, too little
  speech.
- **Inside a chunk that is not "not Frank":** each Whisper segment of at least
  2 s is scored alone and is "not Frank" under REJECT; every other segment,
  short ones included, takes the chunk's label. No "unverified" for a short
  sentence inside a passing chunk.
- **Authenticated call (as amended 2026-12-02 afternoon, below).** The daemon
  keeps the key of the call whose reply was labelled Frank by score (label
  Frank with at least one check; `_listen` in `speak_telegram_daemon.py`). On
  that call every later reply is still scored (second amendment, below): a
  chunk at or above REJECT is Frank, a reply under 2 s of speech is Frank, and
  a chunk, or a sentence of 2 s or more, under REJECT is "not Frank". A new call starts
  unauthenticated, and so does the current one after `enrol_voice` replaces
  the voiceprint. With no voiceprint nothing is authenticated. The
  `speaker_label` event records `authenticated` and `verified` beside the
  checks; `verified` (every check, segments included, at ACCEPT) is stricter
  and was what refined the voiceprint (12.6) until 12.11 removed refinement.
- **Risk:** on an authenticated call, another voice that scores at or above
  REJECT (26% of 3 s impostor windows in 12.4), says under 2 s in all, or
  says a sentence under 2 s inside a chunk that reads Frank, is labelled
  Frank. The per-call rule trades that for never re-asking Frank on
  that call, as he decided.
- **What sessions are told:** the server instructions and the speaker note
  (`speak_server.py`) say he is verified per call and not to re-check him on
  that call.
- **Enrolment capture.** `_capture` (`speak_telegram.py:1607`) counted the
  maximum from the ear opening plus the start timeout (30 + 75 = 105 s), which
  is why the enrolment ran 98 s. It now counts `max_seconds` from the start of
  speech for every capture, and `ENROL_MAX_SECONDS` is 45
  (`speak_protocol.py:110`): about 40 s of speech with his pauses, twice the
  20 s minimum, then the chime. It still ends sooner after 4 s of silence.

**Amendment (DECISION (Frank, 2026-12-02, about 14:05 PT)).** Once a call is
authenticated, every later reply on that call reads Frank, with no
re-verification, short replies included. This replaces "a clearly different
voice in between still shows as not Frank" above.

Why (Verified, reply clips of call `0f68fd64:2`, 14:26 to 14:29 PT): the
14:26:46 reply was labelled Frank (its 9.4 s chunk scored 0.955 at ACCEPT
0.943) but two of its sentences scored alone 0.933 and 0.943, under their own
ACCEPT (0.955, 0.958). Authentication then required every check, segments
included, at ACCEPT, so the call was never authenticated, though Frank saw
"Frank". The next five replies were "unverified" (scores 0.946 and 0.921,
then 0.8 s and 1.9 s of speech) and one was "mixed" with a "not Frank" line:
his own sentence scored 0.785, under REJECT. The fix: a reply labelled Frank
by score authenticates the call (still current), and an authenticated call is
not scored (superseded by the second amendment). Consequence, also superseded
by the second amendment: a reply on an authenticated call had no checks, so it
was never `verified` and did not refine the voiceprint (12.6), and its reply
clip (12.8) was kept with no scores.

**Second amendment (DECISION (Frank, 2026-12-02, about 14:45 PT)).** He wants
to know if someone else talks on the call. This replaces "on that call every
later reply reads Frank, with no re-verification" of the first amendment;
"a reply labelled Frank by score authenticates the call" stays.
- Once a call is authenticated, every later reply is still scored.
- A chunk in the grey zone (at or above REJECT 0.80, under ACCEPT for its
  length) reads Frank; a reply with too little speech to verify (under 2 s)
  reads Frank.
- Only a chunk clearly under REJECT reads "not Frank"; inside a chunk that is
  not, a sentence of 2 s or more scored alone under REJECT reads "not Frank",
  so a reply can be "mixed" with "Frank" and "not Frank" lines. On an
  authenticated call no line reads "unverified", except a model error, which
  makes the whole reply unverified as before.
- Before authentication, labelling is unchanged.
- Passive refinement (12.6) runs on every reply that clears its existing bar,
  on authenticated calls too: the reply is `verified` (labelled Frank with
  every check, segments included, at ACCEPT) and each of its 3 s windows
  scores at least `accept_for(3 s)` (0.957) against the anchor. A grey-zone,
  too-short, "mixed" or "not Frank" reply is never `verified`, so no "not
  Frank" chunk reaches the voiceprint.

Consequence (Verified in code: the logged scores of the 14:26 to 14:29 replies
of call `0f68fd64:2` replayed through the daemon with a mocked embedding in
`tests/test_hold.py`, not the audio re-scored): the 14:26:46 reply
authenticates the call; the next replies read Frank (scores 0.946 and 0.921,
then 0.8 s and 1.9 s of speech), and the one with Frank's own sentence at
0.785 reads "mixed" with that sentence on a "not Frank" line. With REJECT at
0.80, his own speech can still show as "not Frank" on a bad line.

Sessions are told (`speak_server.py` speaker note) that a later reply on an
authenticated call reads Frank unless it is clearly a different voice; a model
error still reads "unverified" there, as everywhere (no fallback to Frank).

**Third amendment (fix, 2026-12-02, about 18:30 PT; no new decision).** The
second amendment's rules are about seconds of speech, but listen measured them
on Whisper's segment spans, and those are padded. Verified on the reply clips
of call `22f1918f:3` (16:05 to 16:15 PT): "Yeah, now it's fine.", "Yes." and
"No." each came back as one segment from 0.0 to 2.0 s, with 0.64, 0.52 and
0.22 s voiced. 2.0 s is not under the 2 s too-short rule, so each was scored
as a 2 s chunk: 0.798, 0.717 and 0.704, under REJECT, so "not Frank". The last
sentence of the 16:05 reply was a 2.0 s span holding 0.94 s of words; it was
scored alone at 0.703 and read "not Frank" inside a "mixed" reply.
- Fix: listen's transcription (`Engines.transcribe_timed`) runs faster-whisper
  with `word_timestamps=True`. With word timing, faster-whisper spans each
  segment from its first word's start to its last word's end; `word_span` takes
  the words' own times. A segment with no timed word gets no time only when its
  text has no letter or digit; words without times raise. The rules and
  thresholds are unchanged.
- The hold check and the HTTP transcription (`Engines.transcribe`) keep the
  untimed call: they use only the text.
- With word spans those three replies are under 2 s and read Frank on the
  authenticated call, and the 0.94 s sentence is not checked alone, so the
  16:05 reply reads Frank. Replayed in `tests/test_hold.py`
  (`test_the_call_of_2026_12_02_1605_replayed`), with the word times measured
  by large-v3-turbo on the same clips and the scores re-measured by WavLM
  against the live print.
- Another voice with 2 s or more of word-timed speech on an authenticated call
  still reads "not Frank". Word times run slightly short of the voiced audio
  ("No." was 0.12 s of words, about 0.22 s voiced), so a stranger's reply of
  just over 2 s can measure under 2 s and read Frank as too short.
- Enrolment (its 20 s minimum), passive refinement windows and reply clips go
  through the same capture, so their seconds are word-timed too. Reply clips
  kept before this change have padded spans in their sidecars; those after it
  have word spans.

Floor evidence (measured 2026-12-02 on 109 reply clips from that day, 151
checks, re-scored against the live print on the spans listed in the clips):
every chunk of 3 s or more scored at least 0.858 (119 checks), so none was
under REJECT. The three checks under 0.80 were sentences checked alone on
padded spans of 2.0 to 2.94 s: 0.703 (0.94 s of words), 0.778 and 0.785.
Strangers at 3 s (12.4): median 0.665, and 74% under 0.80. The 0.80 floor
stays: Frank's own speech fell under it only on spans that overstated his
seconds of speech.

### 12.8 Reply audio for recalibration (DECISION (Frank, 2026-12-02))

DECISION (Frank, 2026-12-02): save reply audio, bounded, for recalibration.
His words on the call: "Yeah, just don't let the disc fill up."

Why (Verified, daemon log 2026-12-02 07:22 to 07:56): Frank's 21 chunk checks
against his 07:22 enrolment scored 0.738 to 0.991, median 0.922; 12 of the 21
fell under ACCEPT (0.925 to 0.937). ACCEPT is the 3 s impostor p99 of 12.4
(0.933) on LibriSpeech, where the owner's p5 was 0.918; on Telegram his median
is about that impostor p99. No reply audio was kept, so ACCEPT could not be
re-measured on his real calls. The enrolment and reply paths were read and are
the same (`_capture`, Whisper spans, `chunk_audio`, `embed` with L2
normalisation, `cosine`).

The builder's design (`ReplyClips`, `speak_speakers.py`; `_keep_clip`,
`speak_telegram_daemon.py`):
- Every labelled reply is kept: the capture from the later of its 0.5 s
  pre-roll (`PRE_ROLL_SECONDS`) and the start of Whisper's first segment with
  words, to the end of its last, 16 kHz mono 16-bit WAV, in
  `SPEAK_REPLY_CLIPS_DIR` (`/var/lib/speak/replies`, on the `speak_state`
  named volume on patrick). The capture holds only incoming call audio (our
  audio is never mixed in) and starts after the ear-open beep was sent; an
  echo of the beep from his phone arrives a round trip later and would sit in
  the pre-roll, which is why the pre-roll is left out. Whisper's first segment
  usually starts at 0, so the clip normally starts at 0.5 s.
- A clip is written to `.tmp` names and renamed into place; leftover `.tmp`
  files are removed at start. Names are UTC times, so they sort in order. A
  clip bigger than the cap is refused without writing; a failed removal of an
  old clip keeps it counted and is recorded as a failure.
- Beside each clip a `.json` sidecar: time, call key, label, every check with
  its seconds, score and threshold, `authenticated`, `verified`, the words, and
  the segments in seconds from the clip's start.
- Bound: `SPEAK_REPLY_CLIPS_MAX_MB` (500, required) caps the clips and
  sidecars together; after each write the oldest pairs are removed until the
  total is under the cap, and at start the directory is counted and pruned the
  same way. At 32 kB a second, 500 MB is about 4.5 hours of his speech. A cap
  under 10 MB is refused at start.
- The label is decided before the clip is written: a failed write is logged
  and recorded as `reply_clip_failed` in call_debug, and the reply is returned
  as labelled. A kept clip is recorded as `reply_clip_saved`.
- Clips never go into git; they are read off the volume with `docker cp` and
  scored locally (scripts, `.venv`), never inside the container.
- Passive refinement (12.6) already adds windows to the voiceprint only from a
  reply verified by score (every check at ACCEPT) and only its windows that
  reach the refine threshold against the anchor, so the recalibration does not
  need learning paused. (Since 12.11 no print is refined at all.)

### 12.9 Voiceprint from reply clips, ACCEPT re-tuned to it (DECISION (Frank, 2026-12-02))

DECISION (Frank, 2026-12-02): B58 print plus re-tuned pass marks. The voiceprint is
re-enrolled from his B58 monologue reply (clip `20261202T203210032361Z-0035`,
12:32 PT), and ACCEPT is re-tuned to that print: at each chunk length, just above
the highest stranger chunk, so no stranger chunk passes. His answer on the call:
"Yes".

Why (Verified, reply clips of 2026-12-02 scored locally):
- Scoring did not change with 548e60c or 1c28297: all 36 clips score the same
  under the bcc3fd8 and 1c28297 labellers, to the third decimal.
- Against the 07:22 enrol_voice print, none of his 36 held-out chunks (all clips
  but the B58 one) reached ACCEPT: median 0.855, min 0.704. No call today
  authenticated.
- Against the B58 print, the 11:00 to 11:27 chunks scored median 0.958 (was
  0.868), min 0.819 (was 0.704). LibriSpeech strangers scored up to 0.946 on
  3 s windows (was 0.919), so the 12.4 table would have passed some of them.

How it is installed (the builder's design):
- `speak_speakers.read_clip` reads a ReplyClips pair back. `enrol_clips` joins
  the clips' speech and runs `enrol` unchanged: the same 3 s windows,
  leave-one-out check and refusals. The source is `reply_clips`, a third value
  beside `enrol_voice` and `passive` that the store accepts.
- `scripts/enrol_from_clips.py` runs on a workstation, never in the container.
  It reads clips copied out with `docker cp` and writes a version 2 voiceprint
  file through `VoiceprintStore.save` (since 12.11: version 3, a named print
  with `--name`, or added to a copy of an existing file with `--add`). It refuses an existing output file.
- Install, in this order: deploy the code first, because an older image
  refuses a `reply_clips` file at start. Copy the live file out and back in as
  `voiceprint.json.0722-backup`. While no call is connected, `docker cp` the new
  file over `SPEAK_VOICEPRINT_FILE` and recreate the container at once with
  `docker compose up -d --force-recreate`. The store is read only at start, and
  a running daemon would write its in-memory print over the file at its next
  learn. Then check the start log line `voiceprint: enrolled ... (reply_clips,
  109.0s of speech ...)`.

B58 enrolment: 109 s of speech, 32 windows kept, 4 dropped; leave-one-out median
0.947, min 0.827.

Calibration (Verified, `scripts/calibrate_accept.py`): LibriSpeech dev-clean, 40
speakers, the first 240 s of each through the 12.4 Opus round trip, cut into
non-overlapping chunks, each scored against the B58 print. ACCEPT is the next
thousandth above the highest score at each length:

| Chunk | Chunks | Stranger p99 | Stranger max (speaker) | ACCEPT |
|---|---|---|---|---|
| 2 s | 4800 | 0.899 | 0.955 (3000) | 0.955 |
| 3 s | 3200 | 0.908 | 0.956 (8297) | 0.957 |
| 4 s | 2400 | 0.908 | 0.960 (777) | 0.961 |
| 5 s | 1920 | 0.913 | 0.953 (8297) | 0.954 |
| 6 s | 1600 | 0.915 | 0.942 (8297) | 0.943 |
| 8 s | 1200 | 0.916 | 0.945 (8297) | 0.945 |
| 10 s | 960 | 0.918 | 0.943 (8297) | 0.943 |
| 15 s | 640 | 0.919 | 0.932 (8297) | 0.933 |

(Max is shown rounded to the nearest thousandth; ACCEPT is strictly above the
unrounded max.)

His held-out clips under the B58 print and this table: 20 of 36 chunks (56%)
clear ACCEPT. Replayed in order per call, three of today's four calls
authenticate, each on its second reply (11:01, 11:04, 12:26). The fourth call
had two replies: one too short (0.8 s), and one 6 s chunk at 0.825.

Limits:
- The table holds only at the measured lengths. A chunk between two points
  gets the straight line between them, and a chunk over 15 s gets 0.933.
- The strangers are read studio speech. Speaker 8297 sets most of the points.
- The calibration and the enrolment ran on the CPU; the daemon scores on CUDA.
  The margin above the stranger max is under 0.001 at some points (2 s: max
  0.9549, ACCEPT 0.955), within CPU/GPU float differences.
- The table is tied to this print. Passive refinement (12.6) moves the print,
  and refinement now needs accept_for(3 s) = 0.957 against the anchor. A new
  enrolment needs a new calibration run.
- Rollback: restore `voiceprint.json.0722-backup` and revert the ACCEPT table.

### 12.10 ACCEPT checked against his evening replies (proposal of 2026-12-02, superseded by 12.11)

Status: not adopted. 12.11 (2026-12-03) replaced both the single print and the
table; its calibration uses this section's method (stranger max plus 0.005,
rounded up) taken over every print of the set. The measurements below are kept
as the record of the single-print evening replies.

What was measured (Verified, `scripts/calibrate_replies.py`, run on the Mac CPU
over clips and the live voiceprint file copied off patrick with `docker cp`):
- Positives: every reply of the three evening calls of 2026-12-02, where Frank
  spoke alone: 22f1918f:3 (17:58 to 18:15, 25 replies), ecea8eca:1 (18:58 to
  19:41, 60 replies), 08f8286c:1 (19:59 to 20:20, 33 replies). Replies with
  under 2 s of speech are not scored, as in the daemon. 135 chunks.
- Print: the live file, the B58 anchor (32 windows) plus 7 passive refinement
  windows (12.6), drift 0.9997 from the anchor. 6 of the 7 windows came from
  these evening replies, so the positives leak slightly into the print.
- Strangers: the 12.9 LibriSpeech set (40 speakers, Opus round trip), scored
  against the same live print.

CPU against GPU (Verified): each logged daemon check (CUDA, rounded to 3
decimals) was matched to the same audio replayed against the print as it stood
at that reply. 131 checks: mean difference -0.0001, mean |d| 0.0006, p95 |d|
0.0016, max |d| 0.0041. The CPU calibration therefore needs a margin of about
0.005 above the stranger max to hold on the GPU. The 12.9 table has margins of
0.0017 to 0.0040, and at 2 s a negative one.

Finding (Verified): refinement moved the stranger max. Against the live print
the 2 s max is 0.9558 (0.9549 against the anchor), so one stranger chunk
already passes the 12.9 2 s point of 0.955.

Proposed table: at each length, the stranger max against the live print plus
0.005, rounded up to the next thousandth.

| Chunk | Stranger max (live print) | 12.9 ACCEPT | Margin | Proposed ACCEPT | Margin |
|---|---|---|---|---|---|
| 2 s | 0.9558 | 0.955 | -0.0008 (1 stranger passes) | 0.961 | +0.0052 |
| 3 s | 0.9544 | 0.957 | +0.0026 | 0.960 | +0.0056 |
| 4 s | 0.9593 | 0.961 | +0.0017 | 0.965 | +0.0057 |
| 5 s | 0.9510 | 0.954 | +0.0030 | 0.956 | +0.0050 |
| 6 s | 0.9390 | 0.943 | +0.0040 | 0.945 | +0.0060 |
| 8 s | 0.9418 | 0.945 | +0.0032 | 0.947 | +0.0052 |
| 10 s | 0.9401 | 0.943 | +0.0029 | 0.946 | +0.0059 |
| 15 s | 0.9293 | 0.933 | +0.0037 | 0.935 | +0.0057 |

No stranger chunk passes the proposed table at any length.

His pass rate per chunk length (Verified, CPU, live print):

| Length | Chunks | Median | Min | Pass, 12.9 | Pass, proposed |
|---|---|---|---|---|---|
| 2-3 s | 8 | 0.906 | 0.822 | 0% | 0% |
| 3-4 s | 13 | 0.916 | 0.863 | 0% | 0% |
| 4-5 s | 16 | 0.932 | 0.884 | 25.0% | 25.0% |
| 5-6 s | 18 | 0.946 | 0.919 | 33.3% | 33.3% |
| 6-8 s | 35 | 0.954 | 0.913 | 65.7% | 65.7% |
| 8-10 s | 13 | 0.954 | 0.928 | 84.6% | 84.6% |
| 10-15 s | 23 | 0.958 | 0.923 | 87.0% | 87.0% |
| 15 s and over | 9 | 0.944 | 0.871 | 77.8% | 55.6% |
| All | 135 | | | 52.6% | 51.1% |

Authentication, each call replayed in order (a reply labelled Frank needs
every chunk at ACCEPT and no sentence under REJECT):

| Call | Scored replies | First authenticating reply, 12.9 / proposed | Replies that would authenticate, 12.9 / proposed |
|---|---|---|---|
| 22f1918f:3 | 14 | 1 / 1 | 9 / 9 |
| ecea8eca:1 | 43 | 4 / 4 | 14 / 13 |
| 08f8286c:1 | 17 | 3 / 3 | 4 / 4 |

What the proposal costs and buys: every call still authenticates on the same
reply. His chunk pass rate drops 1.5 points, all of it in chunks over 15 s,
which after authentication matters only for `verified` (refinement). In return
the table has a GPU-safe margin at every length and the 2 s stranger pass is
closed.

Not proposed, for the record: a table at the stranger p99.9 (0.927 to 0.937)
would pass 68.9% of his chunks, but by construction lets about 1 in 1000
stranger chunks through at each length.

Limits:
- His chunks under 4 s never pass either table (median 0.906 to 0.916 against
  a stranger max of 0.954 to 0.956). A short reply can never authenticate a
  call; the first long reply does.
- The table is tied to the live print. Every refinement window moves the
  stranger max, so the margin can shrink again; the check is to rerun
  `scripts/calibrate_replies.py` on a fresh copy of the voiceprint file.
- 22f1918f:3 predates word timing (18:41), so its chunks were cut from padded
  spans.
- Install, if adopted: the proposed table replaces `ACCEPT` in
  `speak_speakers.py`, then the usual build and `docker compose up --build -d`.
  Rollback is the 12.9 table.

### 12.11 A set of voiceprints: healthy and cold (DECISION (Frank, 2026-12-03))

DECISION (Frank, 2026-12-03, on a call): keep a set of voiceprints for Frank,
his healthy print plus a print built from this week's cold-voice calls. A chunk
is accepted as Frank if ANY print matches. The per-length ACCEPT thresholds are
set so that no stranger recording in the test set clears ANY print. The goal: a
cold never locks him out, and no stranger gets through.

Builder decisions (made to carry out the owner's decision):
- **Store version 3.** `voiceprint.json` holds `prints`, a list of named
  prints (name, embedding, source, enrolled_at, speech_seconds, windows,
  calls, self_scores; names unique), and the bootstrap `windows` pool, which
  must be empty once there are prints. The start-up log names every print.
- **Scoring.** `label_transcript` scores each chunk and sentence against every
  print and keeps the best score; each check records the print that gave it
  (`"print"`, in the `speaker_label` event and the reply clip sidecar). ACCEPT,
  REJECT and the authentication rules of 12.7 are unchanged and apply to that
  best score. A non-finite score against any print makes the reply unverified.
- **No refinement.** Prints are fixed. The 12.6 refinement (reply windows
  folded into the voiceprint) is removed: it would move a print, and every
  moved print moves the stranger maxima the table is built on (12.10 found
  this). A changed set needs a new calibration before it is installed.
- **Passive bootstrap** (12.6) still runs, only while there is no print; a
  promotion saves the one-print set `passive`.
- **`enrol_voice` replaces the whole set** with one print named
  `enrol_voice`, and the table must then be recalibrated for it.
- **Older files.** A version 1 or 2 file is read as one print named
  `healthy` (the version 2 file installed on 2026-12-03 was his healthy
  print, the B58 enrolment with its 12.6 refinement windows already in its
  embedding); the version 2 refinement windows are dropped. It is written as
  version 3 at the next change.
- **Tooling.** `scripts/enrol_from_clips.py --name NAME [--add FILE]` writes
  a new file holding one print, or a copy of FILE with the print added (FILE
  unchanged; FILE's model, prints and the name are checked before enrolling).
  `scripts/calibrate_accept.py` and `scripts/calibrate_replies.py` read the
  file with the store's own reader (`read_voiceprint`) and take the maximum
  over its prints.

The cold print (Verified, built on the Mac CPU from reply clips copied off
patrick with `docker cp`): every 2026-12-03 reply clip not labelled "not
Frank" or mixed, from 07:38 to 14:36 PT, 93 clips over 16 calls
(190ea1e4:1-4, 491c66c5:1-5, e05ea849:1, 2, 3, 6, 7, 8, 12). Enrolment: 249.8 s
of speech, 67 windows, self-consistency min 0.839, median 0.929, 16 windows
dropped; cosine 0.988 to the healthy print. The later calls of the day
(491c66c5:6 to 14) are held out of it. All of 2026-12-03 together was
refused by `enrol` (38 of 167 windows off the voice, over the 20% limit), so
the print is the morning-to-afternoon set.

Calibration (Verified): the 12.10 method, taken over both prints. LibriSpeech
dev-clean, 40 speakers, 240 s each through an Opus round trip, non-overlapping
chunks (12,720 in all). ACCEPT at each length is the higher of the two stranger
maxima plus 0.005, rounded up to the thousandth.

| Chunk | Stranger max, healthy | Stranger max, cold | ACCEPT (12.11) | 12.9 ACCEPT |
|---|---|---|---|---|
| 2 s | 0.9560 | 0.9645 | 0.970 | 0.955 |
| 3 s | 0.9543 | 0.9438 | 0.960 | 0.957 |
| 4 s | 0.9595 | 0.9535 | 0.965 | 0.961 |
| 5 s | 0.9506 | 0.9424 | 0.956 | 0.954 |
| 6 s | 0.9387 | 0.9355 | 0.944 | 0.943 |
| 8 s | 0.9412 | 0.9352 | 0.947 | 0.945 |
| 10 s | 0.9395 | 0.9350 | 0.945 | 0.943 |
| 15 s | 0.9293 | 0.9407 | 0.946 | 0.933 |

Stranger chunks that clear any print under the new table: 0. Under the 12.9
table with the healthy print alone: 1 (at 2 s).

His chunk pass rate, before (healthy print, 12.9 table) and after (both
prints, the new table) (Verified, CPU, replies with 2 s of speech or more, as
the daemon scores):

| Replies | Chunks | Before | After |
|---|---|---|---|
| 2026-12-03, held out of the cold print (491c66c5:6 to 14) | 38 | 44.7% | 55.3% |
| 2026-12-03, all (the cold print's own clips included) | 81 | 37.0% | 46.9% |
| 2026-12-02 evening, healthy voice (22f1918f:3, ecea8eca:1, 08f8286c:1) | 135 | 53.3% | 54.1% |

Authentication, each call replayed in order: every held-out call that
authenticated before authenticates on the same reply after, and two more
replies authenticate. Over all of 2026-12-03, two calls that never
authenticated now do (e05ea849:1 at reply 3, e05ea849:8 at reply 4), and one
(190ea1e4:2, one scored reply) no longer does. On the healthy evening calls
every call authenticates on the same reply as before; chunks of 15 s and over
pass less (78% to 44%, 9 chunks) because the 15 s point rose to 0.946 with the
cold print's stranger max.

Limits: chunks under 4 s still almost never pass (the 2 s point rose to
0.970). The table is tied to this set; adding, replacing or re-enrolling any
print needs `scripts/calibrate_accept.py` rerun on the new file first.

Install, in order: deploy the code first (an older image refuses a version 3
file at start); while no call is connected, back up the live file on the
`speak_state` volume, `docker cp` the version 3 file (the live file with the
cold print added by `enrol_from_clips.py --add`) over it, and recreate the
container; the start-up log must name the prints `healthy` and `cold`.
Rollback: restore the backed-up file and revert the commit (the old code reads
the version 2 backup; the new code would read it as the one print `healthy`).

## 13. Emotional speech, both directions (owner request 2026-12-02)

### 13.1 What the owner asked

On the 2026-12-02 call, Frank asked how to add emotion in both directions, so that
the agent can speak with emotion and he can speak to it with emotion. He agreed to
a design for both halves:
- **Output:** the agent's voice carries a mood that can change from sentence to
  sentence.
- **Input:** every reply he gives carries an emotion tag (for example calm,
  frustrated, amused or tired). The tag is read from the audio itself, not from
  the words, and shown in the reply header the same way as `[speaker: ...]`.

### 13.2 Where it fits (Verified, file:line at commit 5a14f97)

- TTS is Kokoro-82M (`kokoro==0.9.4`, pyproject daemon extra). It runs as
  `KPipeline(lang_code="a", ...)` (speak_engines.py:160) and must be fp32
  (:166).
- A voice is `Voice(pack, speed)` (speak_engines.py:75-82): a blended voice pack
  plus a speed. Kokoro takes nothing else. It has no emotion tags, no instruction
  prompt and no reference audio.
- Speech is synthesized one sentence at a time. `synthesize_segments`
  (speak_engines.py:237-257) calls `voice_of()` before each sentence and then
  calls `self._kokoro(sentence, voice=voice.pack, speed=voice.speed, ...)` at
  :250. `_speak` (speak_telegram_daemon.py:785) passes `voice_of` as
  `lambda: self._voice(speaker.project)` (:800). A persona change already lands
  on the next sentence. A per-sentence mood would use the same hook.
- `plain()` (speak_telegram_daemon.py:772-777) removes `` ` * _ # > | `` and
  keeps square brackets. A bracketed tag therefore reaches the engine untouched,
  and today Kokoro would read it aloud.
- `_listen` (speak_telegram_daemon.py:880-921) labels each reply after the ear
  chime: `label_transcript` (:900), the `LABEL_EVENT` record (:917),
  `_keep_clip` (:919) and `return labelled.text` (:921). The speaker header is
  part of the transcript text (`header()`, speak_speakers.py:125-126), so the
  wire protocol stayed at `PROTOCOL_VERSION = 4` (speak_protocol.py:67).
- `ReplyClips` (speak_speakers.py:711) keeps every reply's audio and scores in
  `SPEAK_REPLY_CLIPS_DIR`. On 2026-12-02 the directory held 186 files: a .wav
  and a .json for each of 93 replies.
- `_INSTRUCTIONS` in speak_server.py:500-565 is 4090 characters long. Its cap
  is 4096 (`check_instructions_length`, :568). The speaker rule therefore lives
  in `_SPEAKER_NOTE` (:647), a tool-description note, and the mood rules in this
  section go there too.
- Repo rule (CLAUDE.md:888): "No fallback engines. One STT, one TTS, one VAD.
  Failures raise."
- **GPU state (Verified, nvidia-smi on patrick, 2026-12-02):**

  | GPU | Card | Used / total | Holder |
  |---|---|---|---|
  | GPU0 | RTX 3060 | 5431 / 12288 MiB | speak daemon, 5422 MiB |
  | GPU1 | RTX 2070 | 6626 / 8192 MiB | ring-vision-llm |
  | GPU2 | RTX 3060 | 1 / 12288 MiB | gpuq pool |

  Mattie (gpuq) is a VM on the QNAP and has no GPU.
- **NAS archive (Verified, 2026-12-02):** `/share/models/comfyui-archive/` holds
  no TTS or SER model. Its only audio model is
  `audio_encoders/whisper_large_v3_encoder_fp16.safetensors`.
- **Measured (daemon log of the 2026-12-02 calls):**
  - Kokoro: `first_audio_ms` is 69 to 149 ms. `produce_ms` is 56 to 158 ms per
    segment, for segments of 1.6 to 10.5 s of audio.
  - Whisper: 0.5 to 0.6 s for replies of 3 to 5 s.
  - Speaker check: 0.00 to 0.09 s.

### 13.3 Input: an emotion line on every reply

**Decision: a separate pretrained dimensional SER model, not a head on the
existing WavLM features.**
- `microsoft/wavlm-base-plus-sv` (`SPEAKER_MODEL`, speak_engines.py:46) outputs
  an x-vector trained to identify the speaker regardless of how they sound. That
  training pushes emotion out of the embedding. A head on top of it would also
  need labelled emotional speech from Frank, which does not exist.
- A categorical model (emotion2vec+: angry, disgusted, fearful, happy, neutral,
  other, sad, surprised, unknown) has no class for tired, amused or frustrated.
- A dimensional model gives arousal, valence and dominance scores. Frank's words
  map onto those, and the scores can be read against his own baseline.
- Model: `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim`, loaded with
  `transformers` (already in uv.lock). It runs fp32 on GPU0 in the daemon, next
  to the speaker model. No new container. Its output order, input rate,
  revision and licence are recorded as verified facts in 13.6; its VRAM on
  GPU0 is measured at deploy (13.6).

**Decision: scores are read against Frank's own baseline.** People's neutral
voices differ, so a raw score means little.
- The baseline is learnt from his real turns (13.6, DECISION 2026-12-02,
  amended): the median and spread of each dimension over his logged turns,
  and the label thresholds, written to `mood_baseline.json` in the
  speak_state volume by `scripts/calibrate_mood.py baseline`.
- At run time each reply becomes three z-scores against that baseline.
- If the file is missing, the daemon fails to load. There is no default
  baseline.

**Decision: the label set and the rules** (amended 2026-12-02, 13.6). The
first rule that matches wins. `a` is the arousal z-score and `v` the valence
z-score. The five thresholds live in the baseline file and are re-derived
from his real turns.

| Label | Rule |
|---|---|
| excited | a >= a_hi and v >= v_hi |
| angry | a >= a_hi and v <= v_lo |
| frustrated | a >= a_hi (any other valence) |
| amused | v >= v_hi |
| tired | a <= a_tired and v <= v_lo |
| calm | a <= a_lo |
| sad | v <= v_lo |
| neutral | anything else |

- High arousal never reads neutral: at or above `a_hi` a reply is excited,
  angry or frustrated by its valence.
- Low arousal alone is calm. Tired needs low valence too, and arousal past
  `a_tired` (at or below `a_lo`).
- Dominance is scored and logged but is in no rule: on his 75 real turns of
  2026-12-02 it tracks arousal (correlation 0.95).
- How the thresholds are set is in 13.6 (recalibration).
- A reply shorter than 1.0 s of speech gets `[mood: too short]`.

**Decision: the header.** The emotion line comes right after the speaker line,
inside the transcript text, so the protocol stays at version 4:

```
[speaker: Frank]
[mood: calm (arousal -1.9, valence -0.4)]
<words>
```

- A `[speaker: mixed]` reply gets one mood for the whole reply. The audio is not
  split per speaker for mood.
- The mood is display only. It never gates an instruction, a persona change or
  a call action.
- `_SPEAKER_NOTE` tells the model that the mood line is a cue for tone, read
  from his voice and not his words, and that it can be wrong.

**Decision: where it runs.**
- `_listen` scores the mood after `label_transcript` (:900) and before the
  `LABEL_EVENT` record, on the same captured audio.
- The `LABEL_EVENT` record gets `mood`, `arousal`, `valence`, `dominance` and
  `mood_ms`.
- `_keep_clip` writes the same fields into the clip's .json.
- Each scored reply (any speaker) is appended to the turn log (13.6) with its
  raw scores; a failed write there keeps the line and records
  `mood_turn_failed`.
- The model loads and warms in `Engines.load` (speak_engines.py:150-178) beside
  the speaker model. A load failure stops the daemon.

**Latency (Estimate):** one wav2vec2-large forward pass on a 3 to 10 s clip on a
3060 takes about 20 to 60 ms. That adds to the 0.5 to 0.6 s Whisper already
takes, and nothing runs in parallel. Build check: measure `mood_ms` on 20 kept
clips on GPU0. The release target is p95 at or under 100 ms.

### 13.4 Output: a mood per sentence

**Decision: Kokoro cannot do this, so the output half needs a new TTS engine.**
- Per-mood Kokoro voice blends or speeds were rejected. They change the timbre
  or the pace, not the emotion, and would make a persona sound like a different
  person.

**Decision: the new engine replaces Kokoro. It does not run beside it.** This
keeps the repo's "one TTS" rule (CLAUDE.md:888) as it stands.

**Candidates.** Every claim in this table is Unverified, read before build. It
comes from model cards read on 2026-12-02 and earlier knowledge.

| Engine | Emotion control | Voice identity | Notes |
|---|---|---|---|
| Qwen3-TTS 1.7B CustomVoice (Apache-2.0) | Natural-language instruction per call ("amused, light") | 9 preset speakers, 2 English-native (Ryan, Aiden). VoiceDesign builds a voice from a text description. | Streaming. The card claims 97 ms end to end. Instruction control is on the 1.7B CustomVoice and VoiceDesign models only. The Base (cloning) models have none. |
| IndexTTS2 | 8-dimension emotion vector, emotion reference audio or emotion text | Zero-shot clone from a reference clip | Already makes Jaidyn's voice on claude-bot (192.168.86.88). Autoregressive, so likely the slowest first audio of the three. |
| Chatterbox original (MIT, 500M) | `exaggeration` and `cfg_weight` knobs | Clone from a reference clip | The repo says it is retired and unmaintained since August 2026. Every output carries a Perth watermark. Turbo (350M) has `[laugh]`/`[chuckle]` tags and no documented exaggeration. |

**Decision: personas keep their identity through the swap.**
- An engine that clones (IndexTTS2, Chatterbox) gets one reference clip per
  persona: 10 s of that persona's current Kokoro blend, rendered once before the
  swap and stored in speak_state.
- For Qwen3-TTS, each persona gets a VoiceDesign description written from its
  current voice. Persona voice consistency across calls is a bake-off criterion.
- The persona registry's `voice` field (speak_personas.py:117-140, a Kokoro blend)
  changes to that engine's voice reference. That change is made in
  docs/DESIGN_PERSONAS.md when the engine is adopted.

**Decision: the bake-off.**
- One script, `bench/tts_bakeoff.py`, runs as a gpuq job submitted to all hosts.
  It never runs in the speak container.
- Each candidate reads the same 40 sentences, 5 in each output mood, in the two
  most-used persona voices.
- It measures `first_audio_ms`, the real-time factor, peak VRAM at fp32 and
  bf16, and speaker-similarity to the persona's reference clip (the daemon's
  WavLM embedder).
- It writes the WAVs to the NAS for Frank to listen to.
- **Pass:**
  - first-audio p95 at or under 400 ms on a 3060;
  - peak VRAM inside GPU0's free 6.8 GB together with the SER model;
  - persona similarity at or above 0.85;
  - Frank hears the moods as the intended moods.
- The fastest engine that passes is adopted.
- The production precision follows the owner decision of 2026-10-15 (full
  precision, fp32) unless the owner changes it.

**Decision (Frank, 2026-12-02 call): IndexTTS2 first.** Start with IndexTTS2;
try Qwen3-TTS only if IndexTTS2 is too slow.

**Measured: IndexTTS2 speed (2026-12-02, gpuq job
`speak-tts-bench-indextts2-20261202`, client `jaidyn`, exit 0).**
- How it ran: script `bench/indextts2_latency.py`, wrapper image
  `jaidyn/jaidyn-render@sha256:b62a5a9c…`, against the warm `comfyui-video`
  service (`jaidyn/comfyui-video@sha256:4d6de3c1…`, node
  `snicolast/ComfyUI-IndexTTS2@5b33e02`, `IndexTTS2Advanced`), the same path as
  Jaidyn's voice jobs. Existing checkpoints, nothing downloaded. Raw results:
  `bench/results-indextts2-20261202/results.json`; WAVs on the NAS at
  `Multimedia/jaidyn-assets/unreviewed/speak-tts-bench-indextts2-20261202/attempt-1/wav/`.
- GPU: tensor's RTX 5090 (`cuda:0 NVIDIA GeForce RTX 5090`).
- Precision: FP32 (`use_fp16=false`, the node default). Node settings as
  Jaidyn uses them: `num_beams` 3, temperature 0.8, top_p 0.85, top_k 30, no
  CUDA kernel. Voice reference `jaidyn_voice_ref.wav` (21.0 s); there is no
  Lester reference clip yet.
- Times are ComfyUI execution time per prompt (server `execution_start` to
  `execution_success`). The node returns the whole sentence at once, so this
  is also the time to first audio.
- Model load: 54.7 s (cold first sentence 57.9 s, the same sentence warm
  3.2 s), after `POST /free` unloaded the cached model.
- 8 Lester sentences of 5 to 22 words, 1.4 to 5.4 s of audio each:

  | Emotion | Per sentence min / median / max (= p95 of 8) | RTF median / max |
  |---|---|---|
  | off (emotion from the reference voice) | 2388 / 4305 / 5935 ms | 1.20 / 1.65 |
  | on (vector happy 0.7, surprised 0.1, calm 0.2, weight 0.8) | 2399 / 4361 / 5139 ms | 1.22 / 1.68 |

  The emotion vector costs nothing measurable. Every sentence took longer
  than the audio it made (RTF above 1).
- Peak VRAM (`/system_stats`, sampled every 100 ms, 1230 samples): torch
  reserved 9184 MiB, device used 9338 MiB.
- **Estimate (not measured), RTX 3060:** the 3060 has 360 GB/s of memory
  bandwidth against the 5090's 1792 GB/s (5.0x) and 12.7 against 104.8 FP32
  TFLOPS (8.2x). Autoregressive decoding at batch 1 is bound by bandwidth and
  kernel launches, so a 3060 is expected to be 2 to 5 times slower: about 5 to
  12 s per sentence at the median and 10 to 30 s at the slowest. At FP32 the
  9.2 GB peak does not fit GPU0's free 6.8 GB.
- **Verdict against the bar:** first audio p95 is 5.9 s on the 5090, about 15
  times the 400 ms bar, and the VRAM bar also fails on GPU0. Settings not
  tried (`num_beams` 1, FP16, a cached speaker condition: the node writes the
  reference to a new temp file per call, so IndexTTS2 recomputes it every
  sentence) were not measured; closing a 15x gap with RTF already above 1
  would take more than any one of them is expected to give (judgment, not measured). IndexTTS2 is
  too slow; under the decision above, Qwen3-TTS is the next candidate.

**Measured: Qwen3-TTS speed (2026-12-02, gpuq job
`speak-tts-bench-qwen3tts-20261202`, client `jaidyn`, pinned to patrick,
state done).**
- Variant: `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` (revision `0c0e305`,
  Apache-2.0). It is the only Qwen3-TTS variant that has both a fixed preset
  speaker and a free-text `instruct` on every call: the 0.6B CustomVoice and
  the Base (voice-clone) models take no instruction, and VoiceDesign builds
  the voice from a text description on every call, so its voice is not fixed.
  Voice: preset speaker `Aiden` (a bench pick, not a decision). Emotion goes in
  through `instruct`, one per sentence:
  - neutral: no instruction;
  - warm: "Speak in a warm, friendly and reassuring tone.";
  - amused: "Speak with dry amusement, wry and lightly amused, as if holding
    back a smile."
- Model files: downloaded from Hugging Face and archived in
  `comfyui-archive/audio_tts/Qwen3-TTS-12Hz-1.7B-CustomVoice/` on the NAS
  (md5 verified on the QNAP, `MANIFEST.md5`, `SOURCE.txt`).
- How it ran: script `bench/qwen3tts_latency.py`, image
  `registry.home.arpa:5000/speak/qwen3tts-bench:20261202-r1`
  (`sha256:fd86c4dc…`, from `bench/qwen3tts_latency.Dockerfile`: pytorch
  2.8.0 cu128, transformers 4.57.3, `qwen-tts` 0.1.1, SDPA attention, no
  flash-attn), run as a gpuq job outside every production container. fp32 and
  bf16 ran as two separate processes, one after the other. Raw results:
  `bench/results-qwen3tts-20261202/{fp32,bf16}/results.json` and `stdout.log`.
- GPU: patrick GPU2, an RTX 3060 12 GB (gpuq's pool GPU on patrick). GPU0
  (Whisper) was not touched.
- Streaming: `qwen-tts` 0.1.1 has no streaming generation. The script reads
  each 80 ms codec frame (12.5 Hz, 16 codebooks) as the talker produces it, and
  decodes audio with the model's causal speech tokenizer: the first chunk after
  2 frames, then every 8 frames, with 25 frames of left context. First audio is
  the time from the call until the first chunk is decoded. Sampling uses the
  model defaults (temperature 0.9, top_k 50), with a fixed seed per sentence.
  Measured difference between the streamed audio and a one-shot decode of the
  same frames: 26.7 to 73.3 dB SNR on sentences 1 to 4 (10 words or fewer) and
  18.6 to 27.2 dB on sentences 5 to 8 (17 to 22 words). The streamed audio drifts
  further from the one-shot decode as the sentence gets longer; whether that
  is audible has not been checked by ear.
- Model load: 3.5 s at fp32, 2.7 s at bf16. The cold first sentence after load
  took 1292 ms (fp32) and 1025 ms (bf16) to first audio; the measured
  sentences followed it.
- The same 8 Lester sentences as the IndexTTS2 run, 5 to 22 words, 1.1 to 7.0 s
  of audio. Min / median / max (= p95 of 8):

  | Precision, emotion | First audio | Full sentence | RTF | Longest playback stall |
  |---|---|---|---|---|
  | fp32, neutral | 311 / 322 / 330 ms | 2.3 / 6.7 / 9.3 s | 1.66 / 1.71 / 1.72 | 1.2 / 3.0 / 4.1 s |
  | fp32, warm | 320 / 322 / 327 ms | 2.0 / 6.3 / 9.8 s | 1.65 / 1.66 / 1.69 | 0.9 / 2.7 / 4.2 s |
  | fp32, amused | 324 / 327 / 335 ms | 2.3 / 6.9 / 11.6 s | 1.66 / 1.67 / 1.73 | 1.1 / 3.1 / 4.7 s |
  | bf16, neutral | 316 / 321 / 324 ms | 2.0 / 7.1 / 9.8 s | 1.70 / 1.70 / 1.75 | 0.9 / 3.1 / 4.2 s |
  | bf16, warm | 318 / 320 / 324 ms | 2.1 / 6.5 / 8.9 s | 1.69 / 1.70 / 1.75 | 1.0 / 2.8 / 4.0 s |
  | bf16, amused | 319 / 321 / 327 ms | 2.6 / 6.9 / 10.6 s | 1.68 / 1.70 / 1.73 | 1.3 / 3.1 / 4.4 s |

  The longest playback stall is the longest gap a listener would hear if each
  chunk were played as soon as it was decoded. The instructions cost nothing
  measurable. bf16 is no faster than fp32.
- Peak VRAM (NVML device used, sampled every 100 ms; torch reserved in
  brackets): fp32 9157 MiB (8634 MiB); bf16 4795 MiB (4266 MiB). At fp32 the
  model does not fit GPU0's free 6.8 GB beside Whisper; at bf16 it does.
- **Verdict against the bar:** first audio p95 is 324 to 335 ms at both
  precisions and with every emotion, under the 400 ms bar. But generation runs
  at RTF 1.65 to 1.75 on the 3060, slower than speech, so a streamed sentence
  stops for 0.9 to 4.7 s partway through, and a whole sentence takes 2 to
  11.6 s. Qwen3-TTS 1.7B meets the first-audio bar but cannot stream a
  sentence without gaps on this GPU in this setup. Not measured: CUDA graphs or
  `torch.compile`, flash-attn, and the 0.6B model (which has no `instruct`).
- Sample WAVs (fp32, sentence 6, "Before we change anything…"):
  `Multimedia/jaidyn-assets/unreviewed/speak-tts-bench-qwen3tts-20261202/attempt-1/fp32/`
  `neutral_06.wav`, `warm_06.wav` and `amused_06.wav`. Every sentence at both
  precisions is in the same folder tree, under `fp32/` and `bf16/`.

**Measured: Qwen3-TTS speed-ups (2026-12-03, gpuq jobs
`speak-tts-bench-qwen3tts-speed-20261203a` and `…-20261203b`, client
`jaidyn`, pinned to patrick for the RTX 3060, both state done, exit 0).**
- Question: can Qwen3-TTS on the 3060 reach RTF < 1 with no stall inside a
  sentence? Each variant changes one thing from the 2026-12-02 bf16 run and
  runs as its own process: same 8 Lester sentences, same three emotion
  conditions, same seed, speaker `Aiden`, bf16, SDPA. Each variant first runs
  3 warm-up sentences, which are not counted. Variant A re-measures the old
  setup inside the same job.
- How it ran: `bench/qwen3tts_latency.py` with new required flags `--loop`
  (`hf` or `graph`), `--compile` (`off` or `layers`), `--attn`
  (`flash_attention_2` added), `--warmup` and `--max-seq-len` (1024). Image
  `registry.home.arpa:5000/speak/qwen3tts-bench:speed-20261203`
  (`sha256:d48a693d…`, from `bench/qwen3tts_latency.Dockerfile`, which now
  adds gcc for Triton and the flash-attn 2.8.3 wheel). Raw results:
  `bench/results-qwen3tts-speed-20261203/{a,b}/<variant>/results.json`, plus
  `job.json` and `stdout.log` for each job.
- The 0.6B model (`Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`, revision `85e237c`,
  Apache-2.0) was not in the NAS archive. It was downloaded from Hugging Face
  and archived in `comfyui-archive/audio_tts/Qwen3-TTS-12Hz-0.6B-CustomVoice/`
  (13 files, md5 verified on the QNAP). Its `speech_tokenizer/model.safetensors`
  is md5-identical to the 1.7B's. The gpuq input set is
  `jaidyn-inputs/speak-qwen3tts-customvoice-0b6-85e237c`.
- The graph loop (`bench/qwen3tts_graphs.py`) replaces `talker.generate`
  with its own loop. That loop uses a static KV cache: one CUDA graph runs the
  talker's one-frame decode step, and a second runs the code predictor's whole
  15-step loop for one frame, sampling included. The method is adapted from
  `faster-qwen3-tts` 0.5.4 (MIT), which needs transformers 5 and so was not
  used directly. Sampling matches qwen-tts's: temperature 0.9, top-k 50,
  repetition penalty 1.05 and the same suppressed tokens. Correctness was
  checked on CPU with `bench/qwen3tts_graphs_parity.py`. With greedy decoding,
  the static-cache loop (run eagerly) gives codec frames identical to
  qwen-tts's own generate on two sentences of the 0.6B and on one sentence of
  the 1.7B. The 1.7B check covers the talker-to-predictor projection, which the
  0.6B lacks. With sampling, the graph runs' audio lengths fall in the same
  range as the baseline's: 1.12 to 6.48 s against 1.12 to 6.32 s.
- Results on patrick's RTX 3060, min / median / max over all 24 sentences
  (8 sentences × 3 emotions). The stall column is each sentence's longest
  playback stall:

  | Variant | First audio | RTF | Longest stall | Peak VRAM (NVML) |
  |---|---|---|---|---|
  | A: 1.7B, HF loop (baseline re-run) | 312 / 320 / 343 ms | 1.65 / 1.70 / 1.76 | 0.9 / 3.0 / 4.4 s | 4795 MiB |
  | B: 0.6B, HF loop | 313 / 319 / 330 ms | 1.65 / 1.69 / 1.71 | 1.5 / 4.1 / 11.4 s | 3503 MiB |
  | C: 1.7B, HF loop, `torch.compile` per decoder layer | 310 / 324 / 369 ms | 1.67 / 1.73 / 1.99 | 0.9 / 3.2 / 6.6 s | 4839 MiB |
  | D: 1.7B, CUDA-graph loop, chunks of 8 | 109 / 110 / 132 ms | 0.48 / 0.49 / 0.54 | 131 / 132 / 136 ms | 5159 MiB |
  | E: 1.7B, HF loop, flash-attn 2 | 359 / 365 / 429 ms | 1.93 / 1.94 / 2.12 | 1.4 / 4.1 / 6.3 s | 4769 MiB |
  | F: as D, chunks of 4 | 110 / 111 / 142 ms | 0.54 / 0.54 / 0.58 | 0 / 0 / 1.3 ms | 5181 MiB |
  | G: as D, chunks of 2 | 109 / 111 / 114 ms | 0.61 / 0.64 / 0.65 | 0 / 0 / 0 ms | 5189 MiB |

  All variants decode their first chunk after 2 frames and keep 25 frames of
  left context. A to E then decode every 8 frames.
- What the numbers show:
  - The HF loop is bound by per-step overhead, not by the GPU's arithmetic.
    The 0.6B model, with half the talker width, runs at the same RTF as the
    1.7B (1.69 against 1.70).
  - Removing that overhead with CUDA graphs cuts RTF from 1.70 to 0.49, and
    first audio from 320 ms to 110 ms.
  - D's remaining ~132 ms stall comes from the chunk schedule. A 2-frame first
    chunk holds 160 ms of audio. The next 8 frames take about 313 ms to
    generate at RTF 0.49, so the listener waits. With 4-frame chunks (F), the
    longest stall over 24 sentences is 1.3 ms. With 2-frame chunks (G), it is
    0. Smaller chunks cost RTF (0.54 and 0.64) because they mean more decoder
    calls.
  - `torch.compile` per layer gave nothing. Dynamo hit its recompile limit (8)
    on both the talker and predictor layers, on the DynamicCache's
    `is_initialized` guard and a KV stride mismatch, so most calls ran
    uncompiled. Its first warm-up sentence took 24.5 s to first audio. It was
    not tuned further: the graph loop already removes the overhead that
    compile would target.
  - flash-attn 2 is slower than SDPA at batch 1 (RTF 1.94 against 1.70).
  - Graph capture adds 1.2 s after model load. The first sentence after
    capture took 298 to 304 ms to first audio, and later ones about 110 ms.
- Combination: the graph loop was the only winner, so nothing else was
  combined with it. Only its chunk size was varied (F, G).
- 0.6B and emotion: qwen-tts 0.1.1's `generate_custom_voice` drops `instruct`
  for the 0.6B model. The bench passes the instruction to `model.generate`
  anyway, to see what the model does with it. Across the 8 sentences, speaking
  rate falls from 2.96 words/s (neutral) to 2.44 (warm) and 1.89 (amused), and
  the level falls about 2 dB. Amused sentence 6 ran to 16.5 s of audio, where
  the 1.7B gives 5.3 s. The 1.7B over the same three conditions: 3.61, 3.72 and
  3.37 words/s. Median pitch per condition (librosa pyin) differs by up to 13
  Hz between two runs of the same condition (A and D, neutral), so pitch
  cannot show emotion in a sample this size. On the 0.6B, an instruction drags
  the speech out instead of changing its tone. Nobody has listened to the
  files.
- **Verdict against the bar:** the 1.7B CustomVoice on the RTX 3060, in bf16
  with the CUDA-graph loop and 4-frame chunks, streams at RTF 0.54. It gives
  first audio in 110 to 142 ms and no stall over 1.3 ms in any of the 24
  sentences, at 5.2 GB VRAM. That meets RTF < 1 with no stall inside a
  sentence. The 0.6B model, `torch.compile` and flash-attn each give no
  speed-up. None of this is wired into the daemon.
- WAVs for every sentence of every variant are under
  `Multimedia/jaidyn-assets/unreviewed/speak-tts-bench-qwen3tts-speed-20261203a/attempt-1/<variant>/`
  (A to E) and `…-20261203b/attempt-1/<variant>/` (F, G).

**Measured: Qwen3-TTS soft voice and weak emotion (2026-12-04, gpuq jobs
`speak-tts-probe-qwen3tts-20261204a-tensor` and `…b-tensor`, client `jaidyn`,
both state done, exit 0).**
- What prompted it: on a call on 2026-12-04 Frank heard the variant F clips of
  sentence 7 ("The short answer is yes…", speaker `Aiden`) through `play_clip`.
  He found the voice soft, not as crisp and loud as the Kokoro voice, and
  heard almost no difference between neutral, warm and amused.
- Where it ran: tensor's RTX 5090, not the 3060. patrick could not start a GPU
  container that day: an apt upgrade at 06:33 moved the NVIDIA userspace to
  580.196.07 while the loaded kernel module stayed 580.178.04 (`nvidia-smi`:
  "Driver/library version mismatch", `/var/run/reboot-required` present). The
  probe measures the voice, not speed, so the GPU model does not matter. The
  same two jobs pinned to patrick (`…20261204a` and `…20261204b`) were
  submitted first and were still queued when this was written.
- How it ran: `bench/qwen3tts_voice_probe.py`, image
  `registry.home.arpa:5000/speak/qwen3tts-bench:probe-20261204`
  (`sha256:d842d646…`), same settings as variant F (bf16, SDPA, CUDA-graph
  loop, 4-frame chunks). One sentence (sentence 7), 2 to 4 seeds per
  condition, 186 clips on the CustomVoice model and 32 on VoiceDesign.
  Measured afterwards on the Mac with `bench/qwen3tts_probe_analyze.py`:
  loudness (LUFS, ffmpeg `ebur128`), brightness (`hf_lf_db`: energy above
  4 kHz against energy below 1 kHz), harmonics-to-noise ratio, pitch, and the
  daemon's own mood model (arousal, valence) and speaker model on the CPU.
  Raw results, per-clip metrics and the tables:
  `bench/results-qwen3tts-fix-20261204/{custom,design}/`.
- The 1.7B VoiceDesign model (`Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`, revision
  `5ecdb67`, Apache-2.0) was not in the NAS archive. It was downloaded from
  Hugging Face, checked against the Hub's sha256, and archived in
  `comfyui-archive/audio_tts/Qwen3-TTS-12Hz-1.7B-VoiceDesign/` (13 files,
  `MANIFEST.md5`, `SOURCE.txt`). The gpuq input set is
  `jaidyn-inputs/speak-qwen3tts-voicedesign-5ecdb67`.
- The Kokoro reference: `bench/kokoro_reference_clip.py` makes sentence 7 the
  way the daemon does (`KPipeline`, Lester's blend `bm_fable` 0.6 + `bm_lewis`
  0.4, speed 1.15), on the Mac's CPU instead of CUDA.
- The daemon's path: Kokoro's output and a `play_clip` clip both go through
  `speak_telegram.to_call_pcm` (speak_telegram.py:366) and nothing else:
  resample to 48 kHz, clip to ±1, 16-bit stereo. There is no gain and no
  normalisation for either, so the clip path skips nothing.

  **Problem 1: soft, not crisp.**

  | Clip (sentence 7) | Loudness | Peak | Above 4 kHz vs below 1 kHz | Harmonics-to-noise |
  |---|---|---|---|---|
  | Kokoro, Lester | −26.7 LUFS | −6.6 dBFS | −12.4 dB | 8.2 dB |
  | Kokoro, Angie (`af_sarah`) | −23.9 LUFS | −4.6 dBFS | −13.4 dB | 11.4 dB |
  | Qwen `Aiden`, variant F neutral (the clip heard) | −20.5 LUFS | −1.6 dBFS | −18.9 dB | 12.0 dB |
  | Qwen `Aiden`, variant A neutral | −19.9 LUFS | −2.3 dBFS | −18.9 dB | 12.1 dB |

  - Level is not the cause. The Qwen clip is 6 LU louder than Lester's Kokoro
    voice, not quieter.
  - Timbre is the cause. Band by band, `Aiden` carries 8 to 9 dB more energy
    than Lester's Kokoro below 1 kHz and the same energy above 3 kHz (within
    2 dB). Relative to its own level the voice has 6.5 dB less high-frequency
    energy, which is what "not crisp" describes. The "not as loud" impression
    is not explained by the signal the daemon sends; whether the phone's
    speaker or Telegram's codec turns the extra low end into a quieter result
    was not measured.
  - It is not breathy: its harmonics-to-noise ratio is higher than Kokoro's.
  - It is the preset speaker, not the pipeline. One pass or 4-frame chunks
    decode the same frames to the same brightness (−19.15 dB both). fp32
    against bf16 (the 2026-12-02 clips): −18.4 against −18.9 dB. Talker
    temperature 0.9, 0.7, 0.5, 0.3, top-p 0.8, and the code predictor at
    temperature 0.5 or greedy: −18.8 to −21.0 dB, inside the spread between
    seeds (about ±1.5 dB). Variant A matches variant F.
  - `Aiden` is the darkest of the nine preset speakers (two seeds each):
    `aiden` −19.2, `ono_anna` −17.8, `ryan` −16.0, `dylan` −15.4, `eric`
    −14.6, `serena` −13.1, `vivian` −11.9, `sohee` −8.8, `uncle_fu` −6.3 dB.
    `Ryan`, the other English-native speaker, is 3 to 4 dB brighter and comes
    out quieter (−25.6 LUFS against −19.1).
  - An instruction does not fix it. "Speak loudly and clearly, with crisp
    articulation and a bright, energetic voice." gives `Aiden` −19.1 dB
    against −19.9 dB with no instruction, inside the seed spread.
  - What does fix the measurement: one fixed filter per voice.
    `bench/tts_clip_match.py` gives the clip Kokoro's long-term spectrum (cut
    only, about −10 dB at 200 to 400 Hz falling to −2 dB above 3 kHz) and then
    one gain. The `Aiden` clip then measures −12.7 dB against Kokoro's −12.4,
    and at −23 LUFS (3.7 LU louder than Lester's Kokoro) peaks at −3.0 dBFS.
    A VoiceDesign voice described as "clear, bright, crisp" measures −13.7 dB
    with no filter.

  **Problem 2: the instruction barely changes the delivery.**
  - The instruction is passed correctly and the graph loop does not drop it.
    The bench builds it exactly as qwen-tts's `generate_custom_voice` does
    (`<|im_start|>user\n{instruct}<|im_end|>\n`, embedded and put in front of
    the text). The talker's prefill grows by the instruction's tokens on the
    graph loop (32 tokens with none, 47 with the bench's warm, 55 with the
    bench's amused). With greedy decoding, the frames with and without the
    instruction differ from frame 1 on both loops. On the GPU in bf16 the two
    loops' greedy frames also differ from each other from frame 2 or 3, with
    or without an instruction (they are identical on the CPU in fp32, the
    2026-12-03 parity check), so the paths were compared on the measurements
    below instead.
  - The model card's CustomVoice examples are short and strong: "Very happy."
    and 用特别愤怒的语气说 ("say it in a very angry tone"). The bench's two
    were mild: "warm, friendly and reassuring" and "dry amusement".
  - Mood-model arousal (0 to 1; mean ± spread over 4 seeds) and median pitch:

    | Instruction | `Aiden`, graph loop | `Aiden`, qwen-tts loop | `Ryan`, graph loop |
    |---|---|---|---|
    | none | 0.49 ± 0.03, 149 Hz | 0.46 ± 0.03, 129 Hz | 0.46 ± 0.08, 133 Hz |
    | bench warm | 0.51 ± 0.04, 135 Hz | 0.47 ± 0.05, 141 Hz | 0.48 ± 0.06, 135 Hz |
    | bench amused | 0.42 ± 0.03, 132 Hz | 0.44 ± 0.02, 132 Hz | 0.51 ± 0.05, 141 Hz |
    | "Very happy." | 0.55 ± 0.03, 160 Hz | 0.48 ± 0.02, 142 Hz | 0.66 ± 0.07, 198 Hz |
    | "Speak in a very angry tone." | 0.52 ± 0.03, 148 Hz | 0.52 ± 0.07, 148 Hz | 0.74 ± 0.03, 195 Hz |
    | "Very sad." | 0.35 ± 0.08, 126 Hz | not run | 0.26 ± 0.05, 118 Hz |
    | very fast, excited, high pitch | 0.64 ± 0.03, 185 Hz | not run | 0.77 ± 0.05, 245 Hz |
    | very slow, low, serious | 0.46 ± 0.05, 144 Hz | not run | 0.26 ± 0.09, 120 Hz |

  - Three causes, in order of size. First, the bench's mild instructions do
    almost nothing on either speaker: warm and amused sit inside the spread
    between two seeds of the same instruction. Second, `Aiden` follows
    instructions weakly: only the extremes (sad, excited) move it, where
    `Ryan` moves three to five spreads on happy, angry, sad, excited and
    serious. Third, sentence 7 is neutral in content.
  - Variant A's loop and variant F's loop give the same small effects on
    `Aiden`, so the CUDA-graph path loses nothing.
  - The instructions in Chinese do the same as in English ("very happy": 0.52
    against 0.55 on `Aiden`, 0.63 against 0.66 on `Ryan`).
  - What the model renders is energy: pitch, pace and arousal. Valence (the
    pleasant-to-unpleasant score) stays at 0.44 to 0.56 for every instruction
    except `Ryan` with the laughing instruction (0.64 ± 0.12) and with "Very
    happy." (0.52 ± 0.13). Warm and amused, as distinct from neutral, did not
    show on any voice.
  - Strong instructions change the length: `Ryan` takes 5.6 to 7.8 s for most
    of them and 10.6 ± 3.0 s with the laughing instruction (7.2 s neutral).
    Whisper transcribes all 17 call clips word for word.
  - VoiceDesign (one British voice description with the emotion appended)
    follows about as well as `Ryan`: arousal 0.61 neutral, 0.71 angry, 0.76
    excited, 0.41 serious (pitch 90 Hz against 160 Hz). But it does not hold
    one voice. The speaker-model cosine between two seeds of the same
    description is 0.79 to 0.91, against 0.94 to 0.99 for a preset speaker,
    and its neutral pitch spreads ±54 Hz between seeds. The other variants
    take no instruction (0.6B CustomVoice, Base).
- Nobody has listened to these clips; every statement above is a measurement.
- Call clips (24 kHz, 16-bit mono, sentence 7, 5.2 to 13.9 s), made by
  `bench/qwen3tts_fix_clips.py` into
  `bench/results-qwen3tts-fix-20261204/call-clips/` (the WAVs are gitignored;
  `clips.json` and `levels.json` beside them record the source take,
  instruction, seed and levels of each). The P2 clips are the model's output
  untouched, the typical seed of each condition. Every probe WAV is under
  `Multimedia/jaidyn-assets/unreviewed/speak-tts-probe-qwen3tts-20261204a-tensor/attempt-1/custom/`
  and `…b-tensor/attempt-1/design/`.
- None of this is wired into the daemon.

**Decision: the mood tag format.**
- The model writes `[mood: amused]` at the start of a sentence. That mood holds
  for the following sentences until the next tag.
- The tag set is neutral, calm, warm, amused, excited, serious, concerned, sad.
- Text with no tag is spoken neutral.
- An unknown mood raises a ValueError before anything is spoken or dialed. The
  persona ValueError works the same way.
- A new `split_moods(text) -> list[tuple[str, str]]` sits beside
  `split_sentences` (speak_engines.py:64). `_speak` runs it before `plain()`, so
  the tags never reach the engine as text.
- `synthesize_segments` takes the (mood, sentence) pairs. The engine wrapper
  maps each mood to the engine's control:
  - Qwen3-TTS: an instruction string.
  - IndexTTS2: an emotion vector.
  - Chatterbox: `exaggeration` and `cfg_weight`.
- The same parsed text feeds the hold/continue replay cache, so a sentence
  replayed after "continue" keeps its mood.
- The greeting and switch announcements (`synthesize`, speak_engines.py:259)
  parse tags the same way.
- The protocol stays at version 4: the tags travel inside `text`.

**Decision: order of deployment.**
- The daemon with tag parsing ships first.
- The `_SPEAKER_NOTE` mood-tag rule in speak_server.py ships after it. A client
  that tells the model to write tags would otherwise reach an old daemon, and
  Kokoro would read the tag aloud.

### 13.5 Releases

1. **Input mood.** Calibration script, SER in the daemon, header line,
   `LABEL_EVENT` and clip fields, `_SPEAKER_NOTE` text. No engine change.
   - Gate: unit tests in a local venv;
   - `mood_ms` p95 at or under 100 ms;
   - an independent code review;
   - then deploy (`docker compose up --build -d` on patrick).
2. **TTS bake-off.** The gpuq job and the WAVs for Frank. No change to the
   daemon.
3. **Engine swap and mood tags.** The winner replaces Kokoro in `Engines`.
   - Persona voices are re-expressed as above.
   - `split_moods`, the daemon ships, then the client note ships.
   - Gate: tests, an independent review, and one live call.
   - Rollback: redeploy the last Kokoro image. The persona registry keeps the
     Kokoro blends in a `.pre-mood` backup.

Every downloaded model is copied into the NAS archive
(`comfyui-archive/audio_tts/` or `comfyui-archive/audio_ser/`), so a rebuild
restores it from the NAS and does not download it again.

### 13.6 Owner decisions and release 1 record

**DECISIONS (Frank, 2026-12-02, call ~16:30 PT).** These are decisions, not
measured properties of the system.
- Release 1, the input mood tag (13.3), ships now: the dimensional model in the
  daemon on GPU0, scores read against his baseline from the kept reply clips,
  and a `[mood: ...]` line under `[speaker: ...]`, display only.
- The model's non-commercial licence (CC-BY-NC-SA-4.0) is accepted: this is
  personal use.
- Output engine: IndexTTS2 is tried first (recorded in 13.4, with its measured
  speed). A Qwen3-TTS bake-off runs only if IndexTTS2 is too slow for calls.
  Chatterbox is dropped from the 13.4 candidates.
- Still open, decided after the speed check: bf16 for the TTS engine, and
  whether it replaces Kokoro.
- A per-reply mood failure drops the line and logs a warning (degrade the
  decoration, not the display). A model load failure, or a missing or invalid
  baseline file, stops the daemon.

**Verified facts (release 1 build, 2026-12-02).**
- Model `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim`, pinned to
  revision `6eba34a2485ea31cb03600241787c3a5edab8626`; licence in the model card
  CC-BY-NC-SA-4.0. `config.json` `id2label` gives the output order arousal,
  dominance, valence. The feature extractor is 16 kHz with `do_normalize` true,
  which matches the 16 kHz capture. Weights are fp32 (661 MB safetensors, 12
  layers). The model card's custom `EmotionModel` (wav2vec2, mean pooling over
  time, tanh regression head) loads with no missing or unexpected keys, and
  scores silence at 0.546 / 0.606 / 0.404 (arousal, dominance, valence), as the
  card shows.
- The NAS archive held no SER model. The model was downloaded once and copied to
  `/share/models/comfyui-archive/audio_ser/wav2vec2-large-robust-12-ft-emotion-msp-dim/`
  with `MANIFEST.md5` (all files md5-verified on the QNAP) and `SOURCE.txt`.
  The daemon downloads it into the `speak_models` volume (the HF cache) on
  its first start, as it does the speaker model.
- Calibration (`scripts/calibrate_mood.py`, CPU, on a copy of the 218 files in
  `SPEAK_REPLY_CLIPS_DIR`): 31 clips labelled Frank with at least 1.0 s of
  speech.

  | Dimension | Median | Spread (1.4826 x MAD) |
  |---|---|---|
  | arousal | 0.5448 | 0.0522 |
  | valence | 0.4864 | 0.1238 |
  | dominance | 0.5762 | 0.0417 |

  Shares of the 31 clips: neutral 58.1%, tired 22.6%, amused 12.9%, calm 6.5%,
  the rest 0. No label other than neutral or calm is over 25%, so the 13.3
  thresholds stand unchanged.

**Builder decisions (release 1).**
- The scored span is the one a reply clip keeps: from the later of the 0.5 s
  pre-roll and the first worded Whisper segment, to the end of the last. Speech
  is the sum of the worded segments; under 1.0 s gives `[mood: too short]`.
- Speech longer than 10 s is split into k equal windows of at most 10 s, scored
  as one batch, and the outputs averaged. This bounds the attention cost of a
  long reply.
- The baseline is `SPEAK_MOOD_BASELINE_FILE` (`/var/lib/speak/mood_baseline.json`
  in speak_state), a required setting. The file carries a version, the model and
  its revision; a file for another model or revision, under 20 clips, or with a
  spread under 0.001 is refused. The calibration script refuses to overwrite a
  file. (Release 1 also exited 2 when a label passed a 25% share; that check
  went with the fixed thresholds, below.)
- The release 1 baseline clips were kept before Whisper segments became
  word-timed (12.7, third amendment, commit 33440b5). The recalibrated
  baseline below replaces it.
- Installing the baseline follows the voiceprint precedent: `docker cp` into the
  volume while no call is connected; the daemon reads it at start.
- `Engines.load` times 20 passes on 2 to 30 s of audio after warming, and logs
  p50, p95 and max with GPU memory allocated and reserved. Live per-reply timing
  is `mood_ms` in each `LABEL_EVENT` record (`call_debug`).

**DECISION (Frank, 2026-12-02 call): mood is learnt from his real replies.**
This is a decision, not a measured property of the system.
- There is no acted calibration session. The thresholds are re-set over time
  from the distribution of his real turns.

**Builder decisions (recalibration, 2026-12-02), carrying out that decision.**
- Every scored reply (any speaker) is appended to the turn log,
  `SPEAK_MOOD_TURNS_FILE` (`/var/lib/speak/mood_turns.jsonl` in
  speak_state), a required setting. Each line holds `at`, `call`, `speaker`,
  the raw arousal, valence and dominance, the label shown, and the baseline it
  was read against. Why a new file: the reply clips are pruned at 500 MB and
  their sidecars hold only z-scores against the baseline of the day, so they
  cannot carry the history. The log is never pruned (about 250 bytes a turn).
- His corrections are ground truth, kept in the repo in
  `data/mood/corrections.json`: each names a turn by its `at`, the labels he
  allows for it, and what he said. A correction must allow neutral.
- `scripts/calibrate_mood.py baseline` runs on a workstation. It reads the
  seed (`data/mood/turns_seed.jsonl`: the 131 kept clips of 2026-12-02 from
  before the turn log existed, scored on the CPU) and a `docker cp` of the
  turn log. It keeps the turns labelled Frank and writes the baseline
  (version 2):
  - Median and spread (1.4826 x MAD) of each dimension over his turns.
  - Thresholds start at quantiles of his z-scores: `a_hi` and `v_hi` at the
    85th percentile, `a_lo` and `v_lo` at the 15th, `a_tired` at the 7.5th.
  - While a corrected turn reads as a label he ruled out, that label's edge
    moves 0.05 past it: `a_hi` up for excited, angry and frustrated; `v_hi`
    up for amused; `a_tired` down for tired; `a_lo` down for calm; `v_lo`
    down for sad. Angry and excited border frustrated on valence, so when he
    rules one of them out but allows frustrated, the valence edge moves
    instead (`v_lo` down for angry, `v_hi` up for excited); the turn stays
    high-arousal and no other turn leaves the high-arousal labels. Each
    threshold moves one way only, so the loop ends.
  - The seed step (`calibrate_mood.py seed`) takes a required `--before`
    time and scores only clips from before it, so a reply the turn log also
    holds is not counted twice. Seed lines whose clip showed no mood (release
    1 sidecars) carry the mood `unscored (release 1 sidecar)`.
- Cadence: the PM runs it weekly, on Monday at the 06:00 prep, and also after
  each new correction from Frank. Installing follows the voiceprint
  precedent: `docker cp` the new file over `SPEAK_MOOD_BASELINE_FILE` while
  no call is connected, then restart the daemon, which reads the file at
  start. When the baseline version changes (release 1's version 1 to this
  version 2), the new file goes into the volume before the image is
  rebuilt: the new daemon refuses the old version and would not start.
  (Verified fact, 2026-12-02 20:23 PT: deploying fa36ac6 before the version
  2 file was installed crash-looped the daemon on "not a mood baseline of
  version 2" until the file went in. The CLAUDE.md deploy section now opens
  with this check.)
- Installed 2026-12-02 20:23 PT: version 2, `made_at`
  2026-12-02T20:23:36-08:00, 75 turns, 21 corrections, with the
  thresholds of the recalibration record above.

**Verified facts (2026-12-02 defects, from the Loki log of `speak-telegram`
and the kept clips).**
- At 18:59:35 PT an acted angry line ("I've had it with you...") scored
  arousal +3.7, valence +0.3 and read neutral: the release 1 rules had no
  label for high arousal with valence between -0.5 and +1.
- On the tutoring call (call `ecea8eca:1`, 18:58 to 19:41 PT) his replies read
  tired on 20 turns, at arousal -1.3 to -6.0, and frustrated once (19:22:02,
  arousal +1.5, valence -1.1). At 19:22:50 he said: "The emotion is
  incorrect. I'm not tired or frustrated." He was calm and focused, working
  the math in his head. Those 21 turns are the corrections, each allowing
  calm or neutral. The release 1 baseline's spreads (arousal 0.052, from 31
  clips) were narrower than his real spread, so a quiet voice gave extreme
  negative arousal, and tired matched on arousal and dominance alone.
- The acted test lines at 18:59:02 and 18:59:35 read "unverified (under the
  Frank threshold)" because of speaker verification, not mood: the call was
  not yet authenticated (the first reply had 1.6 s of speech, too little to
  verify), and the chunks scored 0.926 and 0.932 against ACCEPT 0.955 and
  0.959 (between REJECT 0.80 and ACCEPT). The first natural long reply, at
  19:00:39 (0.987), authenticated the call.

**Recalibration record (2026-12-02, 75 turns labelled Frank, 21 corrected).**

| Dimension | Median | Spread (1.4826 x MAD) |
|---|---|---|
| arousal | 0.5317 | 0.0681 |
| valence | 0.5067 | 0.0938 |
| dominance | 0.5548 | 0.0504 |

- Thresholds: `a_hi` +1.42, `a_lo` -1.71, `a_tired` -2.45, `v_hi` +1.04,
  `v_lo` -1.78. The corrections moved `a_hi` (from +0.67, past the 19:22:02
  turn), `v_lo` (from -1.23, same turn) and `a_tired` (from -2.32, past
  19:39:42).
- All 21 corrected turns now read calm (10) or neutral (11). The acted line
  of 18:59:35 reads frustrated (arousal +3.0, valence +0.2 against this
  baseline).
- Shares of his 75 turns: neutral 60.0%, calm 16.0%, amused 14.7%, frustrated
  5.3%, sad 2.7%, excited 1.3%, angry and tired 0.

## 14. Where a call turn's time goes (measured 2026-12-02)

### 14.1 What the owner asked

Frank wants calls to feel more fluid (2026-12-02). This section measures each
stage of one conversational turn and ranks the changes by seconds saved.
14.2-14.7 are the measurement and the recommendation. 14.8 is what was built
from them: the changes the owner does not hear (the chime not waited for, the
two log lines), and early Whisper, built and rejected by the owner. The silence wait (rule 2 of 14.7) is
unchanged: its length is the owner's decision.

### 14.2 Data (Verified)

- Source: the `speak-telegram` container log on patrick
  (`docker --context patrick logs -t`) and the reply-clip sidecars in
  `/var/lib/speak/replies` (copied out with `docker cp`; nothing was run in
  the container). Code at commit 2960356.
- The container was recreated at 14:57 PT, so its log holds the calls of
  15:00-15:40 PT (9 calls) and 17:58-18:15 PT (one 17-minute call, the quiz).
  The log has no call between 15:40 and 17:58 PT. The 109 sidecars reach back
  to 11:00 PT, but a sidecar has only its save time, so stages are measured
  from the log alone.
- Turns: 48 captures (listen, converse and call greetings), 39 of them a
  converse that followed a reply on the same call. The quiz call alone gives
  25 captures and 24 converse turns.
- All times come from one clock (the daemon's). Percentiles are linear
  interpolation.

### 14.3 How each stage works today (Verified, file:line at 2960356)

- (a) End-of-speech wait. `record()` plays the ear-open cue (0.2 s silence
  plus a 0.5 s 880 Hz tone, speak_telegram_daemon.py:867-868) and then
  `_capture` feeds 32 ms blocks to Silero (speak_telegram.py:1582-1608). The
  VAD is a `VADIterator` with `min_silence_duration_ms = silence_seconds *
  1000` and `speech_pad_ms=300` (speak_telegram.py:401-410); the capture ends
  on its "end" event (speak_telegram.py:1601-1602). `silence_seconds`
  defaults to 2.0 in the MCP tools (speak_server.py:722, 743, 773), and the
  captured audio keeps 0.5 s of pre-roll (speak_telegram.py:70, 1599).
- (b) Whisper. Runs only after the capture ends, on the whole reply:
  faster-whisper large-v3-turbo, `beam_size=1`, `vad_filter=False`
  (speak_engines.py:274-278), called from `_capture`
  (speak_telegram_daemon.py:872-875), which logs "listen: Xs of audio
  transcribed in Ys".
- (c) Speaker scoring. After Whisper the rising chime (0.10 s + 0.14 s,
  speak_tone.py:36-39) is played and waited for
  (speak_telegram_daemon.py:895), then `label_transcript` scores the reply
  (speak_telegram_daemon.py:899, speak_speakers.py:174), logged as "listen:
  speaker ... in Zs" (speak_telegram_daemon.py:915). The clip is then saved
  and offered to the voiceprint (speak_telegram_daemon.py:917-918) before the
  reply returns.
- (d) Claude's turn. The reply travels daemon to MCP server to Claude Code;
  the model writes the whole next `converse(text)` and the MCP server sends it
  (speak_server.py:381-386). The daemon logs "converse from ...: started"
  when it takes the request (speak_telegram_daemon.py:1286).
- (e) TTS to first audio. Already streamed: `synthesize_segments` yields one
  Kokoro segment per sentence (speak_engines.py:237-257) and `play_watched`
  queues each as it is made (speak_telegram.py:1441); `first_audio_ms` is the
  time to the first queued segment (speak_telegram.py:1402-1403), reported in
  `speech_stream_done`.
- (f) Playback. The reply's audio length (`speech_stream_done.audio_ms`),
  then the 0.7 s ear-open cue before Frank can be heard again.

### 14.4 Measured per stage

| Stage | How measured | All calls n | median | p90 | Quiz call median | p90 |
|---|---|---|---|---|---|---|
| (a) end-of-speech wait | captured length − 0.5 s pre-roll − Whisper's speech span (sidecar `seconds`) | 48 | 2.20 s | 3.39 s | 2.24 s | 3.56 s |
| (b) Whisper | "transcribed in" figure | 48 | 0.60 s | 0.70 s | 0.60 s | 0.76 s |
| (c) speaker scoring | "speaker ... in" figure | 48 | 0.05 s | 0.14 s | 0.06 s | 0.13 s |
| (b) end to reply ready | chime + (c) + clip + voiceprint | 48 | 0.29 s | 0.39 s | 0.29 s | 0.39 s |
| (d) Claude's turn | reply ready (last log line of the listen) to the next "converse ... started" | 39 | 3.35 s | 11.43 s | 2.49 s | 5.15 s |
| (e) TTS to first audio | "started" to the first `playback_queued` | 39 | 0.12 s | 0.17 s | 0.13 s | 0.16 s |
| (f) playback | `speech_stream_done.audio_ms` | 39 | 22.9 s | 34.4 s | 24.0 s | 35.8 s |
| Frank's last word to Lester's first audio | (a)+(b)+(c)+chime+(d)+(e) per turn | 39 | 6.68 s | 16.18 s | 5.96 s | 9.22 s |

Notes on the figures:
- (a) is set by construction to 2.0 s of Silero silence. The measured 2.20 s
  median carries Whisper's span error; the high values (3.4-3.9 s) are turns
  where Whisper ended the span early, the low ones (0.05-1.0 s) where it ran
  the span into the silence. 2.0-2.3 s is the real wait.
- Whisper's one slow run, 4.5 s on 29.2 s of audio at 15:04, was the first
  capture after a call connected; every other run took 0.5-1.4 s.
- (d) does not grow with the reply's length: across 37 turns with (d) under
  15 s the correlation with the reply's spoken length is r = 0.09, and the
  median is 3.06 s for replies under 20 s against 3.43 s for longer ones. The
  slow turns (9.8-33.1 s) are turns where Claude did tool work (checks,
  agents) before answering. The quiz call, with no tool work, had a 2.49 s
  median and a 1.19 s minimum.
- (e) is already near zero: TTS streaming is done.
- Of the median 6.7 s Frank waits, 2.2 s is the silence wait, 0.9 s is
  Whisper, chime and scoring, 3.35 s is Claude, and 0.12 s is TTS.

### 14.5 Pauses in Frank's speech (Verified, energy estimate)

To size a shorter silence wait, the 64 kept reply clips of 2 s or more were
scanned for their longest internal pause (20 ms frames, speech = 12 dB over
the clip's 10th-percentile frame, at least −55 dBFS; an energy estimate, not
Silero). The share of replies with a pause at least this long:

| Pause | 0.6 s | 0.8 s | 1.0 s | 1.2 s | 1.5 s | 2.0 s |
|---|---|---|---|---|---|---|
| Replies | 39% | 27% | 16% | 8% | 2% | 0% |

The 2.0 s column is 0% by construction: a longer pause would have ended the
capture. The median longest pause is 0.54 s, p90 1.14 s, max 1.70 s.

### 14.6 Stages not logged, and the one line that captures each

- Frank's real end of speech and his response time. Add to `_capture`
  (speak_telegram.py, at the `return` on the "end" event) one line: "capture:
  %.2fs of speech, first speech %.2fs after the ear opened, ended after
  %.2fs of silence (silence_seconds %.1f)". It replaces the derived (a) with
  the VAD's own figure.
- Wire and MCP time inside (d). Add in the request handler after
  `self._send(peer, reply)` (speak_telegram_daemon.py:1294) one line:
  "%s from %s: reply sent, %.2fs after started". The gap from that line to the
  next "started" is then (d) exactly. To split Claude from the MCP hop, the
  MCP server adds a request field with the seconds since its previous reply
  arrived, and the "started" line (speak_telegram_daemon.py:1286) logs it.

### 14.7 Recommendations, ranked by seconds saved per turn

1. **A faster Claude turn (stage d): about 1 s at the median, 6 s or more at
   p90.** (d) is the largest stage (median 3.35 s, p90 11.4 s), and it is
   almost all model time, not writing time (r = 0.09 against reply length).
   On a call, answer first with what is known and send tool work to
   background agents after the turn, never between Frank's words and the
   reply. The quiz call, with no tool work, shows what that buys: median
   2.49 s and p90 5.15 s against 3.35 s and 11.4 s. The saving is an
   estimate from that difference.
2. **An adaptive end-of-speech wait (stage a): about 1.0 s on most turns.**
   At 1.0 s of silence, run Whisper on the audio so far. If the transcript
   ends a sentence and its last word is not a filler or a joining word (um,
   uh, and, so, but, because), end the capture there; otherwise wait the full
   2.0 s as today. At a fixed 1.0 s, 16% of replies would have been cut at a
   pause; the transcript check guards exactly those mid-thought pauses, which
   end on a filler or a joining word ("Um, inflation and, um, ..." at 18:06).
   A fixed 1.5 s would save 0.5 s and cut about 2% of replies; the adaptive
   rule saves twice that.
3. **Whisper started during the silence wait (stage b): about 0.6 s on every
   turn.** Whisper today starts only after the 2.0 s wait ends. Run it at
   the 1.0 s mark (the same run rule 2 uses); if speech resumes, discard it
   and run again at the next silence. On turns that wait the full 2.0 s the
   transcript is ready when the wait ends, so the 0.6 s median (0.7 s p90)
   leaves the critical path. Per-sentence Whisper while Frank talks would
   save the same 0.6 s at more cost, because only the last piece is ever on
   the critical path.

Not ranked:
- Streaming TTS saves nothing: it is in place, and first audio is 0.12 s
  median (0.17 s p90). The section 13 engine swap must keep a first audio
  this low.
- The chime is waited for before scoring (speak_telegram_daemon.py:895).
  Queueing it without waiting would save 0.24 s on every turn.
- Playback (median 22.9 s per reply against Frank's median 4.9 s capture) is
  listening time, not wait time. Shorter replies shorten the turn but, by
  the r = 0.09 above, do not speed Claude's part.

### 14.8 Built (2026-12-02): the chime queued, two log lines; early Whisper rejected

Only the changes the owner does not hear. The silence wait stays 2.0 s and
fixed; a shorter or adaptive wait (rule 2 of 14.7) needs the owner's
decision.

**Deployed.**
- **The captured chime is queued, not waited for.** `_listen`
  (speak_telegram_daemon.py) queues it with `TelegramLink.queue_cue`
  (speak_telegram.py), which returns once the cue is queued, and scores the
  speaker at once; whatever plays next queues behind it. A cue that cannot be
  queued on a connected call still raises; on a call that has just dropped
  it is skipped as before (`_after_capture`). `enrol_voice` still waits for
  its chime. Expected saving about 0.24 s per turn.
- **The two log lines of 14.6.** At the end-of-speech return:
  "capture: Xs of speech, first speech Ys after the ear opened, ended after
  Zs of silence (silence_seconds S)" (audio time; speech runs from the VAD's
  start event to the start of the final silence, read from Silero's
  `temp_end` through `_SileroVad.silence()`). After the reply is sent:
  "OP from PEER: reply sent, Ts after started". The MCP-hop field of 14.6 is
  not built.
- Measuring after deploy: the "Whisper-end to reply-ready" time is 14.4's
  "(b) end to reply ready", the gap from the "listen: ..." Whisper line to
  the listen's last log line.

**Early Whisper (rule 3 of 14.7): built, reviewed, not shipped.** It
started Whisper on the capture so far 1.0 s into the 2.0 s silence wait and
used that transcript when the silence ran on to the end event, for an
expected saving of about 0.6 s per turn. An independent review found no
blockers. It is in git history only (commits on the removed
`latency-spec-whisper` branch, kept as `docs/patches/early-whisper.patch` in
commit 50d9448 and removed after).

The risk it carried: Whisper would read the capture less the last 1.0 s of
the silence wait, and that second is not always empty. Silero has a quiet
band: a block scored from 0.35 up to the 0.5 threshold neither ends the
silence nor counts as speech. So a soft trailing word in that last second,
or one scored below 0.35, which Whisper hears today, would be missing from
the transcript.

**DECISION (Frank, 2026-12-02, call ~19:00 PT): early Whisper is rejected.**
He thinks while he talks; the 2.0 s silence wait stays as it is, and turns
stay as they are ("stick with turns"). This is a decision, not a measured
property of the system.

## 15. Voice commands: three resume phrases and "let me interrupt" (2026-12-02)

### 15.1 What the owner decided

**DECISION (Frank, 2026-12-02, on a call at about 19:00 PT).** These are his
choices, not measured properties of the system:

- "hold on" freezes the persona mid-reply, as it does today.
- "go ahead", "continue" and "proceed" each resume from where she stopped.
  All three must work.
- "let me interrupt", said while she is talking or during a hold, stops her.
  The text she had not said is kept and returned to the Claude session in the
  converse() result, in the same style as the existing "not spoken" text, so
  the thought is not lost. Then Frank has the turn: the daemon listens and
  returns his next utterance.
- Nothing else interrupts. People walking into the room and TV audio must
  never stop her.

### 15.2 The system before this change (Verified, file:line at 57e57d2)

- Only "continue" resumed: `docker-compose.yml:27-28` set
  `SPEAK_HOLD_PHRASE: "hold on"` and `SPEAK_RESUME_PHRASE: "continue"`, and
  `parse_phrases` (`speak_telegram_daemon.py:192-202`) mapped exactly one
  phrase to each command.
- A command is the whole utterance: `classify`
  (`speak_telegram_daemon.py:782-786`) is Whisper, then an exact lookup of
  the normalized transcript in the phrase table. An utterance is a candidate
  only after 0.8 s of non-speech and only when 0.3 to 2.0 s long
  (`speak_telegram.py:73-76`); anything else is dropped untranscribed.
- The watch acted on one command per state: `_Watcher` took a single
  `accept` string and acted when `c.phrase == self.accept`
  (`speak_telegram.py:183-187, 270`); `_speak` passed `CMD_HOLD` while
  playing and `CMD_RESUME` while held (`speak_telegram_daemon.py:788-828`).
- **There was no speaker-identity gate on the phrases.** Nothing in
  `classify` or `_Watcher` consults the voiceprint. A gate could not work on
  them as built: the speaker check needs at least 2.0 s of speech
  (`MIN_VERIFY_SECONDS`, `speak_speakers.py:80`), and a command utterance is
  at most 2.0 s (about 1 s in practice), so every phrase would score "too
  short".
- Release 3 of docs/DESIGN_INTERRUPT.md ("pause": cut, then listen) was
  designed and never built. This section replaces it.

### 15.3 Builder decisions (made to implement 15.1)

- **Settings.** `SPEAK_RESUME_PHRASE` becomes `SPEAK_RESUME_PHRASES`, a
  comma-separated list ("go ahead, continue, proceed"), and
  `SPEAK_INTERRUPT_PHRASE` ("let me interrupt") is added. All are required,
  with no defaults. Startup refuses a phrase with no letters or digits and
  any two phrases, of any setting, that normalize alike.
- **What each state acts on.** `accept` becomes a set
  (`speak_protocol.ACCEPT_PLAYING` = hold or interrupt;
  `ACCEPT_HELD` = resume or interrupt). A resume phrase while playing, or
  "hold on" while held, does nothing, as before.
- **The speaker gate.** None, as before (15.2 says why one cannot work on a
  one-second phrase). What keeps room voices and the TV from stopping her is
  the existing candidate rule: only an exact whole-utterance match, said
  alone after a pause, acts. Ordinary speech, a phrase run into a sentence,
  or one without a pause before it never does. Another voice that says an
  exact phrase alone after a pause would act; that is accepted, and stated in
  the tool descriptions.
- **The interrupt.** `_speak` returns at once with the interruption
  `{command: "interrupted", during, cut_index, sentence_count, cut_sentence,
  unspoken}`, the expired hold's shape plus `during` ("playing" or "held",
  where the phrase was heard; the client says "during a Ns hold" only for
  "held"). When every sentence had already been
  sent, `cut_index` and `cut_sentence` are null and `unspoken` is "", and he
  still gets the turn.
- **The listen after it.** converse listens with its own parameters; speak
  and enrol_voice, which have none, use listen's defaults
  (`proto.LISTEN_*`: 120 s, 2.0 s, 45 s). The words are labelled
  (speaker, mood) like any reply. enrol_voice enrols nothing. If he says
  nothing within the start timeout, the reply has the interruption and no
  "text", so the unsaid text is still returned; the client tells the
  session to listen() again.
- **The floor.** After an interrupt the session keeps the floor and the call
  stays up, even for a speak (no yield, no sign-off hang-up): he has the
  turn, and the session answers him with converse(). This holds when the op
  fails after the interrupt too: a speak that raises then keeps the floor.
- **Errors.** An op that fails after the interrupt (a call drop, a
  transcription failure) carries `the owner had interrupted, not spoken:
  "<unspoken>"` in its error message. The error keeps its kind (call ended,
  value, timeout, runtime); any other error becomes a runtime error naming
  its type.
- **The result the session reads.**
  ```
  [interrupted by the owner; he has the turn]   (or "... during a 12s hold; ...")
  cut off in sentence 3 of 5: "<the cut sentence>"
  not spoken (from the cut sentence): "<everything not said>"
  [speaker: Frank]
  [mood: ...]
  <his words>
  (audio: telegram)
  ```
  The MCP server instructions and the speak, converse and enrol_voice tool
  descriptions describe it.
- **Protocol.** `PROTOCOL_VERSION` stays 4: the request shape is unchanged.
  A client older than this change raises "speak daemon sent an unknown
  interruption: {...}" on an interrupt, and that message includes the
  unspoken text. Restarting the session loads the new client.

## 16. Transcription defects of the 2026-12-02 evening call (fix, no new decision)

Call `2c2d1642` (key `ecea8eca:1`), about 18:58 to 19:41 PT, after the word
timing of 12.7 (third amendment) was deployed at 18:41. Frank was alone, on
AirPods. Evidence is the reply clips of that call (12.8) and the container
log in Loki (`container="speak-telegram"`), replayed on the Mac with the same
models on the CPU (faster-whisper 1.2.1 large-v3-turbo fp32; WavLM
`microsoft/wavlm-base-plus-sv`) against the live voiceprint (version 2,
source `reply_clips`). The fixes change two settings; the 0.80 REJECT floor,
the ACCEPT table and the VAD settings are unchanged.

### 16.1 Whisper's repeated phrase on trailing silence

**Symptom.** The 19:05:37 reply (clip `20261203T030538036959Z-0008`) ended
with "So maybe I'll see you next time." six times, spanning 66.62 to 68.9 s
of a 69.5 s capture. Frank had not said it.

**Root cause (Verified).** The capture (`speak_telegram.py` `_capture`, the
`return np.concatenate(blocks)` at line 1646) returns everything through the
end of Silero's silence wait, so every capture ends in up to `silence_seconds`
of quiet; on this call the tail after 67.0 s is digital silence (-90 to
-180 dB, exact zeros: the AirPods/Telegram path sends nothing). listen's
Whisper call ran with faster-whisper's default
`condition_on_previous_text=True`: each 30 s window is prompted with the text
already decoded. Replayed on the clip, that prompt drives Whisper's
no-speech probability on the silent last window to about 0.000, so the
no-speech gate (it drops a window only above `no_speech_threshold` 0.6 with a
low log probability) cannot drop it; the decode then fails the log-probability
check, the temperature fallback samples text at temperature 1.0 (local replay:
"Thank you." twice, avg log prob -1.77), and the prompt carries the sampled
phrase into the next segment, which repeats it.
- Turning `condition_on_previous_text` off on the same audio gave the clean
  transcript with nothing after the last word.
- Trimming the trailing silence alone (cutting the capture at Silero's
  silence start plus 0.3 s) did not fix it: the short last window still
  produced "Like it's here." and "Bye." at temperature 1.0. So the trim is
  not built.
- Not the VAD settings: Silero ended the capture correctly; the defect is in
  how Whisper decodes the quiet that the capture is designed to contain.
- No phrase blocklist: the text is never filtered.

**Fix.** `speak_engines.WHISPER_OPTIONS` (`speak_engines.py:133`) holds the
decoding options of both Whisper paths, `transcribe` (line 317: the hold
check and POST /) and `transcribe_timed` (line 323: listen): `beam_size` 1,
`vad_filter` off (as before) and `condition_on_previous_text` off (new).
Each window is decoded on its own audio, so a silent window keeps its high
no-speech probability and is dropped. Cost: a window no longer sees the
previous window's words, which only matters for captures over 30 s (one
window per 30 s); on the reply clips of the 2026-12-02 calls, each clip plus
2 s of silence was transcribed both ways (results in 16.3).

### 16.2 Frank's own sentences labelled "not Frank"

**Symptom.** Two replies on the tutoring part of the call read
"[speaker: mixed]" with a "not Frank" line though Frank was alone: "It's
three greens and three reds." (19:26:20, clip `...-0033`) and "So I'm going
to need to say that again." (19:27:11, clip `...-0034`).

**Root cause (Verified).** Inside a chunk that passes, `label_transcript`
(`speak_speakers.py:228`) scores each sentence of at least
`SEGMENT_MIN_SECONDS` alone, and one under REJECT (0.80) reads "not Frank".
That minimum was 2.0 s, but the floor evidence of 12.7 holds only for 3 s or
more: Frank's chunks of 3 s or more never scored under 0.858. With word
timing, a 2 to 3 s span is 2 to 3 s of actual speech, and an x-vector from
that little speech varies too much to hold to 0.80.
- "It's three greens and three reds." was a 2.64 s sentence scored alone at
  0.764 on the call (0.765 re-scored), inside a reply whose other checks
  scored 0.861 to 0.914.
- "So I'm going to need to say that again." was logged as a 2.24 s sentence
  at 0.799. Its span started at capture 0.0, so it included the 0.5 s
  pre-roll (`PRE_ROLL_SECONDS`, `speak_telegram.py:70`); its words are 1.74 s
  (clip time 0.0 to 1.74). The pre-roll lifted it over the old 2 s minimum.
- Re-scored, every word-timed sentence of the evening call (49 clips, 132
  sentences of 1 s or more), alone, against the live print: under 2 s, 8 of
  31 under 0.80 (lowest 0.431, the hallucinated phrase); 2 to 3 s, 1 of 22
  under 0.80 (0.765, "It's three greens and three reds."; next lowest 0.820);
  3 to 4 s, 0 of 17 (lowest 0.870); 4 s and more, 0 of 62 (lowest 0.859).
- The pre-roll is not otherwise a cause: re-scoring 52 first chunks without
  their 0.5 s pre-roll changed the score by -0.0006 on average (CPU and GPU
  agree to 0.0007 on the same span). `label_transcript` still scores from
  capture time 0; that is unchanged.

**Fix.** `SEGMENT_MIN_SECONDS` is 3.0 (`speak_speakers.py:77`), equal to
`MIN_CHUNK_SECONDS`: a sentence is scored alone only at the length the floor
was measured on. Both replies above, and the 14:26 reply of 12.7 whose 2.94 s
sentence of Frank's scored 0.785, now read Frank (replayed in
`tests/test_hold.py` and `tests/test_speakers.py`). The REJECT floor stays at
0.80: no sentence or chunk of 3 s or more of Frank's has scored under it.

Consequence: another voice's sentence of under 3 s joined into a chunk that
passes as Frank's now takes the chunk's label; before, it was checked from
2 s. A reply of another voice alone is still a chunk, scored and "not Frank"
under REJECT from 2 s of speech (`MIN_VERIFY_SECONDS`). How often a
stranger's 2 to 3 s sentence inside a chunk of Frank's would have scored
under REJECT is not measured; the change rests on Frank's side of the
evidence above.

### 16.3 Whisper with and without the previous-text prompt on the reply clips

Measured 2026-12-02 on the Mac (CPU, fp32, the daemon's options otherwise):
55 reply clips of the 2026-12-02 calls (34 from the morning, 21 from the
evening call), each with 2.0 s of digital silence appended, transcribed with
the prompt on and off.
- Neither setting produced text in the appended silence on these 55 clips:
  the hallucination needs a silent window the prompt has primed, which these
  did not form. The 19:05:37 clip, replayed alone as in 16.1, is the case
  that does.
- The transcripts were identical (ignoring case and punctuation) on 52 of
  the 55 clips. The 7 words that differ out of 1335 are name and filler
  choices ("Kano" or "Connell", "intertwine" or "entwined", a dropped or
  added "and", "that", "is the", "I'm"); none is a hallucination either way.

## 17. play_clips: a set of clips without stopping (DECISION (Frank, 2026-12-04))

### 17.1 What the owner decided

On the 2026-12-04 call Frank said he should not have to answer between clips:
"Why do I have to confirm you to play something? You should just be able to
play it." DECISION (Frank, 2026-12-04): one tool call plays a set of clips in
a row, each after an optional short spoken intro in the persona's voice, and
listens once, after the last clip.

### 17.2 Design

- **Client tool `play_clips(clips, max_seconds, silence_seconds,
  start_timeout_seconds)`** (`speak_server.py`). `clips` is a list of
  `{"path": <WAV>, "intro": <optional text>}`, 1 to `MAX_SET_CLIPS` (30)
  items. Before anything is sent, every file is read and its header checked
  (`_check_wav`, stdlib RIFF parse: PCM of 8/16/24/32 bits or float of 32/64
  bits, read through an extensible header's subformat; mono or stereo; 8 to
  48 kHz; data chunk complete; at most `MAX_CLIP_SECONDS`), so a bad file
  fails the set before any of it plays. Only one clip's bytes are held at a
  time: each file is read again right before its request. The daemon still decodes each clip
  (`decode_clip`) and refuses what it cannot play.
- **One `play_set` request per clip** (`OP_PLAY_SET`, `speak_protocol.py`),
  sent in order. Each request carries one WAV payload, so each stays under
  `MAX_CLIP_BYTES` (16 MiB) and the set's total size has no cap. Header fields:
  `intro` (text or null), `final` (true on the last item only), listen's
  fields, `expect_generation`.
- **Daemon `SpeakService.play_set_item`**: takes the turn, speaks the intro
  through `_speak` (so "hold on" and "let me interrupt" work in it as in
  `converse`), then plays `SET_GAP_SECONDS` (0.6 s) of silence and the clip in
  one `play_watched` with `CLIP_ACCEPT` (only "let me interrupt"). A non-final
  item returns without listening; the final item listens as `converse`.
  Reply: `clip_seconds`, `played_seconds` (the gap not counted),
  `interrupted`, held seconds, and `text` when it listened.
- **Stopping.** "let me interrupt" in a clip cuts it and listens; the client
  sends no more items and reports which clips were not played. A cut or
  expired intro returns the `converse`-style interruption; the client stops
  there too. A failure on item k is raised with "k-1 of n clips played" first.
- **Persona.** An intro is the persona's words, so a `play_set` request with
  an intro is voiced (`proto.is_voiced`) and refused before the lock when the
  session's persona is stale; one without an intro is not voiced, as
  `play_clip`.

### 17.3 Why no lock lease and no protocol version bump

- **No lease.** The floor already keeps the set together: every item takes
  the turn (`_take_turn` takes the floor) and none yields it, so between two
  items of the set only this session's ops get the lock, for
  `FLOOR_IDLE_SECONDS` (45 s) after each release. The client sends the next
  item at once, far inside that window. Floor semantics are unchanged.
- **No version bump.** `PROTOCOL_VERSION` must match exactly, so a bump would
  break every running client. `play_set` is a new op instead. An older daemon
  checks the payload before the op, so it refuses a `play_set` request with
  "'play_set' carries no payload; only 'play_clip' does", which the client
  reports as a protocol mismatch; past 1 MiB it closes the connection, which
  the client reports as "failed during 'play_set'". `recv_msg` allows the
  16 MiB payload for both clip ops (`CLIP_OPS`).

## 18. Turn taking: a model end of turn and barge-in (2026-12-05)

DECISION (Frank, 2026-12-05, call): the "stick with turns" decision of 14.8 is
reversed. A model (Smart Turn v3) predicts the end of his turn, so Lester
answers after a short beat when it is confident and waits up to 2.0 s when it
is not; and real speech from him while Lester speaks stops playback and is kept
(barge-in). The design, the offline measurements on the kept reply clips, the
settings and the live log events are in `docs/DESIGN_TURN_TAKING.md`. Not built.
