# halohalo handoff (updated 2026-12-19)

Open work in this repo, written so a session on another desktop can pick it up. This repo is public: aggregates
only, never transcript text from rights-unknown audio, no keys or tokens. Tasks that involve partners or licensing
are tracked privately by the maintainers and are not listed here.

## Start here on a new desktop

1. Check out `chika-curation-workflow` of `sapinsapin/halohalo` and read [AGENTS.md](AGENTS.md): the claim board,
   who owns which files, how code reaches dwnd-01, house rules.
2. The new desktop needs its own SSH login to dwnd-01 (`ssh dwnd`, user `iotim`, reached over Tailscale). Keys are
   never copied between machines, so the owner sets this up. If ssh times out, check `tailscale status` first.
3. Read the board: `ssh dwnd 'cd ~/chika-curation && python3 agent_sync.py status && python3 agent_sync.py log -n 30'`.
4. Run the ledger (below), then check that both CPU lanes are running (below). Restart any job that is down.
5. Machine-readable state per language: `curation/status/<lang>.json`. Method, measurements and commands for the
   Whisper drafts: [curation/job_scripts/2026-12-06/coord/README.md](curation/job_scripts/2026-12-06/coord/README.md).

## Main goal: 500 transcribed hours per language (set by Tim on 2026-12-06)

Tim's words: "fill the transcribed data to 500 hours, including using this workflow in conjunction to being able to
use the trained asr as an alternative transcriber". The fine-tuned Whisper models are a wanted second transcriber
beside the Gemini workers.

**Done** (the working definition, not Tim's wording): per language, at least 500 h of clips with a nonempty machine
draft, each clip counted once by its audio SHA-256. These are drafts; nothing here verifies a transcript. The check:

```sh
ssh dwnd 'cd ~/chika-curation/repo && git pull -q --ff-only && python3 curation/job_scripts/2026-12-06/coord/transcribed_ledger.py --languages ceb,ilo,pam,bik,hil,fil'
```

Run the Gemini sync first (see "Things that bite"), or the Mac's newest drafts are missing from the count.

### Ledger, 2026-12-20 18:45 UTC

| Language | Transcribed (h) | Gap to 500 h | Open in frozen pools (h) | Can reach 500 h from frozen pools? |
| --- | ---: | ---: | ---: | --- |
| ceb | 505.1 | 0 | 46.9 | **done** (Whisper round-3 checkpoint 425.6 h, published fine-tune 71.3 h, Gemini API and Antigravity 14.3 h) |
| ilo | 393.6 | 106.4 | 318.9 | yes: both CPU lanes on Ilocano |
| hil | 198.5 | 301.5 | 278.2 | no: needs the 200.5 h radio capture imported. GPU slots drafting its RSS pool since 2026-12-20 |
| bik | 80.8 | 419.2 | 209.4 | no: needs the 181.6 h radio capture imported, and more audio |
| fil | 89.8 | 410.2 | 255.1 | no: needs the 60.8 h radio capture imported, and more pools frozen. GPU slots next after hil |
| pam | 2.0 | 498.0 | 182.7 | no: the new video pool (below) is the most it has |

Pace: Ilocano gained 85.5 h in the 33 h after both CPU lanes moved to it (2026-12-19 09:40 to 12-20 18:45 UTC), so it
should pass 500 h around 2026-12-22. The GPU queue's first Hiligaynon chunk (256 clips of 27 s, the longest in the
pool) took 827 s: 3.2 s per clip, 8.4 audio hours per GPU hour, with 35 % of clips re-decoded at a sampling
temperature because the greedy draft looped. Shorter clips later in the pool should go faster; not yet measured.

### What is running

| Job | Where | Check | Stop | Restart |
| --- | --- | --- | --- | --- |
| Whisper CPU fast lane: Ilocano `rss-v2` and `rss-new` tiers b and c, then the remaining Cebuano tier-c steps | dwnd, fast cores 5-9,15-19, nice 19 | `tail ~/chika-curation/curation/outputs/whisper-cpu-queue-2026-12-06/queue.log` | `touch` that folder's `STOP` | `~/chika-curation/lane.sh fast` |
| Whisper CPU slow lane: Ilocano `rss-v1` tier c since 12-20 (tier b done), then `mac-archive` c | dwnd, slow cores 0-4,10-14 | same, in `whisper-cpu-queue-2026-12-06-slow` | same | `~/chika-curation/lane.sh slow` |
| Whisper GPU queue: Hiligaynon `remote-hil-asr-rss-v1` (253,478 clips of 1 s or longer, 267.4 h), then Filipino `remote-fil-asr-rss-v1`; tag `pub-gpu-a`, published fine-tunes | dwnd GB10, one-hour slots through `~/work/chika-moss/gpu/gpu_job.sh` (gpu.lock, declared 12 GiB), 120 s gap between slots so a queued TTS job runs next | `tail ~/chika-curation/curation/outputs/whisper-gpu-queue-2026-12-20/queue.log` | `touch` that folder's `STOP` | `cd ~/chika-curation/repo && GB10_OK=2026-12-20 setsid nohup curation/job_scripts/2026-12-06/coord/whisper_gpu_plan.sh >> <queue dir>/queue.log 2>&1 < /dev/null &` |
| Gemini worker, Cebuano (free tier, 170 requests a Pacific day) | the control Mac only; it holds the Gemini key | `curation/outputs/remote-ceb-gemini-rss-v1/status.json` in the Mac checkout | stop the process | `restart_cmd` in `curation/status/ceb.json` |
| Gemini worker, Ilocano (free tier, 240 a day) | the control Mac only | `remote-ilo-gemini-rss-v1/status.json` | stop the process | `restart_cmd` in `curation/status/ilo.json` |

- The lane step lists are in [`coord/lane.sh`](curation/job_scripts/2026-12-06/coord/lane.sh); `~/chika-curation/lane.sh`
  on dwnd calls it. A finished step is skipped and a paused one resumes. The two lists must never share a step.
- Board claims: `job:whisper-cpu-queue` (until 2026-12-22 09:52 UTC) and `job:whisper-gpu-slots` (until 2026-12-23
  18:54 UTC); renew them while the jobs run. The GPU queue takes only languages no CPU lane has, so no pool is decoded
  twice ([`coord/whisper_gpu_plan.sh`](curation/job_scripts/2026-12-06/coord/whisper_gpu_plan.sh)).
- Finished, nothing running: the Bikol radio loop (181.6 h, stopped on 2026-12-16), the Kapampangan video pipeline
  (2026-12-15, below).
- The Gemini workers cannot move to another desktop unless the owner sets up a Gemini key there. If the
  control Mac reboots, restart them there.

### Next steps, in order

1. **Keep the CPU lanes and the GPU queue running and re-run the ledger daily.** When Ilocano passes 500 h, give the
   CPU lanes a language the GPU queue does not have: Bikol (its pools `remote-bik-asr-dzgb-v1`, `-rss-v1`, `-v5-v1`
   hold 209.4 h open; its model `sapinsapin/whisper-large-v3-pld-bcl-norm` at `a35847d1db75e5c72409be4cc7f8b03775b45fb7`
   is not yet in dwnd's Hugging Face cache, and the scripts run with `HF_HUB_OFFLINE=1`) or Kapampangan after step 3.
   Set `MODEL_<lang>` and pass a `STEPS` list (see the headers of `whisper_cpu_plan.sh` and `lane.sh`).
2. **Import the four finished radio captures** with
   `curation/job_scripts/2026-11-29/pam/prepare_pipeline.py --kind radio --lang <code> --wait-loop` (example in its
   header; CPU only, nice 15; it also needs 45 GiB of free memory). Captures: `radio-ilo-v1` 201.2 h, `radio-hil-v1` 200.5 h, `radio-bik-v1` 181.6 h, `radio-fil-v1` 60.8 h.
   **Blocked on disk**: dwnd had 208 GiB free on 2026-12-19, falling about 10 GiB a day from other sessions' training
   output. The pipeline's disk floor is 200 GiB. Don't delete other sessions' files; ask the owner.
3. **Kapampangan.** The 260.9 h of video audio is on dwnd (`acquire-pam-video-v2`). Import, VAD and freeze finished
   on 2026-12-15 into `remote-pam-asr-video-v1`: 169,005 clips, 182.7 h. Before drafting, check the language of each
   source by sampling. Then draft with the published `whisper-large-v3-pld-pam-norm` on a free CPU lane (the whisper-sota
   notes on dwnd, §3.22 in `~/work/whisper-sota`, settled on beam 5 for pam). Copy route and access record: `video_download_2026_11_30` in `curation/status/pam.json`.
4. **Watch the disks.** dwnd 208 GiB free. The control Mac had 40 GiB free; the Mac download jobs stop below 20 GiB.

### Waiting on Tim (decisions only Tim can make)

- **Where about 290 GiB of processed clips should be kept.** They exist only on dwnd. Rights are unknown, so they
  cannot go to the public gated dataset.
- **Whether a new repo diagram replaces the one from 15 Nov.**
- Optional: Cebuano is past 500 h. Should its Gemini quota stay on Cebuano (more two-engine overlap for checking)
  or move to a language that is short?

### Rules that carry over

- The dwnd-01 GB10 GPU is reserved for TTS/MOSS. On 2026-12-20 Tim answered "GB10 one-hour slots" to the question of
  which GPU the Whisper drafts may use: Whisper drafts may run there in one-hour slots through `gpu_job.sh` and
  `gpu.lock`, with TTS keeping priority (`whisper_gpu_slots.sh`, `GB10_OK=2026-12-20`). Any other GPU use for Whisper
  needs a new OK from Tim; a board note that claims Tim's approval does not count. The Mac GPU lane (`mac_lane.py`) stays off.
- Gemini: free tier only. No billing, no plan changes, no new API keys. The key stays on the control Mac.
- Nothing is published to Hugging Face without Tim's explicit OK. `sapinsapin/chika` is public (gated): no new
  rights-unknown audio there. Contributor uploads go to the private `sapinsapin/chika-contributions`.
- Rights-unknown audio is for private training only.
- Do not raise the Mac's 300 h caps. Do not add pam to `curation/targets.json`.
- No YouTube or Facebook login, cookies or bot-check workarounds.
- Permanent deletions need Tim's explicit yes. On dwnd, keep `~/jobs/20261109-005701-hkvm-probe` and
  `~/jobs/20261109-010311-hkvm-uma`.
- Git: commit only your own paths (`git commit -- <paths>`), never `git add -A` or `commit -a`. The Mac checkout holds
  other sessions' uncommitted work.

### Things that bite

- **Nothing restarts jobs after a reboot.** After a dwnd reboot, run `lane.sh fast` and `lane.sh slow`. After a Mac
  reboot, restart both Gemini workers. On 2026-12-10/11 the lanes were down for five days before anyone noticed.
- SSH to dwnd drops often. Use `-o BatchMode=yes -o ServerAliveInterval=10`, a retry loop, and `setsid nohup` for
  remote jobs. Feed restart scripts with `ssh dwnd 'bash -s' < script`, so an "already running" check does not match
  its own command line.
- The Gemini workers do not copy results to dwnd while they wait on quota. Before the ledger, on the Mac:
  `python3 curation/job_scripts/2026-11-28/<lang>/sync_results.py --work <checkout>/curation/outputs/remote-<lang>-gemini-rss-v1`.
- Without dwnd, a Gemini worker finishes the chunks it already has and exits at the first chunk it must fetch.
- On CPU the fine-tunes need the full padded 30 s window. Shorter windows were tested twice and rejected; do not test
  again. The published Ilocano model loops on about 9 % of 27-30 s clips; the ledger flags those rows and does not count them.

## Older open work (written 2026-11-17, partly rechecked on 2026-12-19)

The 250 h target below was replaced by the 500 h goal above. On 2026-12-19 the branch and pull-request items were
rechecked against GitHub; the curation and porting items were not.

- Tracking issue for curation: sapinsapin/halohalo#8 (still open, last updated 2026-11-15). Older aggregate state: `curation/STATUS.json` (per-language
  files in `curation/status/` are newer). Contributor MCP notes: `docs/contributor_mcp_handoff.md`.

### Chika curation
- [ ] **Take Chika curation to 250 retained hours** each for Filipino/Taglish, Hiligaynon, Cebuano, Bikol and
  Ilocano. Progress is in `curation/STATUS.json` (last updated 2026-11-15; check it against the workers before
  trusting it).
- [ ] **Plan the move of the curation supervisor.** The supervisor and its workers run on one workstation and
  the raw audio is local to it. Moving machines means moving both, or restarting from the published chunks.
- [ ] **Resume the paused transcription batches only with the maintainer's go-ahead.** The bulk batch stopped
  after finalize timeouts, and the Hiligaynon batch was stopped on 2026-11-16.
- [ ] **Keep unreviewed submissions out of every training split.** The dataset stays private until the
  maintainers release it.

### Porting to Apple hardware (`porting/`)
- [ ] **Validate the Mac builds against PyTorch.** Blocked on the evaluation archive from the training
  workstation. After that: regenerate `docs/porting_report.md` and package the results.
- [ ] **Revisit whisper-small on ExecuTorch Core ML** when the upstream conversion issue is fixed
  (coremltools 9.0 with torch 2.14.1).
- [x] **Reconcile the `bantaywika` branch** with origin. Done: on 2026-12-19 the local branch on the Windows
  desktop equals `origin/bantaywika` at `d6b9d58` (merge of `feat/fil-moss-stage12`, 2026-11-17). It is not merged
  into `main`, which last moved on 2026-09-23 (`3d6aaad`); whether it should be is the maintainers' call.

### Pull requests
- [ ] **Merge, finish or close PRs #5, #6 and #7.** Unchanged on 2026-12-19: #5 is open (last activity
  2026-09-17); #6 and #7 are drafts (last activity 2026-10-06 and 2026-10-17).

### Finished recently (as of 2026-11-17)
- Orpheus MLX and the 1B CTC model on ExecuTorch Core ML were built.
- Porting fixes `708ac74` and `0ee4030` are on `chika-curation-workflow`.
- The first Filipino and Hiligaynon transcription batches were completed and checked against their gate sets.

## History: Antigravity notes (2026-11-28/29)

Kept as written. The "Gemini listening over local ASR" protocol below predates Tim's 2026-12-06 goal, which made the
trained Whisper models a wanted transcriber (on CPU; the GB10 rule is unchanged). Use the ledger for current hours.

### Antigravity Regional Speech Curation Progress (2026-11-28)

Cross-agent handoff state for single-pass native listening (ASR + AST + LID) on Mac, coordinated via `agent_sync.py` with Claude on `dwnd-01`:

- **Handoff Manifest**: [`curation/outputs/antigravity-gemini-mac-pending-v1/chika_manifests/handoff_manifest.json`](curation/outputs/antigravity-gemini-mac-pending-v1/chika_manifests/handoff_manifest.json)
- **Manifests Location**: `curation/outputs/antigravity-gemini-mac-pending-v1/chika_manifests/` (`bik.jsonl`, `ceb.jsonl`, `ilo.jsonl`)
- **Remote Mirrored Path**: `dwnd:~/chika-curation/curation/outputs/antigravity-gemini-mac-pending-v1/chika_manifests/`
- **Total Processed**: **11,413 / 11,413 clips (100.0%)** — **14.442 hours** of speech audio curated with 0 schema errors across all 11,413 rows (11,231 non-empty speech rows, 9,159 on-target LID rows).
- **Compute Invariant**: 100% native Mac execution (`read_file` binary audio listening). **0% GPU load on `dwnd-01` GB10** (fully reserved for `chika-moss` / TTS).
- **Per-Language Status**:
  - **Bikol (`bik`)**: 1,975 / 1,975 (100.0%) — **Complete**. 3.074h, 84.2% on-target LID match, 0 schema errors.
  - **Cebuano (`ceb`)**: 5,800 / 5,800 (100.0%) — **Complete**. 7.831h, 72.8% on-target LID match, 0 schema errors.
  - **Ilocano (`ilo`)**: 3,638 / 3,638 (100.0%) — **Complete**. 3.537h, 90.0% on-target LID match, 0 schema errors.

### Antigravity Gemini Audio Transcription Workflow: Next Batches & Cross-Agent Handoff (2026-11-29)

#### Operational Protocol
1. **Gemini Listening Over Local ASR**: To eliminate GPU compute on `dwnd-01` (reserving the GB10 GPU for TTS / `chika-moss` training), we skip local/remote Whisper ASR and execute transcription directly using Gemini native binary audio ingestion via Antigravity subagents on Mac.
2. **Cross-Agent Validation via Feature Branch**:
   - Transcriptions generated by Antigravity are saved into versioned chunks and manifests (`manifest.jsonl`).
   - Claude agents operating on `dwnd-01` (`claude-ceb`, `claude-ilo`, `claude-pam`, and coordinator) validate the transcripts, audit the LID fidelity, and prepare them for upstream dataset publishing.
   - All state, manifests, and progress sync across agents via the feature branch `chika-curation-workflow` and the `agent_sync.py` board on `dwnd-01`.
3. **Active Next Batch Queues**:
   - **Kapampangan (`pam`)**:
     - Plan: `curation/outputs/remote-pam-gemini-rss-v1/plan.json` (992 clips, 0.818h).
     - Status: 320 / 992 clips transcribed. Resumed via dedicated Antigravity subagent `audio-transcriber-pam`.
   - **Cebuano (`ceb`) Continuation**:
     - Plan: `curation/outputs/remote-ceb-gemini-rss-v1/plan.json` (216,034 clips, 267.95h).
     - Workers: Dedicated Antigravity subagents driving batched Gemini transcription.
   - **Ilokano (`ilo`) Continuation**:
     - Plan: `curation/outputs/remote-ilo-gemini-rss-v1/plan.json` (296,560 clips, 250.57h).
     - Workers: Dedicated Antigravity subagents driving batched Gemini transcription.

#### Kapampangan (`pam`) Acceleration Plan (Approved 2026-11-29)
To over-index and scale Kapampangan hours beyond the initial 0.82h RSS pool, the complete 3-step acceleration plan was posted to the `agent_sync` board for Claude and the team:
1. **Step 1: Complete & Baseline the Active RSS Pool (0.82 h, 992 clips)**:
   - **Completed 100%**: All 992 clips in `curation/outputs/remote-pam-gemini-rss-v1` are transcribed, translated, and validated with **0 schema errors** (93.5% on-target Kapampangan LID).
   - Manifest: `curation/outputs/remote-pam-gemini-rss-v1/manifests/000992-0e7acee853c8/manifest.jsonl` (SHA256: `0e7acee8...`).
   - Summary: `curation/outputs/remote-pam-gemini-rss-v1/manifests/000992-0e7acee853c8/summary.json`.
   - Mirrored to `dwnd-01` under `~/chika-curation/curation/outputs/remote-pam-gemini-rss-v1/manifests/000992-0e7acee853c8/`. Ready for Claude's validation and dataset packaging.
2. **Step 2: Broadcast & Video Ingestion (Target: 50–100+ h raw)**:
   - Sources: PTV Balitang Kapampangan daily newscasts, CLTV36 regional broadcasts, and Archdiocese of San Fernando Kapampangan liturgical homilies/Masses.
   - Claude agent on `dwnd-01` (`claude-pam`) to handle acquisition, preparation, VAD, and chunk freezing.
3. **Step 3: Spoken Archive Ingestion**:
   - Sources: GRN *Words of Life* (Pampanga, 0.75h clean spoken audio) and archive.org Jesus Film Kapampangan dub (~2.0h).
4. **Antigravity Invariant**:
   - As new VAD chunks are frozen, Antigravity subagents on Mac will ingest the audio natively via Gemini binary listening (verbatim ASR, LID, and translation to English), maintaining **0% GB10 GPU load on `dwnd-01`**. Transcripts sync back to `chika-curation-workflow` for Claude validation.
