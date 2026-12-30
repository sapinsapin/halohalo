# Two transcribers toward 500 transcribed hours (2026-12-06)

Goal: 500 h of clips per language that carry a nonempty machine draft, with the trained Whisper models as a second
transcriber beside the Gemini lanes. All drafts stay `review_status = draft`; nothing here verifies a transcript.

## Who transcribes what

| Transcriber | Where | Rate | Role |
| --- | --- | --- | --- |
| Gemini API workers (`2026-11-28/<lang>/gemini_<lang>.py`) | Mac, free tier | about 1 h of audio a day in total | pool order over `remote-<lang>-asr-rss-v1`; gives language labels and a translation as well as text |
| Antigravity (native Gemini) | Mac, same result files | bursts | same chunks; the workers skip clips it finished |
| Trained Whisper (`whisper_pool.py`) | dwnd-01, CPU now, two lanes since 2026-12-07 (ceb on the 10 fast cores, ilo on the 10 slow ones); GPU slots only with the owner's OK | measured in production: float32 13.6 s per clip (mean clip 24.9 s), bfloat16 9.6 s per clip (mean clip 18.6 s, busier box); the bfloat16-linear mode now in use is 1.23x faster than bfloat16 in a 48-clip check (see below); GPU about 0.5 s per clip | bulk drafts of every frozen pool, longest clips first |

The Whisper runs do not skip clips the Gemini lanes did, and the Gemini lanes do not skip Whisper clips: the overlap
is the running quality sample (`compare_drafts.py`). A clip counts once however many engines drafted it.

## The check for "done"

```bash
ssh dwnd 'cd ~/chika-curation/repo && python3 curation/job_scripts/2026-12-06/coord/transcribed_ledger.py --languages ceb,ilo,pam,bik,hil,fil'
```

It joins every pool and every transcript source by clip audio SHA-256 and prints transcribed hours, the gap to 500 h
and hours per engine and per pool. Done for a language = `transcribed_hours >= 500`.

State on 2026-12-07 08:33 UTC (clip hours, drafts; Whisper rows flagged as stuck decodes are not counted, 1.7 h for ceb; hil and fil are from 05:46 UTC):

| Language | Transcribed | In frozen pools | Open | 500 h reachable from frozen pools |
| --- | ---: | ---: | ---: | --- |
| ceb | 101.1 | 552.0 | 450.9 | yes |
| ilo | 82.7 | 712.5 | 629.8 | yes |
| pam | 2.0 | 2.0 | 0.0 | no: 260.9 h downloaded audio is on reth5et, which is offline. 1.2 h now carry two drafts (Gemini lane and Whisper) |
| bik | 80.8 | 290.2 | 209.4 | no: needs the radio captures imported (87.8 h captured so far) |
| hil | 198.5 | 476.7 | 278.2 | no: needs the 200 h radio capture imported |
| fil | 89.8 | 344.9 | 255.1 | no: needs more pools frozen |

On 2026-12-06 21:19 UTC it was ceb 82.1, ilo 82.3: the CPU queue added 15.9 h of Cebuano in its first 8.8 h (float32) and 18.3 h by 08:33 UTC.

To reach 500 h longest-first: ceb needs 224,835 more clips (every open clip of 2.2 s or longer), ilo 303,537
(2.9 s or longer). At the GB10 rate of the November batch runs (0.47-0.51 s per clip) that is about 31 + 42 GPU-hours.
The cost is per clip, not per hour: every clip pays one padded 30 s encoder pass, so the first CPU step (clips of
6 s or longer) runs at 1.9x real time and the short tiers far below that.

Before reading the ledger, copy the Mac result files to dwnd (the workers do not sync while they wait on quota):
`python3 curation/job_scripts/2026-11-28/<lang>/sync_results.py --work ~/halohalo/repo/curation/outputs/remote-<lang>-gemini-rss-v1`

## Models

| Language | Model | Why |
| --- | --- | --- |
| ceb | whisper-sota round 3 checkpoint `runs/r3-ceb/sweep/sweep-20261204T095122/best` | test WER 19.12 vs 20.59 for the published model, FLEURS 16.88 vs 19.94 |
| ilo | `sapinsapin/whisper-large-v3-pld-ilo-norm@00f3c481` | round 1 did not beat it (20.17 vs 20.23) |
| pam | `sapinsapin/whisper-large-v3-pld-pam-norm@adbd714c` | round 1 did not beat it (19.23 vs 19.76, not significant); no pool yet |

A local checkpoint is pinned by the SHA-256 of its `model.safetensors` (`asr_config.revision = sha256:...`).

## Sample check (120 clips of 2 s or longer per language, CPU)

Agreement after lower-casing and stripping punctuation, mean / median. No engine is a reference.

| Pair | Clips | Word | Character |
| --- | ---: | --- | --- |
| ceb: Antigravity vs Gemini API (the yardstick) | 120 | 0.56 / 0.62 | 0.82 / 0.85 |
| ceb: Whisper r3 vs Antigravity | 120 | 0.62 / 0.63 | 0.85 / 0.89 |
| ceb: Whisper r3 vs Gemini API | 120 | 0.53 / 0.54 | 0.81 / 0.85 |
| ilo: Whisper published vs Gemini API | 115 | 0.48 / 0.47 | 0.85 / 0.89 |
| ilo: Whisper published vs Antigravity | 5 | 0.75 / 0.77 | 0.94 / 0.94 |

The Cebuano Whisper draft agrees with each Gemini lane about as well as the lanes agree with each other.

## Commands (dwnd, cwd `~/chika-curation/repo`)

- CPU plan, two lanes, `--cpu-autocast bfloat16-linear` (with `Q=~/chika-curation/curation/outputs`):
  - Cebuano, 8 threads over the 10 fast cores:
    `ONLY=ceb setsid nohup curation/job_scripts/2026-12-06/coord/whisper_cpu_plan.sh >> $Q/whisper-cpu-queue-2026-12-06/queue.log 2>&1 < /dev/null &`
  - Ilocano, 10 threads on the 10 slow cores:
    `ONLY=ilo CORES=0-4,10-14 THREADS=10 QDIR=$Q/whisper-cpu-queue-2026-12-06-slow setsid nohup curation/job_scripts/2026-12-06/coord/whisper_cpu_plan.sh >> $Q/whisper-cpu-queue-2026-12-06-slow/queue.log 2>&1 < /dev/null &`
  - Without `ONLY` it is one lane that alternates the languages. When Cebuano reaches 500 h, give its lane Ilocano
    pools the slow lane has not started (two lanes must never share a step: each run holds its own lock).
- Stop a lane: `touch <its queue dir>/STOP` (pauses at the next chunk; remove the file before starting again).
- A step that stops because free memory is under the 25 GiB floor is retried every 10 minutes.
- One run's state: `python3 curation/job_scripts/2026-12-06/coord/whisper_pool.py status --pool P --tag T`
- Agreement: `python3 curation/job_scripts/2026-12-06/coord/compare_drafts.py --gemini-results .../mac/results --whisper NAME=DIR`
- GPU slots: `whisper_gpu_slots.sh` (one-hour slots through `gpu_job.sh`). The GB10 is reserved for TTS; this needs
  the owner's explicit OK and a board note first. Stop the CPU queue before starting GPU slots on the same pool.
- Tests: `~/chika-curation/.venv-batchasr/bin/python -m unittest curation/job_scripts/2026-12-06/coord/test_whisper_pool.py`

## bfloat16 on CPU (2026-12-07)

`--cpu-autocast bfloat16` keeps float32 weights and runs the matrix products in bfloat16 (the GB10's Arm cores have
bf16 and SVE2). Controlled check, 16 Cebuano clips, 2 threads on two idle fast cores: float32 791 s, autocast 289 s
(2.7x); float32 reproduced the stored 2026-12-06 drafts exactly. Loading the whole model in bfloat16 was 3.3x but
drifted further from float32, so only autocast is offered.

Same 120 Cebuano clips as the sample check above, mean / median:

| Pair | Word | Character | Corpus WER |
| --- | --- | --- | ---: |
| Whisper r3 bfloat16 vs float32 | 0.96 / 1.00 | 0.98 / 1.00 | 0.06 |
| Whisper r3 float32 vs Antigravity | 0.62 / 0.63 | 0.85 / 0.89 | 0.55 |
| Whisper r3 bfloat16 vs Antigravity | 0.61 / 0.63 | 0.85 / 0.89 | 0.54 |
| Whisper r3 float32 vs Gemini API | 0.53 / 0.54 | 0.81 / 0.85 | 0.60 |
| Whisper r3 bfloat16 vs Gemini API | 0.52 / 0.54 | 0.81 / 0.85 | 0.59 |

So bfloat16 changes some drafts a little and agrees with the Gemini lanes as well as float32 does. Every such draft
carries `asr_config.autocast = bfloat16` and its own cache key; runs are tagged `<model>-bf16-<tier>`. The float32
runs of 2026-12-06 (`asr-r3-cpu-a`, `asr-pub-cpu-a`) were paused at a chunk boundary and are kept; their clips are
skipped by the new runs.

Threads and cores: the run is nice 19, so a normal-priority job of another session that lands on one of its cores
stalls all eight threads at the next barrier (seen 2026-12-07 06:29 UTC when a Whisper training job started: every
thread dropped to 50 %). The plan now lets eight threads move over all ten fast cores (5-9,15-19).

In production the gain was smaller than 2.7x. Cebuano `remote-ceb-asr-v5-v1`, 8 threads: float32 took 13.6 s per
clip over 39 chunks (mean clip 24.9 s, 1.8x real time, mostly before another session's training job started);
bfloat16 took 9.6 s per clip over 14 chunks (mean clip 18.6 s, 1.9x real time, with that job running). The two are
not like for like (shorter clips, busier box); the 48-clip check below is. The Kapampangan archive pool (clips of
about 2 s) took 2.6 s per clip. The next section says why the gain is small.

## Where the CPU time goes, and `bfloat16-linear` (2026-12-07)

Profile of one batch of 8 clips, 10 threads on the slow cores, bfloat16 autocast:

| Part | Time | Scales with |
| --- | --- | --- |
| Encoder pass (always the padded 30 s) | 20-25 s (75 s in float32) | clips |
| First decode step (encoder output projected to cross-attention keys and values, 32 layers) | 4.3 s (11 s in float32) | clips |
| Every later token | 0.75-0.82 s | tokens of the longest clip in the batch |

So a batch of 20 s clips (about 100 tokens) spends three quarters of its time decoding, and bfloat16 does not help
there: per token, a third of the time was PyTorch's CPU attention kernel converting the cached keys and values
(8 x 1500 positions x 32 layers, 3.9 GB in float32) out of bfloat16, and autocast re-cast every weight at every
token because it caches cast weights only under `no_grad`, not under `inference_mode`.

`--cpu-autocast bfloat16-linear` keeps the encoder under autocast and, in the decoder, gives the linear layers
bfloat16 weights once and runs attention, layer norms and the residual stream in float32. A later token then costs
0.51 s. Check on 48 Cebuano clips (8 each of about 25, 20, 12, 8, 4 and 2 s), `whisper_pool.Transcriber`, 10 threads:

| Mode | Seconds | vs float32: identical drafts | Character agreement (mean, lowest) | Loop-flagged |
| --- | ---: | ---: | --- | ---: |
| float32 | 769 | | | 2 |
| bfloat16 | 448 (1.7x) | 39 of 48 | 0.997, 0.96 | 2 |
| bfloat16-linear | 364 (2.1x) | 40 of 48 | 0.997, 0.97 | 2 |

The Ilocano lane uses it since 2026-12-07 10:04 UTC and the Cebuano lane since 10:15 UTC, tags
`<model>-bf16lin-<tier>`, `asr_config.autocast = bfloat16-linear`. The plain-bfloat16 runs (`asr-r3-bf16-a`, paused
at 960 clips, and the finished `asr-pub-bf16-a`) are kept and their clips skipped.

Production pace in this mode, first chunks on 2026-12-07 with both lanes running and another session's GPU
training at 96 %:

| Lane | Minutes per 64-clip chunk | Seconds per clip | Mean clip | Real time | Loop-flagged |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cebuano, fast cores, 8 threads, `asr-r3-bf16lin-a` (4 chunks) | 5.0 | 4.7 | 16.6 s | 3.5x | 3 of 320 |
| same tier in plain bfloat16, `asr-r3-bf16-a` (last 10 chunks) | 10.7 | 10.0 | 18.4 s | 1.8x | 8 of 960 |
| Ilocano, slow cores, 10 threads, `asr-pub-bf16lin-a` (1 chunk) | 13.8 | 13.0 | 27.0 s | 2.1x | 12 of 128 |

On the fast cores the gain over plain bfloat16 is 2.1x, more than the 1.23x of the 48-clip check on the slow
cores; why was not isolated. The 12 flagged Ilocano clips are all TV Patrol Ilocos news clips whose draft ends in a
repeated word or phrase (6 to 24 distinct words in the last 40); flagged clips are not counted as transcribed.
Each lane holds about 12.5 GiB resident.

The pace moves with what the GPU is doing. After another session's training run started at 10:35 UTC (48 GiB on
the GPU, MemAvailable around 30 GiB, swap nearly full) the Cebuano lane took 7.4 minutes per chunk (12 chunks,
11:14-12:43 UTC) and the Ilocano lane 22 (4 chunks).

What is left is memory traffic, not arithmetic: each token reads the decoder's weights and all cached keys and
values. It probably shares the GB10's unified memory bandwidth with the GPU: one batch decoded at 0.37 s per token
in float32 against 0.65-0.68 s for the same computation minutes before and after, and the only change found was a
GPU training job of another session restarting in that minute (one observation, not tested further). Larger
batches spread the fixed part (batch 16: 0.75 s per token for twice the clips) but cost about 4 GiB more per lane,
which the 25 GiB floor does not leave while that job runs.

Second lane: with the tests above running on the ten slow cores from 08:25 to 10:03 UTC, the fast-core run's
chunks took 10.4 minutes on average (10 chunks) against 10.9 before (3 chunks), so a slow-core lane costs the fast
lane nothing measurable. (The slowdown seen on 2026-12-07 06:30 UTC and blamed on a slow-core run coincided with
the training job starting.)

Tried and rejected: a shorter encoder window for short clips. With the window cut to the clip length plus 1 s or
3 s (80 Kapampangan clips, median 2 s), the model added words (804 and 511 words against 451 with the full window),
14 and 2 clips were loop-flagged against 1, and character agreement with its own full-window draft fell to 0.69 and
0.87 (0.62 and 0.78 against the Gemini drafts, full window 0.84). Fixed wider windows fail the same way: on 64
Ilocano clips of 2-7 s in `bfloat16-linear` mode, a 15 s window took 337 s against 466 s and a 10 s window 278 s,
but only 16 and 12 of 64 drafts matched the full-window draft (word error 0.40 and 0.34 against it, 864 and 794
words against 747, one loop-flagged clip each against none). The fine-tunes need the padded 30 s.

The same 64 clips are a cross-check of the CPU mode against the GB10 drafts of November (same model, CUDA
float16, full window): 57 of 64 identical after lower-casing and stripping punctuation, character agreement 0.992
(lowest 0.73), word error 0.03.

## Stuck decodes on CPU

About 3-4 % of clips (more among the longest segments, which are often music) make Whisper repeat one phrase. On the
GPU `asr_batch` lets them run to 440 tokens and resamples up to five times; on CPU that cost minutes per clip and the
first queue attempt did not finish one 64-clip chunk in 40 minutes. CPU runs therefore cap decode length by clip
duration, stop a decode as soon as its output is periodic, keep the text but flag it
(`asr_decode.loop_stopped`, `repetition_unresolved`) and do not resample. The ledger does not count flagged clips
(`whisper_flagged_loop_hours`). Measured on the 16 longest `remote-ceb-asr-v5-v1` clips: 279 s for 432 s of audio,
2 flagged.

## Limits

- Hours are clip hours of machine drafts. Podcasts code-switch; sources Gemini labels as mostly another language
  (`bisaya-banter`, `subtle-ilokano-traits`) are left out of the Whisper runs but other sources still contain
  English and Tagalog stretches (Gemini labelled 76-97 % of Cebuano podcast audio as Cebuano, by source).
- Clips over 30 s are not attempted; clips under 1 s are left out of the plan.
- `remote-ilo-asr-rss-v2` may repeat lessons of `rss-v1` as different audio (see the TTB title dedup in
  `status/ilo.json`); it is last in the plan.

## A Mac GPU lane (`mac_lane.py`, 2026-12-07): works, not running

`whisper_pool.py --device mps` decodes on an Apple GPU with the CPU decode policy (token cap, loop stop, no
resampling). `mac_lane.py` wraps it for a Mac that is far from dwnd: it freezes the step's input on dwnd, fetches
the audio chunk by chunk (tar over ssh, every file checked against its SHA-256), deletes it when the chunk is
written, and sends each finished chunk back to `<pool>/asr-<tag>/chunks/` on dwnd, where the ledger counts it like
any other run. It is a guest on a laptop: it decodes only on AC power and after five minutes without keyboard or
trackpad input, unloads the model when it has to wait, backs off for ten minutes when the Mac starts swapping, and
waits while less than 10 GiB of disk are free.

Pilot on the control Mac (MacBook Pro M4, 32 GB), published Ilocano model, float16, batches of 8:

| Clips | Seconds per clip | Real time | Against the draft dwnd already had |
| --- | ---: | ---: | --- |
| 64 from the November GB10 run, mean 9.4 s | 1.38 | 6.9x | 62 of 64 identical to the GB10 draft (CUDA float16), character agreement 1.000 (lowest 0.98) |
| 64 of 27 s, first chunk of today's CPU run | 2.40 | 11.2x | 36 of 64 identical to the CPU draft, character agreement 0.974 (lowest 0.74); 6 loop-flagged |

The shortest batch of 8 took 7.9 s, so the floor is about 1 s per clip. The slow-core lane takes 13 s per 27 s
clip and the fast-core lane 4.7 s per 17 s clip.

End-to-end check on `remote-ilo-asr-rss-v2`, 6 s and longer (`asr-pub-mps-a`, 9,379 clips, 20.7 h frozen): 2 chunks,
128 clips, 0.95 h in 6 min 20 s including the load; the chunk files on dwnd are byte-identical to the Mac's and the
ledger counts 0.84 h. 12 of the 128 were loop-flagged, the same share as the CPU lane had on its first 27 s clips:
the published Ilocano model loops on about 9 % of 27-30 s clips on either device. The run is paused there
(`--max-seconds`) and resumes at chunk 2.

It is not left running, because this Mac is short of memory and disk and that is its owner's call: another model
server holds about 16 GB of the 32 GB (a first pilot that loaded float16 and float32 together pushed the Mac 5 GB
further into swap; float16 alone, about 7 GB, ran twice without new swap), 11 GiB of disk are free, and the link to
dwnd is a relayed 0.4 MB/s (enough: 64 clips of 27 s are 27 MB). To start it (from the repo root on the Mac;
`caffeinate -i` keeps the Mac awake while it runs):

    caffeinate -i curation/outputs/whisper-mac/venv/bin/python curation/job_scripts/2026-12-06/coord/mac_lane.py lane \
        --language ilo --model sapinsapin/whisper-large-v3-pld-ilo-norm --revision 00f3c4812849d7abfc0bb3519741b466457368ab \
        --exclude-sources subtle-ilokano-traits remote-ilo-asr-rss-v2:pub-mps-a:6 remote-ilo-asr-rss-new-v1:pub-mps-a:6 \
        >> curation/outputs/whisper-mac/logs/lane.log 2>&1 &

Give it steps from the end of the dwnd order (`whisper_cpu_plan.sh`). Everything it needs is in
`curation/outputs/whisper-mac` on the Mac (7 GiB: a venv with torch, transformers 5.19.0, soundfile and numpy, and
the public model, 5.75 GiB); delete that folder to get the space back. Not done yet: the frozen input of a 3 s or
1 s tier is large (a row is about 8 kB, `remote-ilo-asr-rss-v2` has 288,000 rows under 6 s), so it should be
slimmed before it is copied to the Mac; the Cebuano checkpoint (5.8 GB) is only on dwnd; and resampling of
loop-flagged clips, which the GPU could afford, is off as on the CPU.

## GPU slots on the GB10 (from 2026-12-20)

The owner answered "GB10 one-hour slots" on 2026-12-20: the Whisper drafts may use the GB10 in one-hour slots, with
TTS keeping priority. `whisper_gpu_plan.sh` runs `whisper_gpu_slots.sh` pool by pool (`GB10_OK=2026-12-20`): each slot
takes `~/work/chika-moss/gpu.lock` through `gpu_job.sh` (declared 12 GiB), stops at a chunk boundary after 55 min, and
leaves the lock free for 120 s so a queued TTS job runs next. Decoding is the published-revision CUDA config of the
November batch runs (greedy, float16, temperature fallback on looping drafts), so the drafts match the earlier ones.

The GPU queue takes only languages that no CPU lane has: Hiligaynon `remote-hil-asr-rss-v1`, then Filipino
`remote-fil-asr-rss-v1`, tag `pub-gpu-a`, clips of 1 s and longer. Queue dir `outputs/whisper-gpu-queue-2026-12-20`
(`queue.log`, one log per pool); stop with `touch <queue dir>/STOP`; board claim `job:whisper-gpu-slots`.

First Hiligaynon chunk (256 clips of 27 s, the longest in the pool, with both CPU lanes busy): 827 s, so 3.2 s per clip
and 8.4 audio hours per GPU hour; 35 % of the clips were re-decoded at a sampling temperature.

Results: Hiligaynon `remote-hil-asr-rss-v1` finished 2026-12-21 21:27 UTC (253,478 clips, 267.4 h, 1.7 % temperature
fallbacks), Filipino `remote-fil-asr-rss-v1` 2026-12-22 10:42 UTC (175,241 clips, 250.4 h, 0.8 %): about 10 audio
hours per hour of wall time, gaps included. Bikol (`sapinsapin/whisper-large-v3-pld-bcl-norm@a35847d1`, cached on
dwnd 2026-12-30) runs next: `remote-bik-asr-rss-v1`, `-dzgb-v1`, `-v5-v1`.
