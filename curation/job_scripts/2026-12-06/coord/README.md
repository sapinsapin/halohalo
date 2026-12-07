# Two transcribers toward 500 transcribed hours (2026-12-06)

Goal: 500 h of clips per language that carry a nonempty machine draft, with the trained Whisper models as a second
transcriber beside the Gemini lanes. All drafts stay `review_status = draft`; nothing here verifies a transcript.

## Who transcribes what

| Transcriber | Where | Rate | Role |
| --- | --- | --- | --- |
| Gemini API workers (`2026-11-28/<lang>/gemini_<lang>.py`) | Mac, free tier | about 1 h of audio a day in total | pool order over `remote-<lang>-asr-rss-v1`; gives language labels and a translation as well as text |
| Antigravity (native Gemini) | Mac, same result files | bursts | same chunks; the workers skip clips it finished |
| Trained Whisper (`whisper_pool.py`) | dwnd-01, CPU now (bfloat16 since 2026-12-07), GPU slots only with the owner's OK | float32: 13 s per 25 s clip (1.9x real time) and about 4.5 s per short clip; bfloat16: about 3.5 s per 3 s clip while a training job of another session shared the cores; GPU about 0.5 s per clip | bulk drafts of every frozen pool, longest clips first |

The Whisper runs do not skip clips the Gemini lanes did, and the Gemini lanes do not skip Whisper clips: the overlap
is the running quality sample (`compare_drafts.py`). A clip counts once however many engines drafted it.

## The check for "done"

```bash
ssh dwnd 'cd ~/chika-curation/repo && python3 curation/job_scripts/2026-12-06/coord/transcribed_ledger.py --languages ceb,ilo,pam,bik,hil,fil'
```

It joins every pool and every transcript source by clip audio SHA-256 and prints transcribed hours, the gap to 500 h
and hours per engine and per pool. Done for a language = `transcribed_hours >= 500`.

State on 2026-12-07 05:57 UTC (clip hours, drafts; Whisper rows flagged as stuck decodes are not counted, 1.7 h for ceb; bik, hil and fil are from 05:46 UTC):

| Language | Transcribed | In frozen pools | Open | 500 h reachable from frozen pools |
| --- | ---: | ---: | ---: | --- |
| ceb | 98.3 | 552.0 | 453.7 | yes |
| ilo | 82.5 | 712.5 | 630.0 | yes |
| pam | 2.0 | 2.0 | 0.0 | no: 260.9 h downloaded audio is on reth5et, which is offline |
| bik | 80.8 | 290.2 | 209.4 | no: needs the radio captures imported (87.8 h captured so far) |
| hil | 198.5 | 476.7 | 278.2 | no: needs the 200 h radio capture imported |
| fil | 89.8 | 344.9 | 255.1 | no: needs more pools frozen |

On 2026-12-06 21:19 UTC it was ceb 82.1, ilo 82.3: the CPU queue added 15.9 h of Cebuano in its first 8.8 h.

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

- CPU plan (pam archive pool first, then ceb and ilo in turn), one run at a time, 8 threads over the 10 fast cores, bfloat16:
  `setsid nohup curation/job_scripts/2026-12-06/coord/whisper_cpu_plan.sh >> ~/chika-curation/curation/outputs/whisper-cpu-queue-2026-12-06/queue.log 2>&1 < /dev/null &`
- Stop it: `touch ~/chika-curation/curation/outputs/whisper-cpu-queue-2026-12-06/STOP` (pauses at the next chunk).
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
thread dropped to 50 %). The plan now lets eight threads move over all ten fast cores (5-9,15-19). A second run on
the ten slow cores did 15.6 s per clip in float32 and seemed to slow the main run; not used.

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
