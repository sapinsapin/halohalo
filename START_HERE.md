# Start here: the Chika draft datasets

For any agent or person who picks up this work with nothing but this repository and the dataset. Figures are from
30 December 2026.

**What this is.** Speech from podcasts, radio and video in six Philippine languages, cut into clips, with machine
transcripts. The goal the owner set is 500 drafted hours per language. **Nothing here is a checked transcript.** Every
row is `draft`, and the right to use the audio is `unknown` for all of it.

## What exists

<!-- TABLE START -->
| Language | Drafted (h) | Drafted clips | All clips (h) | Transcribers | Audio, not prepared for a release |
| --- | ---: | ---: | ---: | --- | ---: |
| Cebuano (`ceb`) | 525.5 | 354,803 | 552.0 | an agent listening, Gemini, Whisper | 31.0 GiB |
| Ilocano (`ilo`) | 695.9 | 715,187 | 712.5 | an agent listening, Gemini, Whisper | 38.1 GiB |
| Hiligaynon (`hil`) | 465.5 | 372,853 | 476.7 | an agent listening, Whisper | 19.0 GiB |
| Filipino (`fil`) | 340.2 | 247,942 | 332.6 | an agent listening, Whisper | 15.8 GiB |
| Bikol (`bik`) | 287.8 | 166,167 | 290.2 | an agent listening, Whisper | 13.4 GiB |
| Kapampangan (`pam`) | 2.2 | 2,826 | 184.8 | an agent listening, Gemini, Whisper | 11.3 GiB |

The tables also hold older runs that the ledger does not read (Hiligaynon 1.5 h, Filipino 7.8 h more). They are marked `ledger_source = false`.
For Filipino and Hiligaynon the drafted hours include clips from those early runs that are in no clip list, so "drafted" can be larger than "all clips".
<!-- TABLE END -->

**Drafted** counts each clip once, by the SHA-256 of its audio, if at least one transcriber wrote text for it that is not a
stuck decode. In the tables: distinct `audio_sha256` where `counts_as_draft` and `ledger_source` are true. The script that
counts it is `curation/job_scripts/2026-12-06/coord/transcribed_ledger.py`. **Audio, not prepared for a release** is the size
of the clips that are in no folder that was prepared for `sapinsapin/chika`.

## Where each part lives

| Part | Place | Who can read it |
| --- | --- | --- |
| Code, methods, counts | this repository, branch `chika-curation-workflow` | everyone. So never put transcript text, audio, keys or personal data here |
| Draft tables: every transcriber's version, one row per clip and version | Hugging Face dataset `sapinsapin/chika-drafts`, configs `drafts_<lang>` | **private**: members of the organisation |
| Clip lists: every clip in a prepared pool, with or without a draft | same dataset, configs `clips_<lang>` | private |
| Audio of the clips | the GB10 server, in the data folder; `audio_path` in `clips_<lang>` is relative to it. The dataset card says which languages also have audio on the Hub | people with a login |
| Older released snapshots | Hugging Face dataset `sapinsapin/chika`, recorded in [docs/dataset_releases.md](docs/dataset_releases.md) | public page, access on request. Add nothing new there without the owner's yes |
| Who is doing what now | claim board on the GB10 | people with a login |

Language codes: `ceb` Cebuano, `ilo` Ilocano, `hil` Hiligaynon, `fil` Filipino, `bik` Bikol, `pam` Kapampangan.

### On the GB10 (`ssh dwnd`)

Every command on this page and in the guide uses these names. Set them first:

```sh
cd ~/chika-curation/repo && git pull --ff-only                # the checkout of this repository
OUTPUTS=~/chika-curation/curation/outputs                     # the data folder
PY=~/chika-curation/.venv-publish/bin/python                  # has pyarrow and huggingface_hub; the system python3 does not
(cd ~/chika-curation && python3 agent_sync.py status)         # the claim board: who holds what
(cd ~/chika-curation && python3 agent_sync.py log -n 30)      # results and warnings the others left
```

## What to do next

1. Read [AGENTS.md](AGENTS.md): how to share the machine and how to claim. Then the top of [HANDOFF.md](HANDOFF.md): what
   is running and what waits for the owner. If a number differs from the ledger, believe the ledger.
2. Look at the board and its log. **If someone holds the claim for an item below, do not start it.** Leave them a note
   (`python3 agent_sync.py note --agent <you> "..."`), or take the next one.
3. Take the first item that is free:

| Language | What is missing | Next step |
| --- | --- | --- |
| Kapampangan | 498 h | The largest gap. 150,522 clips of a second or longer (178.8 h) had no draft on 30 December. An agent is drafting 77.5 h of them now: see below |
| Bikol | 212 h | All clips of a second or longer were tried. Needs new audio |
| Filipino | 160 h | All clips of a second or longer were tried. Needs new audio |
| Hiligaynon | 34 h | All clips of a second or longer were tried. The 200 h radio recording already held should close the gap |
| Cebuano, Ilocano | none | Past 500 h. Checking the drafts would help more than adding any |

- **The radio recordings** (200 h Hiligaynon, 182 h Bikol, 61 h Filipino, before silence is cut out) are on the GB10 but not
  yet cut into clips. The import needs 200 GiB of free disk; the server has about 150. Freeing or buying space is for the owner.
- **Kapampangan, Bikol and Filipino cannot reach 500 h with the audio we hold**, even after every import. They need new sources.
- **If everything above is taken or blocked,** make a small listening sample of a language you can hear, under your own claim.
  A second, independent version of clips that already have a draft is useful in every language.
- **The bigger gap is quality, not hours.** No language has a set of clips transcribed by a person to measure these drafts
  against. That needs a speaker of the language.

### Kapampangan: the state of the language check

Pool `remote-pam-asr-video-v1`. A first check on 6 December used a few 30-second pieces per source. A larger one on
30 December sampled 626 clips; its result is on the board. Both were made by machines; no speaker of Kapampangan took part.

| Source | Clips | Hours | 6 December, then 30 December |
| --- | ---: | ---: | --- |
| `yt-ccmi-kapampangan-service` | 52,187 | 41.0 | one of three services was Kapampangan, one was English. **Held: do not draft it yet** |
| `yt-edtech-mtb-kapampangan` | 44,619 | 48.6 | pass, pass |
| `yt-umpukan-kapampangan` | 35,376 | 43.5 | pass with Tagalog, pass |
| `yt-deped-mtb-kapampangan` | 20,403 | 24.1 | pass with English lesson words, pass |
| `yt-cltv36-kapampangan-shows` | 13,564 | 22.9 | pass, pass |
| `yt-kapampangan-podcast` | 2,731 | 2.4 | mixed, pass |
| `yt-thearchannel-ptv-bk` | 125 | 0.2 | pass, pass |

Drafting of the six sources that passed began on 30 December on the CPU: 25,036 clips of 6 seconds and longer, 77.5 h. After
that, 78,916 clips of 1 to 6 seconds (61.5 h) of the same sources are left, and 46,570 clips (39.7 h) of the held source.

## How to transcribe more

| Way | When | How |
| --- | --- | --- |
| Our Whisper models | bulk drafts of a whole pool | the command below; background in [curation/job_scripts/2026-12-06/coord/README.md](curation/job_scripts/2026-12-06/coord/README.md) |
| Listening, by any agent or person that can hear audio | small sets, a second opinion, checking the language | [docs/transcription_guide.md](docs/transcription_guide.md), a full example from claim to check |
| Gemini, free tier | a small daily amount, with a language label and a translation | `curation/job_scripts/2026-11-28/<lang>/`. Needs a key that only the owner can place. Never turn on billing |

**Whisper on the CPU** needs no permission, but it needs a claim: `job:whisper-cpu-queue` and `data:<pool>`. This example is for
the Kapampangan pool without the held source. **Choose a tag that no folder in the pool uses yet**
(`ls $OUTPUTS/remote-pam-asr-video-v1`): a tag keeps the clip selection of its first start, and a second start with other
options silently goes on with the old one. Started again with the same tag, it goes on where it was:

```sh
HF_HUB_OFFLINE=1 nice -n 19 taskset -c 5-9,15-19 ~/chika-curation/.venv-batchasr/bin/python \
    curation/job_scripts/2026-12-06/coord/whisper_pool.py run --pool remote-pam-asr-video-v1 --tag <new tag> \
    --language pam --batch-size 8 --chunk-rows 64 \
    --model sapinsapin/whisper-large-v3-pld-pam-norm --revision adbd714c4f2a8dd69e6d5ebb5972880d99588288 \
    --device cpu --threads 8 --cpu-autocast bfloat16-linear --min-seconds 1 --exclude-sources yt-ccmi-kapampangan-service
```

The same command with `status` in place of `run`, and only `--pool` and `--tag`, shows how far it is. This command was put
together from the queue scripts that drafted Cebuano and Ilocano; it was not run in this exact form. It
takes the single best guess at each word (beam 1), like all bulk drafts so far. HANDOFF.md mentions a test that favoured beam 5
for Kapampangan; this script does not offer it.

**Whisper on the GPU** is for the owner to allow. The GPU is reserved for speech synthesis. On 20 December the owner allowed
Whisper drafts in one-hour slots through the shared lock (`whisper_gpu_slots.sh`), where synthesis goes first. Any other use
needs a new yes, and a note on the board that claims a yes does not count.

A new run always writes to a **new** folder. Drafts made by listening go to `$OUTPUTS/native-<lang>-<name>-v1/results.jsonl`.
The table builder reads that name; the ledger does not yet, so they do not add to the hours above.

### A small dry run (changes nothing, needs no GPU)

After the setup block above:

```sh
DRY=$(mktemp -d)
python3 -m curation.transcribe_batch queue --clips $OUTPUTS/remote-pam-asr-video-v1/input.jsonl --audio-root $OUTPUTS \
    --language pam --limit 3 --output $DRY/queue.jsonl
python3 -m curation.transcribe_batch next --queue $DRY/queue.jsonl --results $DRY/results.jsonl --audio-root $OUTPUTS -n 3
python3 -m curation.transcribe_batch check --queue $DRY/queue.jsonl --results $DRY/results.jsonl
```

It worked if `queue` says 3 clips and `audio_files_missing` 0, `next` lists three clips, and `check` says 3 missing and
`"ok": false`, because nobody has answered yet. A wrong path or language code stops with an error.

## How to check it

- **Hours:** `python3 curation/job_scripts/2026-12-06/coord/transcribed_ledger.py --languages ceb,ilo,pam,bik,hil,fil`
- **Tables:** `$PY curation/job_scripts/2026-12-30/drafts/build_tables.py --outputs $OUTPUTS --out <new folder> --languages pam`
  rebuilds them. Its `hours_ledger_rule` must equal the ledger's hours for that language.
- **Uploads:** only with `curation/job_scripts/2026-12-30/drafts/publish_private.py`. It asks the Hub whether the dataset is
  private before every upload and stops if it is not.
- **Code:** no environment on the GB10 has every package, so join two:
  `PYTHONPATH=$(ls -d ~/chika-curation/.venv-compute/lib/python3.*/site-packages) $PY -m unittest discover -s curation -t . -p 'test_*.py'`

## What is not verified

- No transcript, translation or language label was checked by a person. Whisper drafts have no language label at all.
- The language of a clip is the language of its source, not a finding. Clips contain English and Tagalog, and some are
  wholly in another language.
- Some rows are music or noise. Rows where Whisper got stuck repeating itself have `decode_loop = true`. They stay in the
  table and do not count as drafted.
- Two transcribers that agree can both be wrong. They are not independent evidence of what was said.
- 250 clips (50 per language, none in Kapampangan) are the comparison set of November: `gold-chika-v1` in `runs`. Their
  reference text was written by Gemini and checked by no person. Keep them, and every row with the same `audio_sha256`, out of
  any training set.
- Speakers are unknown, so nothing here can prove that a training set and a test set have different speakers.
- About 16,000 drafted Filipino clips and 1,200 Hiligaynon clips come from early runs and are in no clip list. Whether their
  audio still exists was not checked.

## The rules

1. This repository is public: counts, timings and hashes only. When in doubt, leave it out.
2. `sapinsapin/chika-drafts` stays private. Only the owner may make any of it public.
3. Rows stay `draft` and `unassigned`. Rights stay `unknown` until there is evidence. Audio with unknown rights is for
   private work only.
4. Keep every transcriber's version. Never overwrite one with another, and never edit a finished run.
5. The PLD corpus has its own licence and is not part of these datasets.
6. No key, token or password in a file, a command you show, or the board.
7. Buying storage, turning on billing, deleting audio and publishing are the owner's decisions.
