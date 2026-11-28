# Kapampangan (pam) raw audio sources, 2026-11-28

Chika had no Kapampangan audio before today. This pass covered podcasts, live radio, archives and open datasets,
checked the language from the audio, and started the pipeline on the little that passed. Registries:
`curation/kapampangan_sources.json` (RSS, read by `curation.collect`), `curation/pam_radio_stations.json` (the
`acquire_radio --stations-file` list) and `curation/kapampangan_archive_sources.json` (archives, datasets and sources
that need permission). Live status: `curation/status/pam.json`. Rights are unknown everywhere, and every row stays
`draft` and private.

## Summary

| Route | Hours found | Language from audio | State |
| --- | --- | --- | --- |
| Podcasts (iTunes + Spreaker) | 1.72 h in 2 feeds | Kapampangan | Acquired, VAD done (0.82 h), Gemini running |
| Live radio, 10 stations | Unknown | Saturday evening: music and Tagalog | Time-of-day probe on Sun 29 and Mon 30 Nov |
| GRN *Words of Life* | 0.75 h | Publisher says pam | Ready after a terms check |
| Jesus Film (archive.org) | About 2 h | Title says Kapampangan | Rights unknown |
| YouTube Masses, PTV Balitang Kapampangan, CLTV36 | Not measured, probably hundreds of hours | Titles say Kapampangan (Masses, PTV) | YouTube terms; Tim decides |
| FCBH New Testament, YouVersion, broadcaster archives | About 20 h (NT), more from archives | Kapampangan | Needs permission |

**500 h is not reachable from open, terms-clean sources.** Open sources give about 2-4 h. The real volume would come
from three places. The first is Kapampangan Masses and regional newscasts on YouTube and Facebook, which needs Tim to
decide on platform terms. The second is daytime Kapampangan talk on local radio, if the probe finds any. The third is
archive requests to broadcasters and institutions: RBC Media Group (CLTV36 and RW 95.1), PTV, the Archdiocese of San
Fernando and Holy Angel University's Center for Kapampangan Studies.

## Podcasts

- **Method.** `curation/job_scripts/2026-11-28/pam/discover_podcasts.py` searched the iTunes Search API (PH and US
  stores) and the Spreaker search API with 57 keywords: language names, "amanung sisuan", Mass, sermon, news, and town
  names such as Angeles, San Fernando, Tarlac, Guagua and Porac. It got 7,381 hits on 3,350 feeds. Directory search
  matches loosely: the iTunes "kapampangan" query returns 188 general Filipino shows. So
  `scan_feeds.py` then fetched all 3,064 feeds returned by a Kapampangan or Pampanga keyword and counted Kapampangan
  markers in the full RSS text. That left 117 feeds with a marker. Almost all of them only mention Pampanga (horror
  stories, national news, SBS Filipino).
- **Shows that present themselves as Kapampangan.** Each was sampled with 30 s snippets from mid-episode and checked
  with CPU MMS-LID-4017 plus Gemini excerpts (method below).

| Feed | Episodes | Listed h | Audio check | Decision |
| --- | --- | --- | --- | --- |
| JCbecuran2015 Poesia (Kapampangan poems) | 12 | 1.14 | MMS pam 3 of 4; excerpt "Ing tuling minyemu … Kingawen ku" | **Accepted** |
| Banal a Pasyun ning Guinung Jesucristo | 3 | 0.58 | excerpt "Manga ding pipin kulisap … Keka. E balay" | **Accepted** (chanted) |
| Seselan na Kamu! ("for Kapampangans") | 3 | 1.54 | MMS tgl 0.96-0.998 ×3; excerpt "Tinuro ko po sa … nung 2005" | Rejected: Tagalog/English |
| Spotlight, CLTV36 | 38 | 16.7 | MMS tgl 0.997 ×3 | Rejected: Tagalog |
| Kapampangan Nation | 1 | 0.12 | MMS eng 0.99 | Rejected: English |
| Sittie Aisa Kapampangan, Jhon Arley Pampango | 1 each | <0.2 | surnames, not language | Rejected |

- **Acquisition.** The accepted feeds were downloaded with `curation.collect` into `acquire-pam-rss-v1`: 15 files,
  1.716 h, no errors. Thru the Bible has no Kapampangan feed (the API rejects pam).

## Live radio

- **Discovery.**
  - radio-browser.info by state, language, tag and name: Pampanga, Tarlac, Angeles, San Fernando, Clark, kapampangan.
  - onlineradiobox: Pampanga, Tarlac and town searches, plus station pages for stream URLs.
  - zeno.fm: search API, with stream URLs taken from the station pages' Nuxt data.
- **Stream check.** Each URL was tested with ffmpeg on dwnd using curl's user agent.
  - 8 streams returned audio and are in `pam_radio_stations.json`.
  - Two zeno mounts (Radyo Guagua 99.9, Newsline 103.1) returned 5XX at 19:40 PHT. They are listed for a daytime retest.
  - Brigada News FM Pampanga (`pampangastream.brigadanews.ph`) returns 403 Forbidden. It was not retried with other
    headers.
  - GV AM 792 (DWGV, Angeles) is described as the area's main AM talk station. The stream labelled "Newsline Central
    Luzon 103.1" in radio-browser has a host named `gvamaudio`, which may be GV AM. Not confirmed.
- **Test capture.** A 10 minute test ran at 19:38 PHT on Saturday 28 Nov (`radio-test-pam-2026-11-28`). 7 of 8
  captures completed. Hot FM DWCL dropped after 21 s.
  - All 7 played mostly music.
  - The one talk station, Radio Libertas (Holy Cross College), was Tagalog. MMS gave tgl 0.997 on 4 of 4 snippets, and
    the excerpt was "Sa atin pong mga viewers and listeners…".
  - No station is accepted yet, so `radio-pam-v1` has not started.
- **Probe now running on dwnd** (`job:radio-probe-pam-2026-11-28`). It takes 10 minute samples of all 10 candidates at
  05:30, 07:00, 09:00, 12:00 and 17:00 PHT on Sunday, and at 05:30, 06:30, 08:00, 10:00, 12:00 and 16:00 PHT on Monday.
  Local news, commentary and Mass are expected in those hours.
- **Language check on the probe.** `probe_lid_loop.sh` runs MMS-LID on the new snippets every 30 minutes on CPU. The
  next session should send about 3 talk snippets per station with a high pam score to Gemini for an excerpt check. A
  station that passes goes to the coordinator's `radio_loop.py` (2 h chunks, 05:00-21:00 PHT) writing into
  `radio-pam-v1`. Then run `prepare_pipeline.py --kind radio`.

## Archives and datasets

- **Open datasets.**
  - `espnet/mms_ulab_v2` lists pam. Its audio is Global Recordings Network material, and GRN's pam page has a single
    44:44 programme, so expect under 1 h.
  - FLEURS, VoxLingua107 (107 zips, no pam) and Common Voice (451 locales, no pam) have none.
  - The HF Hub has Kapampangan text sets (Wikipedia, dictionary embeddings, alpaca_kapampangan) but no speech.
- **GRN.** The *Words of Life* programme is a direct download (34.9 MB zip). It is free for evangelism use; read the
  terms before acquiring it.
- **YouTube and Facebook.**
  - Masses: the Archdiocese of San Fernando and parish channels stream Kapampangan Masses weekly, with titles such as
    "Catholic Kapampangan Mass – Ing Kapat nang Aldo ning Simbang…".
  - News: PTV *Balitang Kapampangan* is a weekly newscast. CLTV36 posts daily full newscasts, but its website headlines
    are in Tagalog.
  - None of this was listed or downloaded. YouTube's terms do not allow downloads without permission, and Facebook
    forbids automated collection. `yt-dlp` was not used.
- **Needs permission.**
  - Faith Comes By Hearing Pampangan NT (PAMPBS, about 20 h).
  - YouVersion PmPV audio.
  - MegaVoice *Story of Jesus*.
  - Archives held by RBC Media Group and Holy Angel University.

## Language-check method and the Gemini quota

- **The shared Gemini key is on the free tier.** The flash models allow 20 requests per model per day, shared by every
  agent. Today 3.6, 3.7 and 3.8 flash were already used up. `pam_lid.py` now stops on any per-day 429 or any retryDelay
  over 10 minutes instead of retrying.
- **First pass: MMS-LID on CPU.** `mms_lid.py` runs facebook/mms-lid-4017 (CC BY-NC 4.0; labels include pam, tgl, ilo
  and pag) on dwnd's CPU with CUDA hidden.
  - It agreed with the excerpts on every speech snippet checked: Tagalog talk at 0.96-0.998, Kapampangan poems at
    0.56-0.80 pam.
  - It is useless on music and chant, where it picks random languages.
- **Confirmation: Gemini flash-lite excerpts.** About 3 per source, judged on the function words.
  - Flash-lite's own label is not reliable. It called the Tagalog Seselan excerpt "pam 0.85".

## Transcription

- **Pipeline.** `prepare_pipeline.py` (copied from claude-ceb) runs from the repo on dwnd. It turned 1.72 h raw into
  235 windows and then 992 VAD clips (0.818 h) in `remote-pam-asr-rss-v1`. `import_media` and the schema accept `pam`,
  so no shared-module change is needed.
- **Gemini worker.** `gemini_pam.py` is copied from claude-ilo with a Kapampangan prompt (`pam-batch-v1`). It runs on
  the Mac with `gemini-3.5-flash-lite`, up to 15 clips or 60 s per request, a cap of 50 requests a day and concurrency 1.
  - Plan: `remote-pam-gemini-rss-v1`, 50 chunks of 20 clips.
  - Results sync to dwnd under `mac/`.
- **Spot check of the first 20 clips.**
  - All 20 are Kapampangan, with lines such as "agyang nanu ku at nanu pa" and "kasalanan uling ing pamagpabusta".
    Translations are plausible.
  - The poems keep the poet's older c/k spelling.
  - Rows are `machine_draft`.
- **Throughput.** On the free tier the corpus needs about 70-200 requests, because the merge check splits suspect
  batches, so it finishes in 2-4 days.
- **Paid tier (Tim's decision).** At 32 audio tokens per second, one hour is about 115k input tokens. Prompt overhead
  adds about 70k text tokens per hour at 15 clips per request, and transcript plus translation output is about 30k
  tokens. The flash-lite and flash 2.5-era list prices give roughly $0.05-0.20 per audio hour, so about $25-100 for
  500 h. These prices are my estimate; check current pricing before relying on them.
