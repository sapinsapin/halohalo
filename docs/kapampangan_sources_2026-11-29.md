# Kapampangan (pam) video and archive sources, 2026-11-29

Tim approved YouTube and Facebook downloads and the GRN and Jesus Film archives today, for private training only.
This pass listed the YouTube sources, fetched the two archives and froze a pool from them. **No YouTube audio was
downloaded: YouTube answers every per-video request from dwnd with "Sign in to confirm you're not a bot".** That was
recorded and not worked around. Registry: `curation/kapampangan_video_sources_2026-11-29.json`. Plan:
`curation/pam_video_download_plan.json`. Live status: `curation/status/pam.json`. Scripts:
`curation/job_scripts/2026-11-29/pam/`.

## Result

| Route | Listed h | Downloaded h | VAD h | State |
| --- | --- | --- | --- | --- |
| GRN *Words of Life* (13 tracks) | 0.75 | 0.745 | 0.43 | Frozen in `remote-pam-asr-archive-v1` |
| Jesus Film Kapampangan dub (archive.org, audio only) | 2.03 | 2.029 | 0.79 | Frozen in `remote-pam-asr-archive-v1` |
| YouTube, 12 kept or capped sources | 2,929 | 0 | 0 | 499.8 h planned; blocked on dwnd |
| YouTube, needs an audio check first | about 9,000 | 0 | 0 | Listed only |
| Facebook pages | not listed | 0 | 0 | No listing without a signed-in session |

The frozen pool `remote-pam-asr-archive-v1` has 1,858 clips, 1.219 h, in the same layout as `remote-pam-asr-rss-v1`.

## The YouTube block

- yt-dlp 2026.11.23 with its JS runtime (deno, yt-dlp-ejs) is installed in `~/chika-curation/.venv-compute` on dwnd.
- Searches and channel listings (`--flat-playlist`) work. Every watch-page request fails with the bot message, also
  with `--skip-download` and for 30 s sections. Two videos on two channels were tried, then the runner's own 9-clip test.
- Not tried, on purpose: cookies, login, other player clients, tokens, proxies.
- Because snippets are blocked too, **no YouTube source has an audio language check**. Decisions rest on titles.
- Ways forward, all Tim's call: another host for the download, his own cookies file on dwnd, or files from the owners.

## YouTube sources kept (download order)

| # | Source | Kept items | Listed h | Planned h | Evidence (titles only) |
| --- | --- | --- | --- | --- | --- |
| 1 | Umpukan Kapampangan (talk show) | 72 | 72.8 | 72.8 | every episode "Umpukan Kapampangan Ep. N" |
| 2 | Kapampangan Podcast | 15 | 2.8 | 2.8 | Kapampangan episode titles |
| 3 | PTV Balitang Kapampangan clips (theARchannel) | 9 | 0.2 | 0.2 | fully Kapampangan headlines |
| 4 | CCMI Pulpit of Grace, Kapampangan service | 46 | 53.2 | 53.2 | "KAPAMPANGAN SERVICE" in title |
| 5 | Education Technology, MTB-MLE Kapampangan lessons | 127 | 101.7 | 60 | "MTB MLE 1-3 Kapampangan" |
| 6 | DepEd Philippines, same series | 104 | 83.9 | 40 | same; duplicates likely |
| 7 | CLTV36, Kapampangan-titled shows | 1,037 | 129.5 | 40 | "Bawal ing Tsismis…", "Amanung Sisuan"; filter is loose |
| 8 | Good Shepherd Parish, Bulaon (Mass) | 764 | 1,184.3 | 60 | "(Kapampangan Mass)" |
| 9 | ASOLL Rectoral Media Group (Mass) | 362 | 549.3 | 50 | "Catholic Kapampangan Mass" |
| 10 | sjvAMOS (Mass) | 314 | 377.4 | 45 | "Kapampangan Mass" |
| 11 | San Agustin, Lubao (Mass) | 270 | 325.8 | 45 | "KAPAMPANGAN MASS" |
| 12 | San Luis Gonzaga Parish (Mass) | 32 | 48.1 | 30.8 | "Misang Kapampangan" |

Talk comes first. Masses are capped per parish for speaker variety; they include sung parts and waiting time, and
homilies may mix Tagalog.

## Rejected or waiting

- **Rejected.** CLTV36 as a whole (2,803 h; Tagalog headlines, and its Spotlight podcast was Tagalog by MMS-LID on
  28 Nov). RW 95.1 FM (883 h; Tagalog headlines and music). Fr. Jowel Gatus (titles say Filipino Mass). PTV Philippines
  (only short promos; the full newscast is not archived on YouTube).
- **Needs audio first.** ASF Radio 91.9 FM of the Archdiocese of San Fernando (5,954 h; programme names are part
  Tagalog, part Kapampangan). Newsline 103.1 (2,979 h; "Tatak Kapampangan" and "Amanung Sisuan" are 91 h). Six small
  channels (71 h): Pusoy Dos comedy, Burgie D. parodies, Renato Alzadon poetry, We The Lokal, INCRadio Pampanga,
  Roland De La Paz, plus the Center for Kapampangan Studies channel (3.5 h).
- **Radio.** The Sunday probe (5 slots, 10 streams, 138 snippets) found no Kapampangan by MMS-LID.

## Archives and their terms

- **GRN.** Programme pages state the recordings may be freely copied for personal or local ministry use if not
  modified and not sold. Fetched from the public media zip. MMS-LID: 8 of 12 track snippets pam at 0.996-0.998; four
  tracks are hymns.
- **Jesus Film.** Third-party archive.org upload with no licence. jesusfilm.org allows personal use and forbids
  distribution and derivative works. Only the audio stream was copied (59.7 MB). MMS-LID: 4 of 6 snippets pam, 1 Tagalog.
- Rights stay `unknown` on every row; private training only.

## To start the download later

On a host that YouTube does not wall, from the repo checkout, with `yt-dlp[default]` and `deno` in the venv and the
`discovery/inventory` directory copied into the output root:

```sh
setsid nohup python curation/job_scripts/2026-11-29/pam/run_download.py --root ROOT --plan curation/pam_video_download_plan.json >> ROOT/runner.log 2>&1 < /dev/null &
```

It downloads audio only, one process, with `--sleep-requests 1 --sleep-interval 3 --max-sleep-interval 8`, keeps
`ROOT/ledger.jsonl`, stops at 250 GiB free, on `ROOT/STOP`, at 500 h, or on the bot wall. Then run
`prepare_pipeline.py --kind archive … --target remote-pam-asr-video-v1 --wait-file DOWNLOAD_DONE`.
