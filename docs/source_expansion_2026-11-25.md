# Raw audio source expansion, 2026-11-25

Discovery pass for new raw audio in Bikol, Hiligaynon, Ilocano, Cebuano and Filipino. **Nothing was downloaded** apart
from three 10 to 20 second smoke captures that were discarded. The machine-readable record is
`curation/source_candidates_2026-11-25.json`. Languages are provisional until checked from audio, and rights are
unknown unless a licence is named.

## Where the gap is

| Language | On-demand feeds already known | State |
| --- | --- | --- |
| Bikol | 3 podcasts, DZGB archive | Exhausted. 108.6 h segmented from RSS; nothing left to download |
| Hiligaynon | 8 podcasts, 9 video archives | Nearly exhausted (32 h pending); one show is 192 of 297 h |
| Ilocano | 4 feeds, TV Patrol Ilocos | 68 h pending |
| Cebuano | 10 podcasts, Balitang Bisdak | 379 h pending |
| Filipino | 9 podcasts | 2,146 h pending; needs variety, not volume |

## What the search found

1. **Live radio is the only large new source for Bikol, Hiligaynon and Ilocano.** 31 talk or news stations answered
   with audio on 2026-11-25 17:01 UTC (01:01 in the Philippines): 7 Bikol, 8 Hiligaynon, 5 Ilocano, 9 Cebuano and
   2 Filipino. They are now selectable in `curation/acquire_radio.py`, which also records the right provisional
   language per station (it used to label every station except Bombo Vigan as Hiligaynon).
2. **Podcast directories are close to dry outside Cebuano.** 86 keywords across the Apple directory and Spreaker
   returned 3,606 feeds; after removing known feeds and reading titles, the new candidates are:
   - Cebuano: Thru the Bible Cebuano (1,421 episodes, roughly 560 h estimated from file sizes), Balaan nga Bibliya
     (109.5 h read scripture), ten smaller Bisaya shows (about 300 h listed), and five church sermon feeds in Davao,
     Dumaguete and Cebu (about 900 h listed, Cebuano share unknown).
   - Hiligaynon: The Way Church Iloilo (223 h, Hiligaynon share unknown) and two small feeds.
   - Bikol: one 3.6 h scripture feed. Ilocano: nothing new.
3. **Open datasets add Filipino, not the regional languages.** WorldSpeech `tl_ph` (219 h of House proceedings,
   CC BY-NC 4.0, transcribed), VoxLingua107 (93 h Tagalog, 6 h Cebuano, untranscribed), FLEURS (Cebuano, Filipino,
   CC BY 4.0), and Global Recordings Network audio in `espnet/mms_ulab_v2` (1 to 10 h per language, CC BY-NC-SA).
4. **Larger Bikol material needs a person to ask.** Faith Comes By Hearing New Testaments (about 20 h per language;
   terms forbid offline download) and the unpublished Bikol Multilingual Corpus (more than 175 h of home speech).

Common Voice, Meta's Omnilingual ASR corpus and YODAS hold none of the five languages. Government sites refused
automated fetches and no DepEd lesson-audio library was found. Radyo Pilipinas regional stations and most Bombo Radyo
stations are listed but did not answer at night; they are recorded as unverified.

## Next steps

1. Retest the unverified streams between 05:00 and 21:00 Philippine time.
2. Run a 10 minute daytime capture per verified station, check language and talk share from the audio, and drop
   music-heavy stations.
3. Then run bounded captures on dwnd-01 (CPU and network only), one output root per provisional language:

   ```sh
   python3 -u -m curation.acquire_radio --station brigada-naga --seconds 7200 \
     --output curation/outputs/bikolano/radio --min-free-gib 200
   ```

   Network programmes repeat across stations of the same chain, so acoustic deduplication is needed before counting
   hours.
4. Sample 5 episodes of each podcast candidate for language before adding it to a `*_sources.json` file. Adding a feed
   there changes what `collect discover` picks up, including on the Mac ledgers.
