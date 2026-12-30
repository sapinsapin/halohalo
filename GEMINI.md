# Working alongside other agents (Claude Code, Antigravity, people)

New here? Read [START_HERE.md](START_HERE.md) first: what exists, what to do next, and the rules.

Several agents run Chika curation jobs at the same time on **dwnd-01** (`ssh dwnd`, user `iotim`, workspace
`~/chika-curation`) and publish to **`sapinsapin/chika`** on Hugging Face. To avoid two agents using the GPU, writing
the same output directory or racing commits to the dataset, everyone uses one claim board on dwnd-01.

## Before you start anything long-running or shared

```sh
ssh dwnd 'cd ~/chika-curation && python3 agent_sync.py status'          # who holds what
ssh dwnd 'cd ~/chika-curation && python3 agent_sync.py log -n 30'        # what happened recently
```

Read the log as well as the claims: notes carry decisions (for example, Tim reserved the dwnd-01 GB10 for TTS/MOSS on
2026-11-21; Whisper runs there only in the one-hour slots the owner allowed on 2026-12-20, see HANDOFF.md). Then claim what you will use. `claim` fails (exit 1) if someone else holds it — pick other work or wait; never
work around a claim.

```sh
ssh dwnd 'cd ~/chika-curation && python3 agent_sync.py claim gpu:dwnd --agent antigravity --ttl 6 --note "what and where"'
```

| Resource | Claim it before you… |
| --- | --- |
| `gpu:dwnd` | run batch ASR, evaluations or anything else on the GB10 GPU |
| `hub:sapinsapin/chika` | upload, register a card config, or change settings on the dataset |
| `hub:sapinsapin/chika-drafts` | upload to the private draft dataset (only with `publish_private.py`, see START_HERE.md) |
| `data:<output-dir>` | create or write a directory under `curation/outputs/` |
| `lang:<code>` | select the next batch of a language's untranscribed audio (prevents two agents picking the same clips) |
| `job:<name>` | anything else long-running |

- Use `--agent antigravity`, `--agent claude`, or your own name. TTL is in hours; `renew` with the same arguments
  before it runs out if the job is still going. Expired claims are free for anyone.
- When done (or abandoned): `release <resource> --agent <you> --note "result, output dir, Hub revision"`.
- Record anything others should know: `note --agent <you> "…"` (published configs, failures, things not to replay).

## Code and status go through the repo (from 2026-11-28)

The branch `chika-curation-workflow` of `sapinsapin/halohalo` is the single source of code and written status. dwnd-01
runs code only from its checkout `~/chika-curation/repo` (same branch), never from hand-copied files. The older
`~/chika-curation/curation/*.py` copy is frozen; its `curation/outputs/` stays the data root for every job.

1. Edit on the Mac checkout, only in files you own (below). Commit only your own paths:
   `git add <paths> && git commit -m "…" -- <paths>`. Never `git add -A` or `git commit -a`: other sessions keep
   uncommitted work in the same tree. If `index.lock` exists, wait a few seconds and retry.
2. Push: `git push origin chika-curation-workflow`. If it is rejected, `git pull --rebase --autostash` and push again.
3. Pull on dwnd before running: `ssh dwnd 'cd ~/chika-curation/repo && git pull --ff-only && git rev-parse --short HEAD'`.
   It must print the commit you pushed. Put that hash in the claim note and in the job's output directory.
4. Run with absolute data paths, for example
   `cd ~/chika-curation/repo && python3 -m curation.acquire_radio … --output ~/chika-curation/curation/outputs/<dir>`.
5. Audio and manifests never go in git (`curation/outputs/` is ignored). Write progress to your status file and push it,
   and leave a board note at start, at each milestone and at the end.

| Owner | Files |
| --- | --- |
| Language agent `<lang>` | `curation/job_scripts/<date>/<lang>/`, `curation/status/<lang>.json`, `curation/<lang>_*_stations.json`, `curation/<language>_sources*.json` |
| Coordinator (main Claude session) | shared modules in `curation/*.py`, `curation/targets.json`, `AGENTS.md`, `HANDOFF.md` |

Need a change to a shared module? Put a new helper in your job-scripts folder, or ask the coordinator. Stations for
`acquire_radio` go in a per-language file passed with `--stations-file`, not in the module.

## House rules that still apply

- Outputs are immutable: write a **new** directory, never modify another agent's output or a published prefix.
- Every published row stays `draft` / `unassigned`; rights stay `unknown` unless there is evidence.
- Before publishing, check clip IDs and `audio_sha256` against every already-published config of that language.
- Never put tokens or keys in files, commands shown to users, or this board. Credentials live in
  `~/.config/hf/` on dwnd-01 and `~/gemini-key` on the Mac.
- Contributor uploads go to the private `sapinsapin/chika-contributions`, never to `sapinsapin/chika`.

Playbook: `docs/dataset_curation.md`. Release record: `docs/dataset_releases.md`.
