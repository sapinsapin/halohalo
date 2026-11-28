# Chika language status

One JSON file per language, owned as in `AGENTS.md`: `ceb`, `ilo`, `pam` by the language agents (`claude-ceb`,
`claude-ilo`, `claude-pam`); `hil`, `fil`, `bik` by the coordinator. Antigravity's Mac podcast queue is reported in
`HANDOFF.md` and `curation/outputs/antigravity-gemini-mac-pending-v1/chika_manifests/handoff_manifest.json`.

Each file gives hours (raw acquired, VAD-retained, transcribed; target 500 raw h per language from 2026-11-28), the
jobs running with their host, output, claim and a check command, and open questions. Data lives on dwnd-01 under
`~/chika-curation/curation/outputs/`; the board (`agent_sync.py`) holds the locks and the event log.

Constraint shared by every transcription job (measured 2026-11-28): the Gemini key is free tier. gemini-3.8-flash
allows 20 requests per model per day, gemini-pro-latest none, and gemini-3.5-flash-lite has a finite shared daily cap.
Workers stop on a quota 429 with a long retry delay instead of retrying.
