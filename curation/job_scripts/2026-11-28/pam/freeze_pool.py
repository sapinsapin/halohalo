"""Freeze a verified VAD manifest into an offline batch ASR input.jsonl, excluding hashes already in any remote-<lang>-asr-* root.

Copy of curation/outputs/mac-pending-2026-11-19/freeze_pool.py (2026-11-19, not in git) so dwnd runs it from the repo
checkout; only the import path changed (curation.schema now comes from ~/chika-curation/repo).
"""
import argparse, json, sys
from pathlib import Path

BASE = Path("/home/iotim/chika-curation")
OUT = BASE / "curation/outputs"
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from curation.schema import digest, validate

p = argparse.ArgumentParser()
p.add_argument("--lang", required=True)
p.add_argument("--pool", required=True, type=Path)
p.add_argument("--output", required=True, type=Path)
p.add_argument("--verify-hashes", action="store_true")
a = p.parse_args()

target = a.output.resolve()
if (target / "input.jsonl").exists() and (target / "selection.json").exists():
    print(f"{target.name}: already frozen")
    sys.exit(0)

excluded = set()
roots = sorted(OUT.glob(f"remote-{a.lang}-asr-*")) + [OUT / "batch-asr-bench-v2"]
for d in roots:
    if d.resolve() == target or not d.exists():
        continue
    for f in d.rglob("*.jsonl"):
        for line in f.open():
            if '"audio_sha256"' in line:
                try:
                    excluded.add(json.loads(line)["audio_sha256"])
                except (ValueError, KeyError):
                    pass

rows = [json.loads(l) for l in a.pool.open() if l.strip()]
seen_id, seen_sha = set(), set()
keep, long_ids, zero_ids, dup_existing, dup_internal = [], [], [], 0, 0
for r in rows:
    validate(r)
    sha = r["audio_sha256"]
    if sha in excluded:
        dup_existing += 1
        continue
    dur = float(r["duration"])
    if dur <= 0:
        zero_ids.append(r["id"])
        continue
    if dur > 30.0:
        long_ids.append(r["id"])
        continue
    if sha in seen_sha or r["id"] in seen_id:
        dup_internal += 1
        continue
    if a.verify_hashes:
        if digest(r["audio_path"]) != sha:
            raise ValueError("audio_sha256 mismatch for %s: %s" % (r["id"], r["audio_path"]))
    seen_sha.add(sha)
    seen_id.add(r["id"])
    keep.append(r)

target.mkdir(parents=True, exist_ok=True)
inp = target / "input.jsonl"
inp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep))
info = {
    "language": a.lang,
    "pool": str(a.pool.resolve()),
    "pool_sha256": digest(a.pool),
    "pool_rows": len(rows),
    "excluded_existing_hashes": len(excluded),
    "dup_existing_dropped": dup_existing,
    "dup_internal_dropped": dup_internal,
    "over_30s": len(long_ids),
    "zero_length": len(zero_ids),
    "selected_rows": len(keep),
    "selected_hours": round(sum(float(r["duration"]) for r in keep) / 3600, 3),
    "recordings": len({r["recording_id"] for r in keep}),
    "sources": sorted({r["source_id"] for r in keep}),
    "input_sha256": digest(inp),
}
(target / "selection.json").write_text(json.dumps(info, indent=2))
print(json.dumps(info, indent=2))
