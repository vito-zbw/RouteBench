#!/bin/bash
# Copy the small result files for one matrix run from scratch to RB_RESULTS in home,
# so they survive the scratch folder's expiry. Run inside a job (scratch is not
# mounted on the login node); 3_matrix.sbatch calls it at the end.
set -euo pipefail
source "${RB_REPO:-$(cd "$(dirname "$0")/.." && pwd -P)}/cluster/env.sh"
out="$RB_RESULTS/$RB_RUN_ID"
mkdir -p "$out"
copy() { [ -e "$1" ] && cp -r "$1" "$out/$2" && echo "copied $2"; return 0; }
copy "$RB_MATRIX/summary.json" summary.json
copy "$RB_MATRIX/scores.json" scores.json
copy "$RB_MATRIX/sweep/sweep.json" sweep.json
copy "$RB_MATRIX/router/results.json" router-results.json
copy "$RB_MATRIX/router/policy.json" router-policy.json
copy "$RB_EXTRACT/graph_build.json" graph_build.json
copy "$RB_PREPARED/data_manifest.json" data_manifest.json
# Extraction cost totals from every shard's call ledger (time and tokens only).
rb_python - "$RB_EXTRACT" > "$out/extraction_costs.json" <<'PY'
import glob, json, sqlite3, sys
totals = {"calls": 0, "failed": 0, "seconds": 0.0, "input_tokens": 0, "output_tokens": 0}
for path in glob.glob(f"{sys.argv[1]}/calls-*.sqlite"):
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        n, bad, ms, tin, tout = db.execute(
            "SELECT COUNT(*), SUM(status != 'ok'), SUM(elapsed_ms), SUM(input_tokens), SUM(output_tokens) FROM attempts"
        ).fetchone()
    totals["calls"] += n or 0; totals["failed"] += bad or 0; totals["seconds"] += (ms or 0) / 1000
    totals["input_tokens"] += tin or 0; totals["output_tokens"] += tout or 0
print(json.dumps(totals, indent=2))
PY
# Workload and break-even analysis (RQ3) from the files just copied; no model needed.
rb_python "$RB_REPO/scripts/workload_report.py" --results "$out" --router router-results.json > /dev/null && echo "copied workload/"
echo "results in $out"
