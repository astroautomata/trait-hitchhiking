#!/bin/bash -l
# Submit the check, the 12-run array and the analysis as one chain, then block until the
# analysis job ends (sbatch --wait; no polling), and report the final states once.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
cd "$ROOT"
mkdir -p "$ROOT/logs"
check=$(sbatch --parsable --output="$ROOT/logs/check-%j.log" tools/check_job.sh)
runs=$(sbatch --parsable --dependency=afterok:$check --kill-on-invalid-dep=yes \
       --output="$ROOT/logs/run-%A_%a.log" tools/runs_job.sh)
printf '{"check": "%s", "runs": "%s", "submitted": "%s"}\n' "$check" "$runs" "$(date -Is)" | tee "$ROOT/submission.json"
set +e
sbatch --wait --dependency=afterok:$runs --kill-on-invalid-dep=yes \
       --output="$ROOT/logs/analyze-%j.log" tools/analyze_job.sh
status=$?
set -e
echo "analysis sbatch --wait exit status: $status"
sacct -j "$check,$runs" -X --format=JobID%14,JobName%16,State,ExitCode,Elapsed,NodeList -n
exit $status
