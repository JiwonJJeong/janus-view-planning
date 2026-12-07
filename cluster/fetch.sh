#!/bin/bash
# Run on the laptop: merge a finished batch into results/<batch>.jsonl.
# usage: bash cluster/fetch.sh <batch>
set -e
B=$1
cd "$(dirname "$0")/.."
rsync -az "scu:dreamfusion_planner/results/$B/" "results/$B/"
for f in results/$B/task_*.json; do cat "$f"; echo; done > results/$B.jsonl
echo "$(wc -l < results/$B.jsonl) runs -> results/$B.jsonl"
