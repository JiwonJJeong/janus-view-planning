#!/bin/bash
# Submit a task list as a SLURM job array, one core per task.
# usage (on scu-login01, from ~/dreamfusion_planner):
#   bash cluster/submit.sh cluster/tasks/<batch>.jsonl [partition] [time]
set -e
TASKS=$1; PART=${2:-scu-cpu}; TIME=${3:-01:00:00}
N=$(wc -l < "$TASKS")
BATCH=$(basename "$TASKS" .jsonl)
mkdir -p logs
sbatch --parsable --job-name="df_$BATCH" --partition="$PART" --time="$TIME" \
  --cpus-per-task=1 --mem=4G --array=0-$((N - 1)) \
  --output="logs/${BATCH}_%a.out" --error="logs/${BATCH}_%a.err" \
  --wrap="export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; cd $PWD && env/bin/python cluster/task.py $TASKS \$SLURM_ARRAY_TASK_ID"
