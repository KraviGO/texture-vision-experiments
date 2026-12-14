#!/bin/bash
# Serial GPU job queue for the frozen-feature bench: runs each line of sections/04_frozen/configs/fbench_jobs.txt once (in order), marks it in logs/fbench/jobs.done.
# Append lines any time; exits when nothing is left for 10 minutes. One instance (flock).
script_dir=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
cd "$script_dir/../../.." || exit 1
exec 8>/tmp/fbench_queue.lock; flock -n 8 || exit 0
mkdir -p logs/fbench
touch logs/fbench/jobs.done; idle=0
while true; do
  job=""
  while IFS= read -r line; do
    [ -z "$line" ] && continue; [[ "$line" == \#* ]] && continue
    grep -qxF "$line" logs/fbench/jobs.done || { job="$line"; break; }
  done < sections/04_frozen/configs/fbench_jobs.txt
  if [ -z "$job" ]; then idle=$((idle+1)); [ $idle -ge 10 ] && { echo "$(date +%T) QUEUE IDLE - exit" >> logs/fbench/queue.log; exit 0; }; sleep 60; continue; fi
  idle=0; echo "$(date +%T) START $job" >> logs/fbench/queue.log
  bash -c "$job" >> logs/fbench/queue_jobs.log 2>&1; rc=$?
  echo "$(date +%T) END rc=$rc $job" >> logs/fbench/queue.log
  if [ "$rc" -ne 0 ]; then
    echo "$(date +%T) QUEUE STOPPED: failed job remains pending" >> logs/fbench/queue.log
    exit "$rc"
  fi
  echo "$job" >> logs/fbench/jobs.done
done
