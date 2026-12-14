#!/bin/bash
# Resumable GPU job queue. Reads sections/03_training/configs/queue.txt every cycle (append lines any time):
#   sweep <module>            -> python -m shared.lt.sweep <module> until nothing is left to run
#   cmd <output-file> <command...> -> run the command unless <output-file> exists
# Waits while CUDA is unavailable, keeps retrying after crashes. Single instance (flock).
script_dir=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
cd "$script_dir/../../.." || exit 1
exec 9>/tmp/texture_queue.lock; flock -n 9 || exit 0
PY=.venv-linux/bin/python; LOG=logs/queue.log
mkdir -p logs
cuda_ok() { $PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; }
while true; do
  ran=0
  while read -r kind a b rest; do
    [ -z "$kind" ] && continue
    case "$kind" in
      sweep) n=$($PY -m shared.lt.sweep --count "$a" 2>/dev/null | tail -1)
             if [ "${n:-0}" -gt 0 ]; then
               until cuda_ok; do echo "$(date) waiting for CUDA" >> $LOG; sleep 60; done
               echo "$(date) sweep $a ($n to run)" >> $LOG; $PY -m shared.lt.sweep "$a" >> logs/${a}.log 2>&1; ran=1; break
             fi ;;
      cmd)   if [ ! -f "$a" ]; then
               until cuda_ok; do echo "$(date) waiting for CUDA" >> $LOG; sleep 60; done
               echo "$(date) cmd $a" >> $LOG; eval "$b $rest" >> logs/queue_cmd.log 2>&1; ran=1; break
             fi ;;
    esac
  done < sections/03_training/configs/queue.txt
  [ $ran -eq 0 ] && sleep 120
done
