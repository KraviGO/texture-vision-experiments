#!/bin/bash
# Evaluate every backbone whose 224/c features exist, as soon as they appear (S1). Stops after ALL DONE in the extraction log and one last pass.
script_dir=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
cd "$script_dir/../../.." || exit 1
while true; do
  fin=$(grep -c "ALL DONE" logs/fbench/s1_extract.log)
  for d in artifacts/features/frozen_backbones/*/; do
    bb=$(basename $d); [ -f artifacts/features/frozen_backbones/$bb/GTOS-Mobile_224_c.npz ] || continue
    .venv-linux/bin/python -W ignore -m shared.lt.fbench eval --bb $bb --res 224 --views c --clfs lda,knn >> logs/fbench/eval_s1.log 2>&1
  done
  [ "$fin" -ge 1 ] && break
  sleep 60
done
echo "EVAL DONE" >> logs/fbench/eval_s1.log
