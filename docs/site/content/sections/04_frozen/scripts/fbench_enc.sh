#!/bin/bash
# training-free encodings (RAE / covariance) for S3
script_dir=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
cd "$script_dir/../../.." || exit 1
RES=$1; shift
for bb in "$@"; do
  .venv-linux/bin/python -W ignore -m shared.lt.fbench extract --enc --bb $bb --res $RES --views c --ds DTD FMD KTH-TIPS2-b Leather MINC-2500 GTOS-Mobile >> logs/fbench/enc_$bb.log 2>&1 && echo "OK $bb" || echo "FAIL $bb"
done
echo "ALL DONE"
