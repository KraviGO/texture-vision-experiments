#!/bin/bash
# usage: sections/04_frozen/scripts/fbench_extract.sh "<res list>" "<views>" bb1 bb2 ...   (one python process per backbone: a failing model does not stop the rest)
script_dir=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
cd "$script_dir/../../.." || exit 1
RES=$1; VIEWS=$2; shift 2
for bb in "$@"; do
  .venv-linux/bin/python -W ignore -m shared.lt.fbench extract --bb $bb --res $RES --views $VIEWS --ds DTD FMD KTH-TIPS2-b Leather MINC-2500 GTOS-Mobile >> logs/fbench/extract_$bb.log 2>&1 \
    && echo "OK $bb $RES $VIEWS" || echo "FAIL $bb $RES $VIEWS (logs/fbench/extract_$bb.log)"
done
echo "ALL DONE"
