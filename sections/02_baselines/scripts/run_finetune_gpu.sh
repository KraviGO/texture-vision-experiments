#!/usr/bin/env bash
# Fine-tune everything on the CUDA PC, save every checkpoint, and rebuild reports.
#   bash sections/02_baselines/scripts/run_finetune_gpu.sh            # from scratch (recommended: one device, weights for every run); previous reports and weights are backed up
#   bash sections/02_baselines/scripts/run_finetune_gpu.sh --resume   # only the missing runs (finished Mac runs have NO weights and stay without them)
# Env: MODELS="resnet18 mobilenet_v3_large efficientnet_b0"  EPOCHS=5 (the value used for all finished runs)  PY=python
set -euo pipefail
script_dir=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
cd "$script_dir/../../.." || exit 1
PY=${PY:-python}; MODELS=${MODELS:-"resnet18 mobilenet_v3_large efficientnet_b0"}; EPOCHS=${EPOCHS:-5}

$PY - <<'PYEOF'
import sys, torch
if not torch.cuda.is_available():
    sys.exit("CUDA is not available in this python (%s, torch %s). Use the venv with a CUDA build of torch." % (sys.executable, torch.__version__))
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)
PYEOF
$PY sections/02_baselines/scripts/run_pipeline.py --check

if [[ "${1:-}" != "--resume" ]]; then
  mkdir -p backups
  backup=$(mktemp -d backups/before_finetune_XXXXXXXX)
  if [[ -d reports/baselines/finetune ]]; then mv reports/baselines/finetune "$backup/reports"; fi
  if [[ -d checkpoints/baseline_finetune ]]; then mv checkpoints/baseline_finetune "$backup/baseline_finetune"; fi
  echo "Previous fine-tuning files saved to $backup"
fi

# resumable: finished runs (reports/baselines/finetune/runs.jsonl) are skipped; log is kept
mkdir -p reports/baselines/finetune
$PY -u sections/02_baselines/scripts/finetune.py --models $MODELS --epochs "$EPOCHS" 2>&1 | tee -a reports/baselines/finetune/train_gpu.log

$PY sections/02_baselines/scripts/run_pipeline.py --only compare report --models $MODELS --epochs "$EPOCHS" || echo "WARNING: compare/report failed (see above); training itself is done"
$PY sections/02_baselines/scripts/run_pipeline.py --only verify --models $MODELS || echo "WARNING: verify reported problems (see reports/baselines/VERIFICATION.md)"
$PY sections/02_baselines/scripts/collect_finetuned.py --models $MODELS
echo; echo "DONE. Reports in reports/baselines/finetune and weights in checkpoints/baseline_finetune"
