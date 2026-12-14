#!/usr/bin/env python3
"""One entry point for the whole pipeline (works on a new machine: CUDA PC, Apple silicon or CPU).

  python sections/02_baselines/scripts/run_pipeline.py --list                       # steps and whether their outputs already exist
  python sections/02_baselines/scripts/run_pipeline.py --check                      # prerequisites only (data, weights, device, packages)
  python sections/02_baselines/scripts/run_pipeline.py                              # every step whose outputs are missing (finished steps are skipped)
  python sections/02_baselines/scripts/run_pipeline.py --only finetune compare report   # e.g. the remaining part on a PC
  python sections/02_baselines/scripts/run_pipeline.py --force --only frozen        # recompute a step even if its outputs exist

Steps (in order): manifest, leakage, hand, frozen, finetune, speed, compare, report, eda, verify (`eda` runs only with --only eda).
`finetune` is resumable: finished runs (reports/baselines/finetune/runs.jsonl) are skipped, so an interrupted run just continues.
For a fresh GPU run, run run_finetune_gpu.sh from this directory. It archives the previous report and weight directories first.
"""
import argparse, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PY = sys.executable
def S(path, *args):
    return [PY, str(ROOT / path), *args]
FT_MODELS, FT_EPOCHS = ["resnet18", "mobilenet_v3_large"], "5"


def steps(a):
    return {
        "manifest": (S("sections/01_data/scripts/build_manifest.py"), [ROOT / "splits" / "baseline_audit" / "manifest.csv"]),
        "leakage": (S("sections/01_data/scripts/leakage_check.py"), [ROOT / "splits" / "baseline_audit" / "near_dup.csv"]),
        "hand": (S("sections/02_baselines/scripts/baseline_texture.py"), [ROOT / "reports" / "baselines" / "handcrafted" / "predictions.csv"]),
        "frozen": (S("sections/02_baselines/scripts/frozen_probe.py"), [ROOT / "reports" / "baselines" / "frozen_probe" / "predictions.csv"]),
        "finetune": (S("sections/02_baselines/scripts/finetune.py", "--models", *a.models, "--epochs", a.epochs), None),   # resumable: always run, skips finished runs
        "speed": (S("sections/02_baselines/scripts/benchmark_speed.py"), [ROOT / "reports" / "baselines" / "comparison" / "speed.csv"]),
        "compare": (S("sections/02_baselines/scripts/model_comparison.py"), None),
        "report": (S("sections/02_baselines/scripts/make_baseline_report.py"), None),
        "eda": (S("sections/01_data/scripts/conditions_eda.py"), [ROOT / "reports" / "data_audit" / "conditions" / "split_inflation.csv"]),
        "verify": (S("sections/02_baselines/scripts/verify_project.py"), None),
    }


def prerequisites():
    ok = True
    print("python", sys.version.split()[0])
    try:
        import torch
        sys.path.insert(0, str(ROOT / "shared" / "src"))
        import vision_common as vc
        dev = vc.get_device()
        name = torch.cuda.get_device_name(0) if dev == "cuda" else dev
        print("torch", torch.__version__, "| device:", name)
    except Exception as e:  # noqa: BLE001
        print("torch/timm import failed:", e); ok = False
    for d in ("archive", "KTH-TIPS2-b", "dtd/dtd", "leather"):
        n = len(list((ROOT / "data" / d).rglob("*.*"))) if (ROOT / "data" / d).exists() else 0
        print(f"data/{d:14s} {n:6d} files", "" if n else " <-- MISSING"); ok &= n > 0
    print("splits/baseline_audit/manifest.csv", "ok" if (ROOT / "splits" / "baseline_audit" / "manifest.csv").exists() else "MISSING (run the `manifest` step)")
    r = subprocess.run(S("shared/tools/download_weights.py", "--check"), capture_output=True, text=True)
    print(r.stdout.strip()); ok &= r.returncode == 0
    if r.returncode:
        print("-> python shared/tools/download_weights.py")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true"); ap.add_argument("--check", action="store_true")
    ap.add_argument("--only", nargs="+"); ap.add_argument("--skip", nargs="+", default=[]); ap.add_argument("--force", action="store_true")
    ap.add_argument("--models", nargs="+", default=FT_MODELS, help="models to fine-tune")
    ap.add_argument("--epochs", default=FT_EPOCHS)
    a = ap.parse_args()
    st = steps(a)
    if a.list:
        for n, (cmd, outs) in st.items():
            state = "always runs" if outs is None else ("done" if all(o.exists() for o in outs) else "missing")
            print(f"{n:10s} {state:12s} {' '.join(Path(c).name for c in cmd[1:3])}")
        sys.exit(0)
    ok = prerequisites()
    if a.check:
        sys.exit(0 if ok else 1)
    if not ok:
        sys.exit("prerequisites are not satisfied (see above)")
    default = ["manifest", "leakage", "hand", "frozen", "finetune", "speed", "compare", "report", "verify"]   # `eda` only on request
    for n, (cmd, outs) in st.items():
        if (a.only and n not in a.only) or (not a.only and n not in default) or n in a.skip:
            continue
        if not a.only and not a.force and outs is not None and all(o.exists() for o in outs):
            print(f"[skip] {n}: outputs exist"); continue
        print(f"\n=== {n}: {' '.join(Path(c).name if i < 2 else c for i, c in enumerate(cmd[1:], 1))}", flush=True)
        if subprocess.run(cmd, cwd=ROOT).returncode:
            sys.exit(f"step '{n}' failed")
    print("\npipeline finished")
