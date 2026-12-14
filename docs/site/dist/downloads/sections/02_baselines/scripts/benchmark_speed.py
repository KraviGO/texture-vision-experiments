#!/usr/bin/env python3
"""Speed benchmark on this machine (device chosen by vision_common.get_device): inference throughput of every backbone and training throughput of the fine-tuned CNNs,
and the resulting estimate of the total fine-tuning time for the chosen plan.
Outputs: reports/baselines/comparison/speed.csv (+ printed estimate). Run when the GPU is otherwise idle."""
import sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "shared" / "src"))
import backbones as bb  # noqa: E402
import finetune as ft  # noqa: E402
import vision_common as vc  # noqa: E402

warnings.filterwarnings("ignore")
DEV = ft.DEV
OUT = ROOT / "reports" / "baselines" / "comparison"
OUT.mkdir(parents=True, exist_ok=True)
FT_MODELS = ["resnet18", "mobilenet_v3_large"]
EPOCHS = 5


def sync():
    vc.sync(DEV)


def main():
    x = torch.rand(64, 3, 224, 224, device=DEV)
    rows = []
    for name in bb.ALL:
        net = bb.load(name).to(DEV)
        f = bb.feature_fn(name, net)
        with torch.no_grad():
            f(x[:8]); sync(); t = time.time()
            for _ in range(3):
                f(x)
            sync()
        row = dict(backbone=name, params_M=round(bb.n_params(net), 1), inference_img_per_s=round(64 * 3 / (time.time() - t), 0))
        if name in ("resnet18", "mobilenet_v3_large", "efficientnet_b0"):
            m = bb.finetune_model(name, 10).to(DEV).train()
            opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
            g = torch.Generator().manual_seed(0)
            y = torch.randint(0, 10, (64,), device=DEV)
            for i in range(14):                                    # 4 warm-up + 10 timed steps incl. augmentation
                if i == 4:
                    sync(); t = time.time()
                loss = F.cross_entropy(m(ft.augment(x, g)), y, label_smoothing=0.1)
                opt.zero_grad(); loss.backward(); opt.step()
            sync()
            row["train_img_per_s"] = round(64 * 10 / (time.time() - t), 0)
            del m, opt
        rows.append(row)
        print(row, flush=True)
        del net
        vc.empty_cache(DEV)
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "speed.csv", index=False)
    # estimate for the plan: runs per model = rgb (Kylberg 4, KTH 4, Leather 5 folds, DTD 1) + gray_norm (KTH 4, Leather 5, DTD 1)
    m = pd.read_csv(ROOT / "splits" / "baseline_audit" / "manifest.csv"); m = m[~m.exclude]
    imgs = 0
    for ds, d in m.groupby("dataset"):
        variants = 1 if ds == "Kylberg" else 2
        if ds == "DTD":
            imgs += variants * (d.split == "train").sum()
        else:
            imgs += variants * sum((d.fold != k).sum() for k in d.fold.unique())
    imgs *= EPOCHS
    print(f"\ntraining image-passes per model for the plan ({EPOCHS} epochs): {imgs:,}")
    tot = 0
    for name in FT_MODELS:
        s = S[S.backbone == name].train_img_per_s.iloc[0]
        print(f"  {name:20s} {s:5.0f} img/s -> {imgs / s / 60:5.0f} min")
        tot += imgs / s
    print(f"  total ≈ {tot / 3600:.1f} h (plus evaluation, a few % more)")


if __name__ == "__main__":
    main()
