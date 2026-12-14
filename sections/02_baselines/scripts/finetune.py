#!/usr/bin/env python3
"""Full fine-tuning of ImageNet-pretrained CNNs on the manifest, same folds as every other baseline.

Models: resnet18, mobilenet_v3_large, efficientnet_b0 (new linear head, everything trained).
Runs:  cv  - leave-one-fold-out over `fold` (Kylberg/KTH 4 folds, Leather 5); fixed - DTD official split1 train -> test.
Inputs: rgb for all datasets, gray_norm (colour removed, per-image z-score) for KTH, Leather, DTD.
Recipe (identical for all models, nothing tuned on test; the model after the LAST epoch is evaluated):
  AdamW (backbone lr 2e-4, head lr 2e-3, wd 1e-4), cosine schedule with 1 warm-up epoch, label smoothing 0.1, batch 64, fp32,
  augmentation = random flips + random 90-degree rotations + random crop of 60-100% area (aspect 3/4..4/3) resized to 224.
  NO photometric augmentation (brightness/contrast/colour untouched): this is the baseline for the robustness experiments.
Resumable: finished runs are stored in reports/baselines/finetune/runs.jsonl and skipped.
Outputs: reports/baselines/finetune/{runs.jsonl, predictions.csv, results_cv_folds.csv, results_fixed.csv}
         checkpoints/baseline_finetune/<model>__<dataset>__<variant>__fold<k>.pt  (final-epoch state_dict + meta; --no-save-weights to disable)
"""
import argparse, json, math, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "shared" / "src"))
import backbones as bb  # noqa: E402
import vision_common as vc  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "reports" / "baselines" / "finetune"
OUT.mkdir(parents=True, exist_ok=True)
WOUT = ROOT / "checkpoints" / "baseline_finetune"
DEV = vc.get_device()
BATCH, LR_BACKBONE, LR_HEAD, WD, SMOOTH = 64, 2e-4, 2e-3, 1e-4, 0.1
VARIANTS = {"Kylberg": ["rgb"], "KTH-TIPS2-b": ["rgb", "gray_norm"], "DTD": ["rgb", "gray_norm"], "Leather": ["rgb", "gray_norm"]}


def augment(x, g):
    """x: B x 3 x 224 x 224 float [0,1] on device. Random dihedral transform + random resized crop (area 0.6-1)."""
    B = x.shape[0]
    k = torch.randint(0, 4, (B,), generator=g, device="cpu").to(x.device)
    out = x.clone()
    for r in (1, 2, 3):
        idx = (k == r).nonzero().flatten()
        if len(idx):
            out[idx] = torch.rot90(x[idx], r, dims=(2, 3))
    fl = torch.rand(B, generator=g, device="cpu").to(x.device) < 0.5
    out = torch.where(fl.view(B, 1, 1, 1), out.flip(3), out)
    u = 0.6 + 0.4 * torch.rand(B, generator=g, device="cpu")
    r = torch.exp((torch.rand(B, generator=g, device="cpu") - 0.5) * 2 * math.log(4 / 3))
    w, h = torch.sqrt(u * r).clamp(max=1), torch.sqrt(u / r).clamp(max=1)
    cx, cy = (torch.rand(B, generator=g, device="cpu") * 2 - 1) * (1 - w), (torch.rand(B, generator=g, device="cpu") * 2 - 1) * (1 - h)
    theta = torch.zeros(B, 2, 3)
    theta[:, 0, 0], theta[:, 0, 2], theta[:, 1, 1], theta[:, 1, 2] = w, cx, h, cy
    grid = F.affine_grid(theta.to(x.device), out.shape, align_corners=False)
    return F.grid_sample(out, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def to_tensor(A, idx):
    return torch.from_numpy(np.ascontiguousarray(A[idx])).to(DEV).permute(0, 3, 1, 2).float() / 255


def run(model_name, A, y, tr, te, variant, n_classes, epochs, seed=0, save_path=None, meta=None):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    net = bb.finetune_model(model_name, n_classes).to(DEV)
    head = [p for n, p in net.named_parameters() if n.startswith(("fc.", "classifier."))]
    head_ids = {id(p) for p in head}
    body = [p for p in net.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW([dict(params=body, lr=LR_BACKBONE), dict(params=head, lr=LR_HEAD)], weight_decay=WD)
    steps_per_epoch = math.ceil(len(tr) / BATCH)
    total, warm = epochs * steps_per_epoch, steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    yt = torch.from_numpy(y).long()
    t0, losses = time.time(), []
    for ep in range(epochs):
        net.train()
        perm = tr[torch.randperm(len(tr), generator=g).numpy()]
        for i in range(0, len(perm), BATCH):
            b = np.sort(perm[i:i + BATCH])
            if len(b) < 2:
                continue
            x = vc.make_variant(augment(to_tensor(A, b), g), variant)
            loss = F.cross_entropy(net(x), yt[b].to(DEV), label_smoothing=SMOOTH)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            losses.append(loss.item())
        losses_ep = np.mean(losses[-steps_per_epoch:])
    net.eval()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = save_path.with_suffix(".tmp")
        torch.save(dict(state_dict={k: v.detach().cpu() for k, v in net.state_dict().items()}, meta=meta), tmp)
        tmp.replace(save_path)
    pred = []
    with torch.no_grad():
        for i in range(0, len(te), 128):
            pred.append(net(vc.make_variant(to_tensor(A, te[i:i + 128]), variant)).argmax(1).cpu().numpy())
    return np.concatenate(pred), time.time() - t0, float(losses_ep)


def main(models, epochs, datasets, limit, save_weights=True):
    m = pd.read_csv(ROOT / "splits" / "baseline_audit" / "manifest.csv")
    m = m[~m.exclude].reset_index(drop=True)
    done = set()
    runs_file = OUT / "runs.jsonl"
    if runs_file.exists():
        done = {(r["model"], r["dataset"], r["variant"], r["fold"]) for r in map(json.loads, runs_file.read_text().splitlines())}
    for ds, d in m.groupby("dataset"):
        if datasets and ds not in datasets:
            continue
        A = vc.get_images(ds, d.path.values)
        y = d.label_id.values
        K = int(y.max()) + 1
        folds = [-1] if ds == "DTD" else sorted(d.fold.unique())
        for model in models:
            for v in VARIANTS[ds]:
                for k in folds:
                    if (model, ds, v, int(k)) in done:
                        continue
                    if ds == "DTD":
                        tr, te = np.flatnonzero((d.split == "train").values), np.flatnonzero((d.split == "test").values)
                    else:
                        tr, te = np.flatnonzero((d.fold != k).values), np.flatnonzero((d.fold == k).values)
                    if limit:
                        tr, te = tr[::limit], te[::limit]
                    wfile = WOUT / f"{model}__{ds}__{v}__fold{int(k)}.pt"
                    meta = dict(model=model, dataset=ds, variant=v, fold=int(k), epochs=epochs, n_classes=K, lr_backbone=LR_BACKBONE, lr_head=LR_HEAD)
                    pred, sec, loss = run(model, A, y, tr, te, v, K, epochs, save_path=wfile if (save_weights and not limit) else None, meta=meta)
                    acc = accuracy_score(y[te], pred)
                    rec = dict(model=model, dataset=ds, variant=v, fold=int(k), epochs=epochs, n_train=len(tr), n_test=len(te), acc=acc,
                               bal_acc=balanced_accuracy_score(y[te], pred), macro_f1=f1_score(y[te], pred, average="macro"), seconds=sec, final_train_loss=loss)
                    if not limit:
                        with open(runs_file, "a") as f:
                            f.write(json.dumps(rec) + "\n")
                        pd.DataFrame(dict(dataset=ds, model=model, variant=v, protocol="fixed" if ds == "DTD" else "cv", fold=int(k),
                                          path=d.path.values[te], y=y[te], pred=pred)).to_csv(OUT / "predictions.csv", mode="a", header=not (OUT / "predictions.csv").exists(), index=False)
                    print(f"{model:20s} {ds:12s} {v:9s} fold {k:2d}  acc {acc:.3f}  loss {loss:.3f}  {sec:5.0f}s", flush=True)
    if runs_file.exists():
        R = pd.DataFrame(map(json.loads, runs_file.read_text().splitlines()))
        R[R.dataset != "DTD"].to_csv(OUT / "results_cv_folds.csv", index=False)
        R[R.dataset == "DTD"].to_csv(OUT / "results_fixed.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["resnet18", "mobilenet_v3_large", "efficientnet_b0"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--no-save-weights", action="store_true", help="do not store the fine-tuned state_dict of every run")
    ap.add_argument("--limit", type=int, default=0, help="debug: use every n-th image, nothing is saved")
    a = ap.parse_args()
    main(a.models, a.epochs, a.datasets, a.limit, save_weights=not a.no_save_weights)
