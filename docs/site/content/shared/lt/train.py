"""One experiment = one (dataset, protocol, backbone, head, mode, hyper-parameters, seed) run on the GPU-resident augmentation pipeline.

modes: frozen (backbone fixed, head trained) | ft (everything, backbone lr = lr_bb) | lpft (frozen for `lp_epochs`, then ft) | lora (ViT: LoRA + head).
Writes one JSON line to runs/<exp>/metrics.jsonl and predictions to runs/<exp>/predictions/<tag>.npz. val is used for model selection; test is stored but only read by final reports.
"""
import argparse, json, math, queue, threading, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import data as D
from . import models as M
from . import robust as R
from .checkpoints import E4, T1, checkpoint_path
from .run_paths import predictions_dir, run_log

ROOT = Path(__file__).resolve().parents[2]
DEV = "cuda" if torch.cuda.is_available() else "cpu"   # cpu only so that the module can be imported (e.g. by sweep --count) while the GPU is down
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)


# ---------------------------------------------------------------------------- data
class Loader:
    """Background-thread batcher over a uint8 memmap; yields (uint8 B x H x W x 3 cuda, labels cuda)."""

    def __init__(self, mm, y, idx, bs, shuffle, seed=0, drop_last=False, max_batches=0):
        self.mm, self.y, self.idx, self.bs, self.shuffle, self.drop_last, self.max_batches = mm, y, np.asarray(idx), bs, shuffle, drop_last, max_batches
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        n = len(self.idx) // self.bs if self.drop_last else math.ceil(len(self.idx) / self.bs)
        return min(n, self.max_batches) if self.max_batches else n

    def __iter__(self):
        order = self.rng.permutation(self.idx) if self.shuffle else self.idx
        n = len(self)
        q = queue.Queue(maxsize=4)

        def work():
            for b in range(n):
                ii = np.sort(order[b * self.bs:(b + 1) * self.bs])
                q.put((torch.from_numpy(np.ascontiguousarray(self.mm[ii])).pin_memory(), torch.from_numpy(self.y[ii])))
            q.put(None)
        threading.Thread(target=work, daemon=True).start()
        while (it := q.get()) is not None:
            yield it[0].to(DEV, non_blocking=True), it[1].to(DEV, non_blocking=True)


def to_input(x, variant="rgb"):
    """uint8 B x H x W x 3 (cuda) -> normalised float B x 3 x H x W."""
    return norm_input(x.permute(0, 3, 1, 2).float() / 255, variant)


def norm_input(x, variant="rgb"):
    if variant == "gray_norm":
        lum = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        return ((lum - lum.mean((2, 3), keepdim=True)) / (lum.std((2, 3), keepdim=True) + 1e-6)).repeat(1, 3, 1, 1)
    return (x - MEAN) / STD


def augment(x, g, crop=224, scale=(1.0, 1.0), photo=False, rot=True, degrade=False):
    """x: uint8 B x 256 x 256 x 3 -> float B x 3 x crop x crop in [0,1].
    geometry = one affine resample: random location of a window of side c in [scale[0], scale[1]] * 256 (fixed 224 by default -> no resampling),
    random flip, random rot90 (rot) ; photo = brightness/contrast/saturation/gamma jitter + random grayscale ; degrade = random blur / downscale / noise (robust.degrade)."""
    B, H = x.shape[0], x.shape[1]
    x = x.permute(0, 3, 1, 2).float() / 255
    u = lambda *s: torch.rand(*s, generator=g, device="cpu")
    c = torch.full((B,), crop / H) if scale == (1.0, 1.0) else scale[0] + (scale[1] - scale[0]) * u(B)
    cx, cy = (u(B) * 2 - 1) * (1 - c), (u(B) * 2 - 1) * (1 - c)
    if scale == (1.0, 1.0):   # integer pixel offsets -> pure crop
        off = (torch.randint(0, H - crop + 1, (B,), generator=g), torch.randint(0, H - crop + 1, (B,), generator=g))
        cx, cy = (off[0] + crop / 2) / (H / 2) - 1, (off[1] + crop / 2) / (H / 2) - 1
    th = torch.zeros(B, 2, 3)
    k = torch.randint(0, 4, (B,), generator=g) if rot else torch.zeros(B, dtype=torch.long)
    fl = (u(B) < 0.5).float() * 2 - 1
    ang = k.float() * math.pi / 2
    th[:, 0, 0], th[:, 0, 1] = torch.cos(ang) * c * fl, -torch.sin(ang) * c
    th[:, 1, 0], th[:, 1, 1] = torch.sin(ang) * c * fl, torch.cos(ang) * c
    th[:, 0, 2], th[:, 1, 2] = cx, cy
    grid = F.affine_grid(th.to(DEV), (B, 3, crop, crop), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    if photo:
        r = lambda lo, hi: (lo + (hi - lo) * u(B, 1, 1, 1)).to(DEV)
        lum = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
        x = x * r(0.6, 1.4)                                            # brightness
        m = x.mean((1, 2, 3), keepdim=True); x = (x - m) * r(0.6, 1.4) + m   # contrast
        s = r(0.5, 1.5); x = (x - lum) * s + lum                       # saturation
        x = x.clamp(0, 1) ** r(0.7, 1.4)                               # gamma
        gray = (u(B, 1, 1, 1) < 0.2).to(DEV)
        x = torch.where(gray, (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]).expand_as(x), x)
    if degrade: x = R.degrade(x.clamp(0, 1), u)
    return x.clamp(0, 1)


def center(x, crop=224):
    o = (x.shape[1] - crop) // 2
    return x[:, o:o + crop, o:o + crop]


# ---------------------------------------------------------------------------- metrics
def metrics(y, p, K):
    cm = np.bincount(y * K + p, minlength=K * K).reshape(K, K)
    tp = np.diag(cm); sup = cm.sum(1); pr = cm.sum(0)
    rec = np.divide(tp, sup, out=np.zeros(K), where=sup > 0); f1 = np.divide(2 * tp, sup + pr, out=np.zeros(K), where=(sup + pr) > 0)
    m = sup > 0
    return dict(acc=float(tp.sum() / max(1, cm.sum())), bal_acc=float(rec[m].mean()), macro_f1=float(f1[m].mean()))


@torch.no_grad()
def predict(net, mm, y, idx, variant, bs=128, crop=224, full=False, tta=False, corrupt=None):
    net.eval(); out = []
    for xb, _ in Loader(mm, y, idx, bs, False):
        x = xb if full else center(xb, crop)
        xf = x.permute(0, 3, 1, 2).float() / 255
        if corrupt:
            xf = R.corrupt(xf, corrupt) if corrupt in R.CORRUPTIONS else R.corrupt_extra(xf, corrupt)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            zs = [z.float() for z in net(norm_input(xf, variant).contiguous(memory_format=torch.channels_last))]
            if tta:
                zs = [z.softmax(1) + z2.float().softmax(1) for z, z2 in zip(zs, net(norm_input(xf.flip(3), variant).contiguous(memory_format=torch.channels_last)))]
        out.append([z.cpu() for z in zs])
    return [torch.cat([o[h] for o in out]).numpy() for h in range(len(out[0]))]   # one logits array per head


# ---------------------------------------------------------------------------- run
def run(a):
    t0 = time.time()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    items, P = D.load(a.dataset)
    pr = P[a.protocol]; y = items.label.values.astype(np.int64); K = int(y.max()) + 1
    mm = D.images(a.dataset)
    tr, va, te = pr["train"], pr["val"], pr["test"]
    if a.train_frac < 1:   # subsample train (tuning on big datasets), stratified by random
        r = np.random.default_rng(123); tr = np.sort(r.choice(tr, int(len(tr) * a.train_frac), replace=False))
    heads = a.head.split(",")
    net = M.Net(a.backbone, heads, K, cov_d=a.cov_d, drop=a.drop).to(DEV).to(memory_format=torch.channels_last)
    bb, head = net.bb, net.heads
    if a.init:   # domain-pre-trained backbone (shared.lt.pretrain); optionally also the projections of the covariance head
        ck = torch.load(checkpoint_path(E4, f"{a.init}.pt"), map_location=DEV)
        print("init:", bb.load_state_dict(ck["bb"], strict=True))
        if a.init_proj:
            for h in head:   # load only into heads whose projections have the pre-trained shapes (compare shapes, not a.cov_d: a head spec may set its own d)
                if not hasattr(h, "proj"): continue
                sd = h.proj.state_dict()
                if all(k in ck["proj"] and ck["proj"][k].shape == v.shape for k, v in sd.items()): print("init_proj:", h.proj.load_state_dict(ck["proj"]))
                else: print(f"init_proj: SKIPPED for {type(h).__name__} (projection shapes differ from the pre-trained d={ck['args']['d']})")
    if a.mode == "lora":
        M.add_lora(bb, r=a.lora_r, last=a.lora_last); net.to(DEV)
    # parameter groups
    def set_phase(phase):
        for n, p in bb.named_parameters():
            p.requires_grad = (phase == "ft") or (phase == "lora" and n.endswith((".A", ".B")))
        groups = [dict(params=list(head.parameters()), lr=a.lr, weight_decay=a.wd_head)]
        bp = [p for p in bb.parameters() if p.requires_grad]
        if bp and a.llrd and phase == "ft" and bb.fam == "cnn":   # layer-wise lr decay: stem = depth 0, blocks.i = depth i+1; lr = lr_bb * llrd^(top - depth)
            dep = lambda n: 0 if ".blocks." not in n else int(n.split(".blocks.")[1].split(".")[0]) + 1
            top = max(dep(n) for n, _ in bb.named_parameters())
            for d_ in range(top + 1):
                ps = [p for n, p in bb.named_parameters() if p.requires_grad and dep(n) == d_]
                if ps: groups.append(dict(params=ps, lr=a.lr_bb * a.llrd ** (top - d_), weight_decay=a.wd))
        elif bp:
            groups.append(dict(params=bp, lr=a.lr_bb if phase == "ft" else a.lr_lora, weight_decay=a.wd))
        return groups
    plan = []   # (phase, epochs)
    if a.mode == "frozen": plan = [("frozen", a.epochs)]
    elif a.mode == "ft": plan = [("ft", a.epochs)]
    elif a.mode == "lpft": plan = [("frozen", a.lp_epochs), ("ft", a.epochs - a.lp_epochs)]
    elif a.mode == "lora": plan = [("lora", a.epochs)]
    hist = []; ep_total = 0
    nb = len(Loader(mm, y, tr, a.bs, True, drop_last=True, max_batches=a.max_batches))
    g = torch.Generator().manual_seed(a.seed)
    best = None
    for phase, n_ep in plan:
        groups = set_phase(phase)
        base_lrs = [gr["lr"] for gr in groups]
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.999))
        total, warm = n_ep * nb, max(1, int(0.05 * n_ep * nb))
        step = 0
        for ep in range(n_ep):
            net.train()
            if phase == "frozen":   # untrained backbone stays in eval mode
                bb.eval()
            elif a.freeze_bn:
                for m_ in bb.modules():
                    if isinstance(m_, torch.nn.modules.batchnorm._BatchNorm): m_.eval()
            tl = 0.0
            for xb, yb in Loader(mm, y, tr, a.bs, True, seed=a.seed * 1000 + ep_total, drop_last=True, max_batches=a.max_batches):
                f = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
                for gr, bl in zip(opt.param_groups, base_lrs): gr["lr"] = bl * f
                x = augment(xb, g, 224, a.scale, a.photo, a.rot, a.degrade).to(DEV)
                x = to_input((x * 255).round().byte().permute(0, 2, 3, 1), a.variant) if a.variant != "rgb" else (x - MEAN) / STD
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    if phase in ("frozen",):
                        with torch.no_grad():
                            maps, cls = bb(x.contiguous(memory_format=torch.channels_last))
                        zs = [h(maps, cls) for h in head]
                    else:
                        zs = net(x.contiguous(memory_format=torch.channels_last))
                loss = sum(F.cross_entropy(z.float(), yb, label_smoothing=a.smooth) for z in zs)
                opt.zero_grad(set_to_none=True); loss.backward()
                if a.clip: torch.nn.utils.clip_grad_norm_([p for gr in opt.param_groups for p in gr["params"]], a.clip)
                opt.step(); step += 1; tl += loss.item()
            ep_total += 1
            rec = dict(epoch=ep_total, loss=tl / max(1, nb))
            if len(va) and (ep_total % a.eval_every == 0 or ep == n_ep - 1):
                for h, pv in zip(heads, predict(net, mm, y, va, a.variant)): rec[f"val_acc_{h}" if len(heads) > 1 else "val_acc"] = metrics(y[va], pv.argmax(1), K)["acc"]
            hist.append(rec)
            if a.verbose: print(rec, flush=True)
    bb_train = sum(p.numel() for p in bb.parameters() if p.requires_grad) / 1e6
    outs = [dict(tag=a.tag.format(head=h), dataset=a.dataset, protocol=a.protocol, backbone=a.backbone, head=h, mode=a.mode, seed=a.seed, args=dict(vars(a), head=h),
                 params_m=M.n_params(bb) + M.n_params(head[i]), trainable_m=M.n_params(head[i]) + (M.n_params(bb) if a.mode == "ft" else bb_train),
                 hist=[{k.replace(f"_{h}", ""): v for k, v in r.items() if not k.startswith("val_acc_") or k == f"val_acc_{h}"} for r in hist], secs=time.time() - t0)
            for i, h in enumerate(heads)]
    preds = [dict() for _ in heads]
    for part, idx in [(k, v) for k, v in pr.items() if k != "train"]:
        if len(idx):
            for i, z in enumerate(predict(net, mm, y, idx, a.variant, tta=a.tta)):
                preds[i][part] = z.argmax(1); preds[i][part + "_idx"] = idx
                for k, v in metrics(y[idx], preds[i][part], K).items(): outs[i][f"{part}_{k}"] = v
    if a.robust:   # R4: accuracy of the final model on a held-out part (val by default: test stays sealed) under perturbations; "clean" = same part, no perturbation
        assert len(heads) == 1
        te_ = pr[a.robust_on]
        outs[0]["rob"] = {n: metrics(y[te_], predict(net, mm, y, te_, a.variant, corrupt=n)[0].argmax(1), K)["acc"] for n in R.CORRUPTIONS}
        if a.robust_extra: outs[0]["rob_extra"] = {n: metrics(y[te_], predict(net, mm, y, te_, a.variant, corrupt=n)[0].argmax(1), K)["acc"] for n in R.EXTRA}
        outs[0]["rob_clean"] = metrics(y[te_], predict(net, mm, y, te_, a.variant)[0].argmax(1), K)["acc"]
        if a.dataset == "KTH-TIPS2-b" and a.protocol[0] == "f":   # R6: transfer to the original KTH-TIPS on the 6 shared classes
            outs[0]["xdomain_acc"] = xdomain(net, items, a.variant)
    if a.save_bb:   # T1 (docs/reference/research-log.md section 14): tuned backbone -> frozen bench (ridge on its features); LoRA is merged into the base weights
        for blk in getattr(bb.net, "blocks", []):
            for nm in ("qkv", "proj"):
                l = getattr(blk.attn, nm)
                if isinstance(l, M.LoRALinear):
                    with torch.no_grad(): l.base.weight += (l.B @ l.A) * l.scale
                    setattr(blk.attn, nm, l.base)
        T1.mkdir(parents=True, exist_ok=True)
        torch.save(bb.net.state_dict(), T1 / f"T{a.tag}_s0.pt")
        metadata = dict(base_bb=a.backbone, tag=a.tag, args=vars(a))
        (T1 / f"T{a.tag}.json").write_text(json.dumps(metadata))
    prediction_folder = predictions_dir(a.exp)
    prediction_folder.mkdir(parents=True, exist_ok=True)
    metrics_path = run_log(a.exp)
    for o, pd_ in zip(outs, preds):
        np.savez_compressed(prediction_folder / f"{o['tag']}.npz", **pd_)
        with metrics_path.open("a") as f:
            f.write(json.dumps(o) + "\n")
    return outs[0] if len(outs) == 1 else dict(outs[0], multi=[o["tag"] for o in outs])


@torch.no_grad()
def xdomain(net, items2b, variant):
    it, _ = D.load("KTH-TIPS"); mm = D.images("KTH-TIPS")
    names2b = {c: l for c, l in zip(items2b.cls, items2b.label)}
    keep = np.flatnonzero(it.cls.isin(R.COMMON).values)
    ylab = np.array([names2b[c] for c in it.cls.values[keep]]); cols = [names2b[c] for c in R.COMMON]
    z = predict(net, mm, np.zeros(len(it), np.int64), keep, variant)[0][:, cols]
    pred = np.array(cols)[z.argmax(1)]
    return float((pred == ylab).mean())


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", default="scratch"); p.add_argument("--tag", default=None)
    p.add_argument("--dataset", required=True); p.add_argument("--protocol", required=True)
    p.add_argument("--backbone", default="dinov2_s14"); p.add_argument("--head", default="mean", help="comma list of heads: mean,cov")
    p.add_argument("--mode", default="frozen", choices=["frozen", "ft", "lpft", "lora"])
    p.add_argument("--epochs", type=int, default=20); p.add_argument("--lp_epochs", type=int, default=5)
    p.add_argument("--bs", type=int, default=64); p.add_argument("--lr", type=float, default=2e-3, help="head lr")
    p.add_argument("--lr_bb", type=float, default=5e-5); p.add_argument("--lr_lora", type=float, default=5e-4)
    p.add_argument("--wd", type=float, default=0.05); p.add_argument("--wd_head", type=float, default=1e-3)
    p.add_argument("--smooth", type=float, default=0.1); p.add_argument("--drop", type=float, default=0.0); p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--cov_d", type=int, default=48); p.add_argument("--lora_r", type=int, default=8); p.add_argument("--lora_last", type=int, default=None)
    p.add_argument("--variant", default="rgb", choices=["rgb", "gray_norm"])
    p.add_argument("--scale", type=float, nargs=2, default=(1.0, 1.0)); p.add_argument("--photo", action="store_true"); p.add_argument("--no_rot", dest="rot", action="store_false")
    p.add_argument("--init", default=None); p.add_argument("--init_proj", action="store_true"); p.add_argument("--robust", action="store_true"); p.add_argument("--robust_on", default="val", choices=["val", "test"]); p.add_argument("--freeze_bn", action="store_true"); p.add_argument("--degrade", action="store_true"); p.add_argument("--llrd", type=float, default=0.0); p.add_argument("--robust_extra", action="store_true"); p.add_argument("--tta", action="store_true")
    p.add_argument("--train_frac", type=float, default=1.0); p.add_argument("--max_batches", type=int, default=0)
    p.add_argument("--eval_every", type=int, default=5); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save_feats", action="store_true"); p.add_argument("--save_bb", action="store_true"); p.add_argument("--verbose", action="store_true")
    return p


if __name__ == "__main__":
    a = parser().parse_args(); a.scale = tuple(a.scale)
    a.tag = a.tag or f"{a.exp}__{a.dataset}__{a.protocol}__{a.backbone}__{{head}}__{a.mode}__s{a.seed}"
    r = run(a)
    print(json.dumps({k: v for k, v in r.items() if k not in ("args", "hist")}))
