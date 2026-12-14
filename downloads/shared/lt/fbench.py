"""Frozen-feature bench (docs/reference/research-log.md section 14): cheap studies of backbone / resolution / layers / encoding / classifier without training a backbone.

  python -m shared.lt.fbench extract --bb dinov3_s16 --ds DTD --res 224 --views c,f
  python -m shared.lt.fbench flops --bb dinov3_s16 --res 224

Features: artifacts/features/frozen_backbones/<bb>/<ds>_<res>_<view>.npz, one float16 row per image (aligned with the dataset items, or with the subset for MINC / GTOS), keys
  L<k>_mean, L<k>_std, L<k>_cls (per selected block / stage k), pooled (the model's own pooled embedding, forward_head(pre_logits=True)).
Views: c = whole square image resized to `res`; cc = training centre crop (resize to 256/224*res, crop res); f = horizontal flip of c; q = mean over the 4 quadrant crops, each resized to `res` (2x zoom).
Classifiers work on VAL parts only (test is never read): LDA with Ledoit-Wolf shrinkage, multinomial logistic regression with the L2 strength chosen by
3-fold CV inside train, cosine kNN. Everything runs on the GPU.
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F

from . import data as D
from .checkpoints import PRETRAINED, checkpoint_files

ROOT = Path(__file__).resolve().parents[2]
FEATS, SUB = ROOT / "artifacts" / "features" / "frozen_backbones", ROOT / "splits" / "validation_subsets"
DEV = "cuda"

# short name -> timm id (all <= 30 M parameters unless marked REF = reference / teacher only)
ZOO = {
    "dinov2_s14": "vit_small_patch14_dinov2.lvd142m", "dinov2r_s14": "vit_small_patch14_reg4_dinov2.lvd142m",
    "dinov3_s16": "vit_small_patch16_dinov3.lvd1689m", "dinov3_sp16": "vit_small_plus_patch16_dinov3.lvd1689m",
    "dinov3_cnxt": "convnext_tiny.dinov3_lvd1689m",
    "eupe_s16": "vit_small_patch16_dinov3_qkvb.eupe_lvd1689m", "eupe_t16": "vit_tiny_patch16_dinov3_qkvb.eupe_lvd1689m",
    "eupe_cnxt": "convnext_tiny.eupe_lvd1689m",
    "pe_s16": "vit_pe_core_small_patch16_384.fb", "pe_t16": "vit_pe_core_tiny_patch16_384.fb",
    "mclip_s0": "fastvit_mci0.apple_mclip2_dfndr2b", "mclip_s1": "fastvit_mci1.apple_mclip",
    "eva02_s14": "eva02_small_patch14_224.mim_in22k", "cnxv2_n": "convnextv2_nano.fcmae_ft_in22k_in1k", "cnxv2_t": "convnextv2_tiny.fcmae_ft_in22k_in1k",
    "tinyvit_21m": "tiny_vit_21m_224.dist_in22k", "effb0": "efficientnet_b0.ra_in1k", "cnx_t": "convnext_tiny.in12k_ft_in1k",
    "deit3_s": "deit3_small_patch16_224.fb_in22k_ft_in1k",
    # REF (not light; ceiling / teacher candidates)
    "REF_dinov2_b14": "vit_base_patch14_dinov2.lvd142m", "REF_dinov2_l14": "vit_large_patch14_dinov2.lvd142m",
    "REF_dinov3_b16": "vit_base_patch16_dinov3.lvd1689m", "REF_dinov3_l16": "vit_large_patch16_dinov3.lvd1689m",
}
LOCAL = {"vit_small_patch14_dinov2.lvd142m": "dinov2_vit_small_patch14.safetensors", "vit_base_patch14_dinov2.lvd142m": "dinov2_vit_base_patch14.safetensors"}
DS_ALL = ["DTD", "FMD", "KTH-TIPS2-b", "Leather", "MINC-2500", "GTOS-Mobile"]
PROTOS = {"DTD": [f"split{i}" for i in range(1, 11)], "FMD": [f"r{i}" for i in range(10)], "KTH-TIPS2-b": [f"f{i}" for i in range(4)],
          "Leather": [f"f{i}" for i in range(5)], "MINC-2500": ["split1"], "GTOS-Mobile": ["official"]}
VARIANT = {"Leather": "gray_norm"}
SUBSETS = {"MINC-2500": ("split1", 100), "GTOS-Mobile": ("official", 100)}   # train subsample per class; val: MINC full, GTOS 100 per class


# ----------------------------------------------------------------------------- images
def subset(ds):
    """Subset index list (into items) for the big datasets + protocol remapped to subset positions."""
    f = SUB / f"{ds}.json"
    if not f.exists():
        it, pr = D.load(ds); p, k = SUBSETS[ds]; rng = np.random.default_rng(0)
        def per_class(idx, k):
            idx = np.asarray(idx); lab = it.label.values[idx]
            return np.concatenate([rng.permutation(idx[lab == c])[:k] for c in np.unique(lab)])
        tr = per_class(pr[p]["train"], k); va = np.asarray(pr[p]["val"]) if ds == "MINC-2500" else per_class(pr[p]["val"], k)
        SUB.mkdir(parents=True, exist_ok=True); json.dump(dict(train=sorted(map(int, tr)), val=sorted(map(int, va))), open(f, "w"))
    s = json.load(open(f)); return np.array(sorted(s["train"] + s["val"])), s


def source(ds):
    """(uint8 memmap-like N x S x S x 3, item indices of its rows, labels of its rows). 'MINC-2500@full' / 'GTOS-Mobile@full': all items (final test, sections/05_final/scripts/final.py)."""
    if ds.endswith("@full"):
        base = ds.split("@")[0]; it, _ = D.load(base)
        mm = D.images(base, size=448) if base == "MINC-2500" else D.images(base)
        return mm, np.arange(len(it)), it.label.values
    it, _ = D.load(ds)
    if ds in SUBSETS:
        idx, _ = subset(ds)
        if ds == "GTOS-Mobile":   # native short side is 256 -> the 256 px cache is lossless in resolution
            return _Rows(D.images(ds), idx), idx, it.label.values[idx]
        f = D.image_cache_dir(448) / f"{ds}_sub_448.npy"
        if not f.exists():
            from concurrent.futures import ProcessPoolExecutor
            f.parent.mkdir(parents=True, exist_ok=True)
            arr = np.lib.format.open_memmap(str(f) + ".tmp.npy", mode="w+", dtype=np.uint8, shape=(len(idx), 448, 448, 3))
            with ProcessPoolExecutor(10) as ex:
                for i, a in enumerate(ex.map(D._load_file, [(s, 448) for s in it.src.values[idx]], chunksize=32)): arr[i] = a
            arr.flush(); del arr; Path(str(f) + ".tmp.npy").rename(f)
        return np.load(f, mmap_mode="r"), idx, it.label.values[idx]
    return D.images(ds, size=448), np.arange(len(it)), it.label.values


class _Rows:
    def __init__(self, mm, idx): self.mm, self.idx = mm, idx
    def __len__(self): return len(self.idx)
    def __getitem__(self, sl): return self.mm[self.idx[sl]]


def protocols(ds):
    """{protocol: (train positions, val positions)} in the row order of `source(ds)`."""
    _, pr = D.load(ds)
    if ds in SUBSETS:
        idx, s = subset(ds); pos = {int(v): i for i, v in enumerate(idx)}
        return {SUBSETS[ds][0]: (np.array([pos[i] for i in s["train"]]), np.array([pos[i] for i in s["val"]]))}
    return {p: (np.asarray(pr[p]["train"]), np.asarray(pr[p]["val"])) for p in PROTOS[ds]}


# ----------------------------------------------------------------------------- models
def load_model(bb):
    """Load a ZOO backbone or a saved checkpoint named D_<run>_s<step>."""
    ck = None
    if bb.startswith("D_"):
        metadata, ck = checkpoint_files(bb[2:])
        bb = json.loads(metadata.read_text())["base_bb"]
    tid = ZOO[bb]; kw = dict(pretrained=True, num_classes=0)
    if tid in LOCAL: kw["pretrained_cfg_overlay"] = dict(file=str(PRETRAINED / LOCAL[tid]))
    try: m = timm.create_model(tid, dynamic_img_size=True, **kw)
    except TypeError: m = timm.create_model(tid, **kw)
    if ck is not None:
        sd = torch.load(ck, map_location="cpu")
        try: print("distilled:", m.load_state_dict(sd, strict=True))
        except RuntimeError:   # tuned CNN from shared/lt/train.py is a timm features_only net: 'stages_0.x' -> 'stages.0.x'
            import re
            sd = {re.sub(r"^(stem|stages)_(\d+)", r"\1.\2", k): v for k, v in sd.items()}
            print("tuned (remapped):", m.load_state_dict(sd, strict=False))
    m.eval().to(DEV)
    cfg = m.pretrained_cfg; mean = torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406)), device=DEV).view(1, 3, 1, 1)
    std = torch.tensor(cfg.get("std", (0.229, 0.224, 0.225)), device=DEV).view(1, 3, 1, 1)
    n = len(m.blocks) if hasattr(m, "patch_embed") and hasattr(m, "blocks") else None   # EfficientNet also has .blocks (stages)
    if n:   # ViT-like: 5 blocks spread over the depth
        idx = sorted({max(0, round(n * f) - 1) for f in (0.33, 0.5, 0.67, 0.83, 1.0)})
    else:   # CNN: the last 4 stages that forward_intermediates accepts (feature_info may list one more entry than it allows)
        L = len(m.feature_info)
        for L_ in (L, L - 1):
            try:
                with torch.no_grad(): m.forward_intermediates(torch.zeros(1, 3, 64, 64, device=DEV), indices=list(range(L_)), intermediates_only=True)
                L = L_; break
            except AssertionError: continue
        idx = list(range(max(0, L - 4), L))
    return m, mean, std, idx


@torch.no_grad()
def forward(m, x, idx):
    """-> (pooled B x D, [(maps B x C x H x W, cls B x C or None)])."""
    try:
        final, inter = m.forward_intermediates(x, indices=idx, return_prefix_tokens=True, norm=True, output_fmt="NCHW")
        layers = [(o[0], o[1][:, 0] if o[1] is not None and o[1].shape[1] else None) if isinstance(o, tuple) else (o, None) for o in inter]
    except TypeError:
        final, inter = m.forward_intermediates(x, indices=idx)
        layers = [(o, None) for o in inter]
    return m.forward_head(final, pre_logits=True), layers


def prep(xb, res, variant, mean, std, view, corrupt=None):
    x = torch.from_numpy(np.array(xb)).to(DEV).permute(0, 3, 1, 2).float() / 255
    if view == "f": x = x.flip(3)
    quads = [x[..., i:i + x.shape[2] // 2, j:j + x.shape[3] // 2] for i in (0, x.shape[2] // 2) for j in (0, x.shape[3] // 2)]
    xs = quads if view == "q" else [quads[int(view[1])]] if view in ("q0", "q1", "q2", "q3") else [x]   # q0..q3: one quadrant (crop-level training)
    H, W = x.shape[2], x.shape[3]
    if view == "z": xs = [x[..., H // 4:H // 4 + H // 2, W // 4:W // 4 + W // 2]]                         # S14: central crop at 2x zoom (one extra view)
    if view == "o": xs = [x[..., i * H // 3:(i + 1) * H // 3, j * W // 3:(j + 1) * W // 3] for i in range(3) for j in range(3)]   # S14: 3x3 grid, 3x zoom
    out = []
    if view == "cc":   # training crop protocol: resize to 256/224 * res, centre crop res (87.5 % of the field of view)
        r2 = round(res * 256 / 224); o = (r2 - res) // 2
        xs = [F.interpolate(x, size=(r2, r2), mode="bilinear", antialias=True, align_corners=False)[..., o:o + res, o:o + res]]
    for z in xs:
        if z.shape[-1] != res: z = F.interpolate(z, size=(res, res), mode="bilinear", antialias=True, align_corners=False)
        if corrupt:   # R4 perturbation in [0,1] image space, before normalisation
            from . import robust as RB
            z = RB.corrupt(z.clamp(0, 1), corrupt)
        if variant == "gray_norm":
            lum = 0.299 * z[:, 0:1] + 0.587 * z[:, 1:2] + 0.114 * z[:, 2:3]
            z = ((lum - lum.mean((2, 3), keepdim=True)) / (lum.std((2, 3), keepdim=True) + 1e-6)).repeat(1, 3, 1, 1)
        else: z = (z - mean) / std
        out.append(z)
    return out


_ENC = {}


def encode(mp, k, q=4, m=4, d_cov=32, lam=1e-3, rae=True):
    """Training-free orderless encodings of a token map (B x C x H x W), parameters fixed by seed (data independent):
    rae: RADAM / VORTEX-style randomized autoencoder - tokens z-scored per image, m random encoders (C -> q, sigmoid), per-image ridge decoder
         beta = (H'H + lam I)^-1 H'T (q+1 x C), summed over encoders, flattened;
    cov: covariance of tokens after a fixed random orthogonal projection C -> d_cov, matrix square root, upper triangle."""
    B, C = mp.shape[:2]; T = mp.flatten(2).transpose(1, 2).float()                      # B x N x C
    T = (T - T.mean(1, keepdim=True)) / (T.std(1, keepdim=True) + 1e-5)
    key = (C, k)
    if key not in _ENC:
        g = torch.Generator().manual_seed(1000 + C)
        _ENC[key] = (torch.randn(m, C, q, generator=g).to(mp.device) / math.sqrt(C), torch.linalg.qr(torch.randn(C, d_cov, generator=g))[0].to(mp.device))
    Wr, P = _ENC[key]; out = 0
    for j in range(m if rae else 0):
        H = torch.sigmoid(T @ Wr[j]); H = torch.cat([H, torch.ones_like(H[..., :1])], -1)   # B x N x (q+1)
        A = H.transpose(1, 2) @ H + lam * T.shape[1] * torch.eye(q + 1, device=mp.device)
        out = out + torch.linalg.solve(A, H.transpose(1, 2) @ T)                        # B x (q+1) x C
    Z = T @ P; S = Z.transpose(1, 2) @ Z / Z.shape[1]
    e, V = torch.linalg.eigh(S + 1e-5 * torch.eye(d_cov, device=mp.device)); S = V @ torch.diag_embed(e.clamp(min=0).sqrt()) @ V.transpose(1, 2)
    iu = torch.triu_indices(d_cov, d_cov)
    return ({f"L{k}_rae": out.flatten(1) / m} if rae else {}) | {f"L{k}_cov": S[:, iu[0], iu[1]]}


def extract(bb, ds, res, views=("c",), bs=32, corrupt=None, enc=False):
    m, mean, std, idx = load_model(bb); src, items, y = source(ds); variant = VARIANT.get(ds, "rgb")
    ps = getattr(getattr(m, "patch_embed", None), "patch_size", None); ps = ps[0] if isinstance(ps, (tuple, list)) else ps
    res_in = res if not ps or res % ps == 0 else int(round(res / ps)) * ps   # patch-14 models: 320 -> 322 (file keeps the nominal res)
    for view in views:
        tag = f"{ds}_{res}_{view}" + (f"_{corrupt}" if corrupt else "") + ("_enc" if enc is True else "")
        f = FEATS / bb / f"{tag}.npz"; f_enc = FEATS / bb / f"{tag}_enc.npz"   # enc='both': statistics and encodings in one pass -> two files
        if f.exists() and (enc != "both" or f_enc.exists()): print("exists", f); continue
        rows = None; t0 = time.time()
        sel = np.arange(len(src)) if not corrupt else protocols_val_rows(ds)
        for s in range(0, len(sel), bs):
            xb = src[s:s + bs] if not corrupt else np.stack([src[i] for i in sel[s:s + bs]])
            acc = None
            for x in prep(xb, res_in, variant, mean, std, view, corrupt):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pooled, layers = forward(m, x.contiguous(), idx)
                d = {"pooled": pooled.float()} if enc is not True else {}
                for k, (mp, cls) in zip(idx, layers):
                    if enc: d.update(encode(mp, k, rae=enc is True))   # 'both' (final runs): covariance only, no RAE (disk)
                    if enc is True: continue
                    mp = mp.float(); d[f"L{k}_mean"] = mp.mean((2, 3)); d[f"L{k}_std"] = mp.std((2, 3))
                    if cls is not None: d[f"L{k}_cls"] = cls.float()
                acc = d if acc is None else {k: acc[k] + d[k] for k in acc}
            n_views = {"q": 4, "o": 9}.get(view, 1)
            acc = {k: (v / n_views).cpu().numpy().astype(np.float16) for k, v in acc.items()}
            rows = {k: [v] for k, v in acc.items()} if rows is None else {k: rows[k] + [acc[k]] for k in rows}
        f.parent.mkdir(parents=True, exist_ok=True)
        if enc == "both":
            is_enc = lambda k: k.endswith(("_rae", "_cov"))
            np.savez(f_enc, **{k: np.concatenate(v) for k, v in rows.items() if is_enc(k)}, sel=sel)
            rows = {k: v for k, v in rows.items() if not is_enc(k)}
        np.savez(f, **{k: np.concatenate(v) for k, v in rows.items()}, sel=sel)
        print(f"{bb} {tag}: {len(sel)} imgs {time.time() - t0:.0f}s", flush=True)
    del m; torch.cuda.empty_cache()


def protocols_val_rows(ds):
    """Union of val positions over the bench protocols (corruption features are only needed for val)."""
    return np.unique(np.concatenate([v for _, v in protocols(ds).values()]))


def flops(bb, res):
    m, mean, std, idx = load_model(bb)
    from torch.utils.flop_counter import FlopCounterMode
    x = torch.randn(1, 3, res, res, device=DEV)
    with FlopCounterMode(display=False) as fc, torch.no_grad(): m(x)
    xb = torch.randn(64, 3, res, res, device=DEV)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(3): m(xb)
        torch.cuda.synchronize(); t = time.time()
        for _ in range(10): m(xb)
        torch.cuda.synchronize()
    return dict(bb=bb, res=res, params_m=sum(p.numel() for p in m.parameters()) / 1e6, gflops=fc.get_total_flops() / 2e9, img_s=640 / (time.time() - t))


# ----------------------------------------------------------------------------- features -> matrices
def load_feats(bb, ds, res, views=("c",), keys=None, corrupt=None):
    """Mean over views of the selected keys, concatenated -> float32 N x D (rows = `sel` of the file). A view 'c_enc' reads the encodings file."""
    zs = []
    for v in views:
        z = dict(np.load(FEATS / bb / (f"{ds}_{res}_{v}" + (f"_{corrupt}" if corrupt else "") + ".npz")))
        fe = FEATS / bb / (f"{ds}_{res}_{v}" + (f"_{corrupt}" if corrupt else "") + "_enc.npz")
        if fe.exists():   # merge training-free encodings (rae / cov) when present
            z.update({k: w for k, w in np.load(fe).items() if k != "sel"})
        zs.append(z)
    ks = keys(list(zs[0].keys())) if callable(keys) else (keys or ["pooled"])
    if not ks: return None, zs[0]["sel"], []
    X = np.concatenate([np.mean([z[k].astype(np.float32) for z in zs], 0) for k in ks], 1)
    return X, zs[0]["sel"], ks


def keysel(spec):
    """spec: 'pooled' | 'cls' | 'mean' | 'cls+mean' | 'last4:cls+mean' | 'all:mean+std' | 'at3:mean' (3rd selected layer from the end) ... -> callable(keys) -> list."""
    def f(keys):
        if spec == "pooled": return ["pooled"]
        layers = sorted({int(k.split("_")[0][1:]) for k in keys if k.startswith("L")})
        what, *rest = spec.split(":")[::-1]
        which = rest[0] if rest else "last1"
        ls = layers[-int(which[4:]):] if which.startswith("last") else ([layers[-int(which[2:])]] if int(which[2:]) <= len(layers) else []) if which.startswith("at") else layers
        out = [f"L{l}_{w}" for l in ls for w in what.split("+") if f"L{l}_{w}" in keys]
        return out
    return f


# ----------------------------------------------------------------------------- classifiers (GPU)
def _std(Xtr, Xte):
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    return (Xtr - mu) / sd, (Xte - mu) / sd


def lda(Xtr, ytr, Xte, K):
    Xtr, Xte = _std(Xtr, Xte); n, d = Xtr.shape
    M = torch.stack([Xtr[ytr == c].mean(0) for c in range(K)])
    Xc = Xtr - M[ytr]; S = Xc.T @ Xc / n
    mu = torch.trace(S) / d; delta = ((S - mu * torch.eye(d, device=S.device)) ** 2).sum() / d
    beta = ((Xc ** 2).sum(1) ** 2).sum() / n ** 2 - (S ** 2).sum() / n; beta = beta / d
    a = (torch.clamp(beta, max=delta) / delta).item()
    Sig = (1 - a) * S + (a + 1e-4) * mu * torch.eye(d, device=S.device)   # +1e-4: constant feature dims (zero variance) would make Sig singular
    W = torch.linalg.solve(Sig.double(), M.T.double()).float()
    pri = torch.bincount(ytr, minlength=K).float() / n
    b = -0.5 * (M * W.T).sum(1) + torch.log(pri + 1e-12)
    return (Xte @ W + b).argmax(1)


def _lr_fit(X, y, K, lam, iters=150):
    W = torch.zeros(X.shape[1], K, device=X.device, requires_grad=True); b = torch.zeros(K, device=X.device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); loss = F.cross_entropy(X @ W + b, y) + lam * (W ** 2).sum(); loss.backward(); return loss
    opt.step(closure)
    return W.detach(), b.detach()


def logreg(Xtr, ytr, Xte, K, lams=(1e-4, 3e-4, 1e-3, 3e-3, 1e-2), it_cv=80, it_fin=150):
    Xtr, Xte = _std(Xtr, Xte); Xtr, Xte = Xtr / math.sqrt(Xtr.shape[1]), Xte / math.sqrt(Xtr.shape[1])
    g = torch.Generator().manual_seed(0); perm = torch.randperm(len(ytr), generator=g).to(Xtr.device); folds = perm.chunk(3)
    best, bl = -1, lams[0]
    for lam in lams:
        acc = 0
        for i in range(3):
            te = folds[i]; tr = torch.cat([folds[j] for j in range(3) if j != i])
            W, b = _lr_fit(Xtr[tr], ytr[tr], K, lam, iters=it_cv); acc += ((Xtr[te] @ W + b).argmax(1) == ytr[te]).float().mean().item()
        if acc > best: best, bl = acc, lam
    W, b = _lr_fit(Xtr, ytr, K, bl, iters=it_fin)
    return (Xte @ W + b).argmax(1)


def _ridge_loo(X, y, Y, lams):
    """lambda (relative to the mean squared singular value) with the best closed-form leave-one-out accuracy; returns (lambda, U, S, Vt, UtY)."""
    U, S, Vt = torch.linalg.svd(X, full_matrices=False); s2 = S ** 2; UtY = U.T @ Y; scale = s2.mean()
    best, bl = -1, None
    for lam in lams:
        f = s2 / (s2 + lam * scale); Yhat = U @ (f[:, None] * UtY); h = (U ** 2 * f).sum(1)
        loo = (Yhat - h[:, None] * Y) / (1 - h[:, None]).clamp(min=1e-6)
        acc = (loo.argmax(1) == y).float().mean().item()
        if acc > best: best, bl = acc, lam
    return bl, U, S, Vt, UtY


def ridge(Xtr, ytr, Xte, K, lams=(1e-2, 3e-2, 1e-1, 3e-1, 1, 3, 10, 30, 100), n_sel=20000):
    """Ridge-regression classifier on one-hot targets; lambda (relative to the mean singular value^2) chosen by closed-form leave-one-out accuracy on
    train. For n > n_sel (full MINC / GTOS) lambda is chosen on a random train subset of n_sel and the model is solved in the primal on all of train."""
    Xtr, Xte = _std(Xtr, Xte); mu = Xtr.mean(0, keepdim=True); Xtr, Xte = Xtr - mu, Xte - mu
    Y = F.one_hot(ytr, K).float(); Y = Y - Y.mean(0, keepdim=True)
    if len(Xtr) <= n_sel:
        bl, U, S, Vt, UtY = _ridge_loo(Xtr, ytr, Y, lams)
        W = Vt.T @ ((S / (S ** 2 + bl * (S ** 2).mean()))[:, None] * UtY)
        return (Xte @ W).argmax(1)
    sub = torch.randperm(len(Xtr), generator=torch.Generator().manual_seed(0))[:n_sel].to(Xtr.device)
    bl = _ridge_loo(Xtr[sub], ytr[sub], Y[sub] - Y[sub].mean(0, keepdim=True), lams)[0]
    G = Xtr.T @ Xtr; d = G.shape[0]; scale = torch.trace(G) / d
    W = torch.linalg.solve(G + bl * scale * torch.eye(d, device=G.device), Xtr.T @ Y)
    return (Xte @ W).argmax(1)


def ridge_stream(X, y, tr, te, K, lams=(1e-2, 3e-2, 1e-1, 3e-1, 1, 3, 10, 30, 100), n_sel=20000, chunk=8192):
    """Same classifier as `ridge`, for large n: X stays on the CPU (float32 numpy), statistics, the Gram matrix and X'Y are accumulated on the GPU
    chunk by chunk; lambda is chosen by LOO on a random train subset of n_sel (as in `ridge`). y: numpy labels. Returns numpy predictions for te."""
    tr, te = np.asarray(tr), np.asarray(te); d = X.shape[1]
    def rows(idx):
        for i in range(0, len(idx), chunk): yield torch.from_numpy(np.ascontiguousarray(X[idx[i:i + chunk]])).to(DEV)
    s1 = torch.zeros(d, device=DEV, dtype=torch.float64); s2 = torch.zeros_like(s1)
    for Z in rows(tr): s1 += Z.double().sum(0); s2 += (Z.double() ** 2).sum(0)
    mu = (s1 / len(tr)).float(); sd = ((s2 / len(tr) - (s1 / len(tr)) ** 2).clamp(min=0).sqrt() + 1e-6).float()
    yt = torch.from_numpy(np.asarray(y)).long().to(DEV); Ytr = F.one_hot(yt[torch.from_numpy(tr).to(DEV)], K).float(); ym = Ytr.mean(0, keepdim=True)
    sub = np.sort(np.random.default_rng(0).permutation(len(tr))[:n_sel])
    Zs = (torch.from_numpy(np.ascontiguousarray(X[tr[sub]])).to(DEV) - mu) / sd; Ys = Ytr[torch.from_numpy(sub).to(DEV)]
    bl = _ridge_loo(Zs - Zs.mean(0, keepdim=True), yt[torch.from_numpy(tr[sub]).to(DEV)], Ys - Ys.mean(0, keepdim=True), lams)[0]; del Zs
    G = torch.zeros(d, d, device=DEV); XY = torch.zeros(d, K, device=DEV); pos = 0
    for Z in rows(tr):
        Z = (Z - mu) / sd; G += Z.T @ Z; XY += Z.T @ (Ytr[pos:pos + len(Z)] - ym); pos += len(Z)
    W = torch.linalg.solve(G + bl * torch.trace(G) / d * torch.eye(d, device=DEV), XY); del G
    return torch.cat([(((Z - mu) / sd) @ W).argmax(1) for Z in rows(te)]).cpu().numpy()


def knn(Xtr, ytr, Xte, K, k=10):
    Xtr, Xte = _std(Xtr, Xte); Xtr, Xte = F.normalize(Xtr, dim=1), F.normalize(Xte, dim=1)
    s = Xte @ Xtr.T; v, i = s.topk(k, dim=1)
    votes = torch.zeros(len(Xte), K, device=Xte.device).scatter_add_(1, ytr[i], torch.exp(v / 0.07))
    return votes.argmax(1)


def logreg_wide(Xtr, ytr, Xte, K):
    """Stronger LR probe (sections/06_open_checks/scripts/fbench_lr_check.py, docs/reference/research-log.md section 16.6): lambda grid 1e-7..1e-1 in half decades, 400 / 1500 L-BFGS iterations.
    The default grid (floor 1e-4) under-fits Leather (train accuracy 93 %)."""
    return logreg(Xtr, ytr, Xte, K, lams=tuple(float(10.0 ** e) for e in np.arange(-7, -0.9, 0.5)), it_cv=400, it_fin=1500)


CLF = {"lda": lda, "lr": logreg, "lrw": logreg_wide, "knn": knn, "ridge": ridge}


def evaluate(X, y, sel, ds, clf="lda", Xval=None, preds=False):
    """Mean val accuracy over the bench protocols of `ds`. X rows correspond to `sel` (positions in source order).
    Xval (optional, rows = protocols_val_rows) replaces the val features (corruption studies). preds=True also returns {protocol: (val positions, predictions)}."""
    pos = {int(s): i for i, s in enumerate(sel)}; X = torch.from_numpy(np.ascontiguousarray(X)).to(DEV); yy = torch.from_numpy(np.asarray(y)).long().to(DEV)
    if Xval is not None: vpos = {int(s): i for i, s in enumerate(protocols_val_rows(ds))}; Xv = torch.from_numpy(np.ascontiguousarray(Xval)).to(DEV)
    K = int(yy.max().item()) + 1; accs = {}; out = {}
    for p, (tr, va) in protocols(ds).items():
        itr = torch.tensor([pos[i] for i in tr], device=DEV); iva = torch.tensor([pos[i] for i in va], device=DEV)
        Xte = X[iva] if Xval is None else Xv[torch.tensor([vpos[i] for i in va], device=DEV)]
        pred = CLF[clf](X[itr], yy[itr], Xte, K)
        accs[p] = (pred == yy[iva]).float().mean().item(); out[p] = (np.asarray(va), pred.cpu().numpy())
    return (accs, out) if preds else accs


RES_CSV = ROOT / "reports" / "validation" / "results.csv"


def run_eval(bbs, res_list, views_list, specs, clfs, dss, tag=None):
    """Append mean-over-protocol val accuracies to reports/validation/results.csv (one row per bb, res, views, spec, clf, ds, protocol); skips done rows."""
    RES_CSV.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(RES_CSV) if RES_CSV.exists() else pd.DataFrame(columns=["bb", "res", "views", "spec", "clf", "ds"])
    done = set(map(tuple, old[["bb", "res", "views", "spec", "clf", "ds"]].astype(str).values))
    rows = []
    for bb in bbs:
        for res in res_list:
            for views in views_list:
                for ds in dss:
                    try: y = labels_for(ds)
                    except Exception as e: print("skip", ds, e); continue
                    for spec in specs:
                        todo = [c for c in clfs if (bb, str(res), views, spec, c, ds) not in done]
                        if not todo: continue
                        try: X, sel, ks = load_feats(bb, ds, res, views.split("+"), keys=keysel(spec))
                        except FileNotFoundError: continue
                        if not ks: continue
                        for c in todo:
                            t0 = time.time(); acc = evaluate(X, y, sel, ds, c)
                            rows += [dict(bb=bb, res=res, views=views, spec=spec, clf=c, ds=ds, protocol=p, acc=v, dim=X.shape[1], secs=time.time() - t0) for p, v in acc.items()]
                            print(f"{bb} {res} {views} {spec} {c} {ds}: {100 * np.mean(list(acc.values())):.1f}", flush=True)
        if rows:
            pd.concat([pd.read_csv(RES_CSV) if RES_CSV.exists() else pd.DataFrame(), pd.DataFrame(rows)]).to_csv(RES_CSV, index=False); rows = []


def labels_for(ds):
    _, items, y = source(ds); return y


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--bb", nargs="+"); ap.add_argument("--ds", nargs="+", default=DS_ALL)
    ap.add_argument("--res", type=int, nargs="+", default=[224]); ap.add_argument("--views", default="c"); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--corrupt", nargs="*", default=None); ap.add_argument("--enc", action="store_true")
    ap.add_argument("--specs", default="pooled,cls+mean,last4:cls+mean,all:mean+std,all:cls+mean+std"); ap.add_argument("--clfs", default="lda,knn")
    a = ap.parse_args()
    if a.cmd == "extract":
        for bb in a.bb:
            for res in a.res:
                for ds in a.ds:
                    if a.corrupt:
                        for c in a.corrupt: extract(bb, ds, res, a.views.split(","), a.bs, corrupt=c)
                    else: extract(bb, ds, res, a.views.split(","), a.bs, enc=a.enc)
    elif a.cmd == "eval":
        run_eval(a.bb, a.res, a.views.split(","), a.specs.split(","), a.clfs.split(","), a.ds)
    elif a.cmd == "flops":
        rows = [flops(bb, r) for bb in a.bb for r in a.res]
        f = ROOT / "reports" / "validation" / "fbench_cost.csv"; old = pd.read_csv(f) if f.exists() else pd.DataFrame()
        new = pd.concat([old, pd.DataFrame(rows)]).drop_duplicates(["bb", "res"], keep="last"); new.to_csv(f, index=False); print(pd.DataFrame(rows).round(2))


if __name__ == "__main__":
    main()
