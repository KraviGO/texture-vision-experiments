"""Lightweight backbones (timm) exposing multi-level feature maps, texture heads, LoRA.

Backbone.forward(x) -> (maps, cls): maps = list of B x C x H x W (last 3 CNN stages at strides 8/16/32, or last 4 ViT blocks), cls = list of B x C (ViT only).
Heads: 'mean' = GAP of every level (+CLS) -> linear (the "multi" baseline); 'cov' = learnable 2nd-order pooling (H1).
"""
import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from .checkpoints import PRETRAINED

# name -> (timm model, pretrained tag / local file, family)
ZOO = {
    "mobilenetv3_l": ("mobilenetv3_large_100.ra_in1k", None, "cnn"),
    "efficientnet_b0": ("efficientnet_b0.ra_in1k", None, "cnn"),
    "mobilenetv4_m": ("mobilenetv4_conv_medium.e500_r256_in1k", None, "cnn"),
    "resnet18": ("resnet18.tv_in1k", None, "cnn"),
    "resnet50": ("resnet50.tv_in1k", None, "cnn"),
    "convnext_nano": ("convnext_nano.in12k_ft_in1k", None, "cnn"),
    "repvit_m1_1": ("repvit_m1_1.dist_450e_in1k", None, "cnn"),
    "dinov2_s14": ("vit_small_patch14_dinov2.lvd142m", "dinov2_vit_small_patch14.safetensors", "vit"),
    "dinov2_b14": ("vit_base_patch14_dinov2.lvd142m", "dinov2_vit_base_patch14.safetensors", "vit"),
    # Frozen feature comparison (docs/reference/research-log.md section 14): strongest light backbones of the frozen-feature bench
    "dinov3_s16": ("vit_small_patch16_dinov3.lvd1689m", None, "vit"), "dinov3_sp16": ("vit_small_plus_patch16_dinov3.lvd1689m", None, "vit"),
    "eupe_s16": ("vit_small_patch16_dinov3_qkvb.eupe_lvd1689m", None, "vit"),
    "dinov3_cnxt": ("convnext_tiny.dinov3_lvd1689m", None, "cnn"), "eupe_cnxt": ("convnext_tiny.eupe_lvd1689m", None, "cnn"),
}


class Backbone(nn.Module):
    def __init__(self, name):
        super().__init__()
        arch, local, fam = ZOO[name]
        self.name, self.fam = name, fam
        if fam == "vit":
            self.net = timm.create_model(arch, pretrained=True, num_classes=0, dynamic_img_size=True,
                                         **(dict(pretrained_cfg_overlay=dict(file=str(PRETRAINED / local))) if local else {}))
            self.dims = [self.net.embed_dim] * 4
            self.n_blocks = len(self.net.blocks)
        else:
            m = timm.create_model(arch, pretrained=True, features_only=True)
            red = m.feature_info.reduction()
            self.sel = [i for i, r in enumerate(red) if r in (8, 16, 32)][-3:]
            self.net = m
            self.dims = [m.feature_info.channels()[i] for i in self.sel]

    def forward(self, x):
        if self.fam == "vit":
            out = self.net.forward_intermediates(x, indices=4, return_prefix_tokens=True, norm=True, intermediates_only=True, output_fmt="NCHW")
            return [o[0] for o in out], [o[1][:, 0] for o in out]
        fs = self.net(x)
        return [fs[i] for i in self.sel], []


def n_params(m, trainable=False):
    return sum(p.numel() for p in m.parameters() if (p.requires_grad or not trainable)) / 1e6


class MeanHead(nn.Module):
    def __init__(self, dims, fam, n_classes, drop=0.0):
        super().__init__()
        self.fam = fam
        d = sum(dims) * (2 if fam == "vit" else 1)
        self.norm = nn.BatchNorm1d(d, affine=False)   # replaces StandardScaler of the baseline probe
        self.drop = nn.Dropout(drop); self.fc = nn.Linear(d, n_classes)

    def forward(self, maps, cls):
        f = [m.mean((2, 3)) for m in maps]
        if self.fam == "vit":
            f = [t for pair in zip(cls, f) for t in pair]
        return self.fc(self.drop(self.norm(torch.cat(f, 1).float())))


def isqrt_cov(X, iters=5):
    """X: B x C x N -> sqrt of the covariance (Newton-Schulz, iSQRT-COV), B x C x C, fp32."""
    B, C, N = X.shape
    X = X - X.mean(2, keepdim=True)
    A = X @ X.transpose(1, 2) / max(N - 1, 1)
    tr = A.diagonal(dim1=1, dim2=2).sum(-1).clamp_min(1e-6)
    Y = A / tr[:, None, None]
    I = torch.eye(C, device=X.device, dtype=X.dtype).expand(B, C, C)
    Z = I
    for _ in range(iters):
        T = 0.5 * (3 * I - Z @ Y)
        Y, Z = Y @ T, T @ Z
    return Y * tr.sqrt()[:, None, None]


class CovHead(nn.Module):
    """H1: per level 1x1 projection to d, second-order (iSQRT covariance) + first-order (mean, CLS) pooling, one linear classifier."""

    def __init__(self, dims, fam, n_classes, d=48, drop=0.0, first_order=True, norm="bn", order="cov"):
        super().__init__()
        self.fam, self.d, self.first, self.order = fam, d, first_order, order   # order: cov = second-order (default), mean / diag = control heads with the same projection but no covariance
        self.proj = nn.ModuleList([nn.Sequential(nn.Conv2d(c, d, 1, bias=False), nn.BatchNorm2d(d)) for c in dims])
        iu = torch.triu_indices(d, d)
        self.register_buffer("iu0", iu[0], persistent=False); self.register_buffer("iu1", iu[1], persistent=False)
        n2 = len(dims) * {"cov": d * (d + 1) // 2, "mean": d, "diag": 2 * d}[order]
        n1 = (sum(dims) * (2 if fam == "vit" else 1)) if first_order else 0
        mk = (lambda n: nn.BatchNorm1d(n, affine=False)) if norm == "bn" else (lambda n: nn.LayerNorm(n, elementwise_affine=False))
        self.norm2 = mk(n2); self.norm1 = mk(n1) if n1 else None
        self.drop = nn.Dropout(drop); self.fc = nn.Linear(n1 + n2, n_classes)

    def forward(self, maps, cls):
        f2 = []
        for m, p in zip(maps, self.proj):
            z = p(m).flatten(2).float()
            if self.order == "cov":
                with torch.autocast("cuda", enabled=False):
                    S = isqrt_cov(z)
                f2.append(S[:, self.iu0, self.iu1])
            elif self.order == "mean": f2.append(z.mean(2))
            else: f2.append(torch.cat([z.mean(2), z.std(2)], 1))
        z = self.norm2(torch.cat(f2, 1))
        if self.first:
            f1 = [m.mean((2, 3)) for m in maps]
            if self.fam == "vit":
                f1 = [t for pair in zip(cls, f1) for t in pair]
            z = torch.cat([self.norm1(torch.cat(f1, 1).float()), z], 1)
        return self.fc(self.drop(z))


HEADS = {"mean": MeanHead, "cov": CovHead}


def make_head(spec, dims, fam, n_classes, cov_d=48, drop=0.0):
    """spec = 'mean' | 'cov' | 'cov-d24-p0.5-nln-f0' (d = projection dim, p = dropout, nln = LayerNorm instead of BatchNorm, f0 = no first-order part, o1 / od = control heads: mean / mean+std of the projection instead of the covariance)."""
    name, *kv = spec.split("-"); kw = {}
    if name == "cov":
        kw = dict(d=cov_d, drop=drop)
        for t in kv:
            if t.startswith("d"): kw["d"] = int(t[1:])
            elif t.startswith("p"): kw["drop"] = float(t[1:])
            elif t == "nln": kw["norm"] = "ln"
            elif t == "f0": kw["first_order"] = False
            elif t == "o1": kw["order"] = "mean"   # control: projection + normalisation, no covariance
            elif t == "od": kw["order"] = "diag"   # control: per-channel mean and std of the projected maps
    else:
        kw = dict(drop=drop)
        for t in kv:
            if t.startswith("p"): kw["drop"] = float(t[1:])
    return HEADS[name](dims, fam, n_classes, **kw)


class Net(nn.Module):
    """backbone + one or several heads sharing it (several heads = several independent classifiers trained on the same batches)."""

    def __init__(self, backbone, heads, n_classes, cov_d=48, drop=0.0):
        super().__init__()
        self.bb = Backbone(backbone)
        self.heads = nn.ModuleList([make_head(h, self.bb.dims, self.bb.fam, n_classes, cov_d, drop) for h in heads])

    def forward(self, x):
        maps, cls = self.bb(x)
        return [h(maps, cls) for h in self.heads]


# ---------------------------------------------------------------------------- LoRA (ViT)
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16):
        super().__init__()
        self.base, self.r, self.scale = base, r, alpha / r
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        return self.base(x) + (x @ self.A.t() @ self.B.t()) * self.scale


def add_lora(bb: Backbone, r=8, last=None):
    """LoRA on qkv + proj of the last `last` blocks (all if None); base weights frozen by the caller."""
    blocks = bb.net.blocks
    for blk in (blocks if last is None else blocks[-last:]):
        blk.attn.qkv = LoRALinear(blk.attn.qkv, r, 2 * r)
        blk.attn.proj = LoRALinear(blk.attn.proj, r, 2 * r)
    return bb
