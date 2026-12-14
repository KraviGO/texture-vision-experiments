#!/usr/bin/env python3
"""Download / verify the pretrained weights into checkpoints/pretrained/ (needed by frozen_probe.py, finetune.py, benchmark_speed.py).

  python shared/tools/download_weights.py            # download what is missing, verify everything
  python shared/tools/download_weights.py --check    # only verify

Sources: torchvision ImageNet-1k weights from download.pytorch.org (ResNet-18/50, MobileNetV3-Large, EfficientNet-B0, IMAGENET1K_V1),
DINOv2 ViT-S/14 and ViT-B/14 (LVD-142M, timm port, safetensors) from huggingface.co/timm. All files are checked by size and SHA-256
(values recorded when the baselines were produced); a mismatching file is reported and deleted.
"""
import argparse, hashlib, sys, urllib.request
from pathlib import Path

W = Path(__file__).resolve().parents[2] / "checkpoints" / "pretrained"
HF = "https://huggingface.co/timm/{}/resolve/main/model.safetensors"
FILES = {  # name: (url, size in bytes, sha256)
    "resnet18-f37072fd.pth": ("https://download.pytorch.org/models/resnet18-f37072fd.pth", 46830571, "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"),
    "resnet50-11ad3fa6.pth": ("https://download.pytorch.org/models/resnet50-11ad3fa6.pth", 102540417, "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca"),
    "mobilenet_v3_large-8738ca79.pth": ("https://download.pytorch.org/models/mobilenet_v3_large-8738ca79.pth", 22139423, "8738ca797c879b547d18bbd15da5736ff2557b2036a9af72225393ca61759a04"),
    "efficientnet_b0_rwightman-7f5810bc.pth": ("https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth", 21444401, "7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934"),
    "dinov2_vit_small_patch14.safetensors": (HF.format("vit_small_patch14_dinov2.lvd142m"), 88240510, "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081"),
    "dinov2_vit_base_patch14.safetensors": (HF.format("vit_base_patch14_dinov2.lvd142m"), 346334872, "55cbb5d887b336d430e649c277b85a1429e724871f9d02ac16203235886d8c7b"),
}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def verify(name):
    p = W / name
    _, size, digest = FILES[name]
    return p.exists() and p.stat().st_size == size and sha256(p) == digest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    W.mkdir(parents=True, exist_ok=True)
    ok = True
    for name, (url, size, _) in FILES.items():
        if verify(name):
            print(f"ok       {name}")
            continue
        if a.check:
            print(f"MISSING/BAD {name}"); ok = False; continue
        print(f"download {name} ({size / 1e6:.0f} MB) <- {url}", flush=True)
        tmp = W / (name + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(W / name)
        if verify(name):
            print(f"ok       {name}")
        else:
            print(f"CHECKSUM MISMATCH {name}: deleted", file=sys.stderr); (W / name).unlink(); ok = False
    sys.exit(0 if ok else 1)
