"""Backbone registry (ImageNet / LVD-142M pretrained, local weights in checkpoints/pretrained/).

frozen:  features(x) -> (final, multi): `final` = global-average-pooled last stage (ViT: CLS + mean patch token of the last block),
         `multi` = concatenation of the pooled last three stage outputs (ViT: CLS + mean patch of the last 4 blocks).
finetune: model with a new classification head (torchvision CNNs only).
"""
from pathlib import Path

import timm
import torch
from safetensors.torch import load_file
from torchvision.models import efficientnet_b0, mobilenet_v3_large, resnet18, resnet50

W = Path(__file__).resolve().parents[2] / "checkpoints" / "pretrained"
TV = {"resnet18": (resnet18, "resnet18-f37072fd.pth"), "resnet50": (resnet50, "resnet50-11ad3fa6.pth"),
      "mobilenet_v3_large": (mobilenet_v3_large, "mobilenet_v3_large-8738ca79.pth"),
      "efficientnet_b0": (efficientnet_b0, "efficientnet_b0_rwightman-7f5810bc.pth")}
DINO = {"dinov2_s14": ("vit_small_patch14_dinov2.lvd142m", "dinov2_vit_small_patch14.safetensors"),
        "dinov2_b14": ("vit_base_patch14_dinov2.lvd142m", "dinov2_vit_base_patch14.safetensors")}
STAGE_END = {"mobilenet_v3_large": (6, 12, 16), "efficientnet_b0": (3, 5, 8)}   # indices in net.features: strides 8, 16, 32
ALL = list(TV) + list(DINO)


def load(name):
    if name in TV:
        ctor, f = TV[name]
        net = ctor()
        net.load_state_dict(torch.load(W / f, map_location="cpu"))
        return net.eval()
    arch, f = DINO[name]
    net = timm.create_model(arch, pretrained=True, img_size=224, num_classes=0, pretrained_cfg_overlay=dict(file=str(W / f)))
    return net.eval()


def n_params(net):
    return sum(p.numel() for p in net.parameters()) / 1e6


def feature_fn(name, net):
    if name.startswith("resnet"):
        def f(x):
            h = net.maxpool(net.relu(net.bn1(net.conv1(x))))
            f2 = net.layer2(net.layer1(h)); f3 = net.layer3(f2); f4 = net.layer4(f3)
            g = [t.mean((2, 3)) for t in (f2, f3, f4)]
            return g[2], torch.cat(g, 1)
        return f
    if name in STAGE_END:
        idx = STAGE_END[name]
        def f(x):
            outs, h = [], x
            for i, m in enumerate(net.features):
                h = m(h)
                if i in idx:
                    outs.append(h.mean((2, 3)))
            return outs[-1], torch.cat(outs, 1)
        return f
    def f(x):  # DINOv2 (timm ViT, no register tokens)
        last = net.forward_features(x)                                    # B x (1+N) x D, final-norm applied
        final = torch.cat([last[:, 0], last[:, 1:].mean(1)], 1)
        inter = net.forward_intermediates(x, indices=4, return_prefix_tokens=True, norm=True, intermediates_only=True)
        multi = torch.cat([torch.cat([pre[:, 0], sp.mean((2, 3))], 1) for sp, pre in inter], 1)
        return final, multi
    return f


def finetune_model(name, n_classes):
    net = load(name)
    if name.startswith("resnet"):
        net.fc = torch.nn.Linear(net.fc.in_features, n_classes)
    elif name == "mobilenet_v3_large":
        net.classifier[3] = torch.nn.Linear(net.classifier[3].in_features, n_classes)
    elif name == "efficientnet_b0":
        net.classifier[1] = torch.nn.Linear(net.classifier[1].in_features, n_classes)
    else:
        raise ValueError(name)
    return net
