"""E2a: fine-tuning recipe search on the dev subset (val only): ft / lp-ft / lora x learning rates, mean head."""
from .common import VARIANT

DS = [("DTD", "split1"), ("FMD", "r0"), ("KTH-TIPS2-b", "f0"), ("Leather", "f0")]


def configs():
    out = []
    for ds, p in DS:
        base = dict(exp="e2_tune", dataset=ds, protocol=p, head="mean", epochs=30, lp_epochs=5, variant=VARIANT.get(ds, "rgb"), eval_every=10)
        for bb in ("efficientnet_b0", "resnet50"):
            for mode in ("ft", "lpft"):
                for lr in (3e-5, 1e-4, 3e-4):
                    out.append(dict(base, backbone=bb, mode=mode, lr_bb=lr, tag=f"e2__{ds}__{p}__{bb}__{mode}__lr{lr}"))
        for mode, lrs, key in (("ft", (1e-5, 3e-5, 1e-4), "lr_bb"), ("lpft", (1e-5, 3e-5, 1e-4), "lr_bb"), ("lora", (3e-4, 1e-3, 3e-3), "lr_lora")):
            for lr in lrs:
                out.append(dict(base, backbone="dinov2_s14", mode=mode, **{key: lr}, tag=f"e2__{ds}__{p}__dinov2_s14__{mode}__lr{lr}"))
    return out
