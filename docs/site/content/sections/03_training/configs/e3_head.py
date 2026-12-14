"""E3: why does the untuned cov head lose on small datasets? low-dim / dropout / LayerNorm / lr variants, frozen backbone, val only."""
from .common import VARIANT

PROT = {"DTD": ["split1"], "FMD": ["r0", "r1"], "KTH-TIPS2-b": ["f0", "f1"], "Leather": ["f0"]}
HEADS = "mean,cov-d16,cov-d24,cov-d32,cov-d16-p0.5,cov-d24-p0.5,cov-d24-nln,cov-d16-f0"


def configs():
    out = []
    for bb in ("dinov2_s14", "efficientnet_b0", "convnext_nano"):
        for lr in (2e-3, 5e-4):
            for ds, prots in PROT.items():
                for p in prots:
                    out.append(dict(exp="e3_head", dataset=ds, protocol=p, backbone=bb, head=HEADS, mode="frozen", epochs=20, lr=lr, variant=VARIANT.get(ds, "rgb"),
                                    eval_every=10, tag=f"e3__{ds}__{p}__{bb}__{{head}}__lr{lr}"))
    return out
