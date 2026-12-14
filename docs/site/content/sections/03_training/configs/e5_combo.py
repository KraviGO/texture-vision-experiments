"""E5: components on top of the best fine-tuning recipes from E2 (dinov2_s14: LoRA lr 3e-4; efficientnet_b0: full FT lr 1e-4): head (mean / cov-d24-nln) x augmentation (none / photometric / scale / both). val only."""
from .common import VARIANT

PROT = [("DTD", "split1"), ("FMD", "r0"), ("KTH-TIPS2-b", "f0"), ("KTH-TIPS2-b", "f1"), ("Leather", "f0")]
REC = {"dinov2_s14": dict(mode="lora", lr_lora=3e-4), "efficientnet_b0": dict(mode="ft", lr_bb=1e-4)}
AUG = {"none": {}, "photo": dict(photo=True), "scale": dict(scale=[0.6, 1.0]), "both": dict(photo=True, scale=[0.6, 1.0])}


def configs():
    out = []
    for bb, rec in REC.items():
        for ds, p in PROT:
            for head in ("mean", "cov-d24-nln"):
                for an, ak in AUG.items():
                    out.append(dict(exp="e5_combo", dataset=ds, protocol=p, backbone=bb, head=head, epochs=30, variant=VARIANT.get(ds, "rgb"), eval_every=10,
                                    tag=f"e5__{ds}__{p}__{bb}__{head}__{an}", **rec, **ak))
    return out
