"""E1: screening of light backbones, frozen backbone, heads trained jointly (mean vs second-order cov) on the same batches. Dev protocols, val only."""
from .common import BIG, VARIANT

LIGHT = ["mobilenetv3_l", "efficientnet_b0", "mobilenetv4_m", "repvit_m1_1", "resnet18", "resnet50", "convnext_nano", "dinov2_s14"]
PROT = {"DTD": ["split1"], "KTH-TIPS2-b": ["f0", "f1"], "FMD": ["r0", "r1"], "Leather": ["f0", "f1"], "GTOS-Mobile": ["official"], "MINC-2500": ["split1"]}


def configs():
    out = []
    for ds, prots in PROT.items():
        for bb in LIGHT + ([] if ds in BIG else ["dinov2_b14"]):
            for p in prots:
                out.append(dict(exp="e1_screen", dataset=ds, protocol=p, backbone=bb, head="mean,cov", mode="frozen", epochs=5 if ds in BIG else 20,
                                train_frac=0.3 if ds in BIG else 1.0, variant=VARIANT.get(ds, "rgb"), eval_every=10))
    return out
