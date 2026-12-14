"""E4: does domain pre-training (poolB: KTH-TIPS2-b, KTH-TIPS, GTOS-Mobile, MINC-2500, Kylberg, SYNTH) help on the DISJOINT group A (DTD, FMD, Leather)? frozen backbone, val only."""
from shared.lt.checkpoints import E4, checkpoint_path

from .common import VARIANT

PROT = {"DTD": ["split1", "split2", "split3"], "FMD": ["r0", "r1", "r2"], "Leather": ["f0", "f1", "f2"]}
INITS = {"efficientnet_b0": "poolB__efficientnet_b0__cov1.0_sta0.5", "dinov2_s14": "poolB__dinov2_s14__cov1.0_sta0.5"}
HEADS = "mean,cov-d24-nln,cov"   # `cov` = d48 head: the shape of the pre-trained projections, so `pre_proj` can initialise it (d24 cannot); `pre` is its control


def configs():
    out = []
    for bb, init in INITS.items():
        if not checkpoint_path(E4, f"{init}.pt").is_file(): continue
        for ds, prots in PROT.items():
            for p in prots:
                for name, kw in (("base", {}), ("pre", dict(init=init)), ("pre_proj", dict(init=init, init_proj=True))):
                    out.append(dict(exp="e4_pre", dataset=ds, protocol=p, backbone=bb, head=HEADS, mode="frozen", epochs=20, variant=VARIANT.get(ds, "rgb"), eval_every=10,
                                    tag=f"e4__{ds}__{p}__{bb}__{{head}}__{name}", **kw))
    return out
