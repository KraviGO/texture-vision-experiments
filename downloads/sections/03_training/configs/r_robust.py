"""R1-R6 robustness stage: the same recipes on shift protocols.
  R4/R6  (--robust, evaluated on VAL, test stays sealed): 12 test-time perturbations + KTH-TIPS2-b -> KTH-TIPS transfer. Protocols as in E5.
  R1     KTH-TIPS2-b scale shift: scl_up_k (train scales 2-4, test 7-10) / scl_dn_k (reverse), k = 0..3 (different sample splits).
  R2     KTH-TIPS2-b pose shift: pose{g}_k (train on two pose groups, test on the third), k = 0, 1.
  R5     Leather dark2light: train on the darkest 50 % of files, test on the brightest 30 %; rgb vs gray_norm.
  R3     = KTH f0..f3 (unseen physical sample), already part of the R4 set.
`test_id_acc` = same condition as train (held-out sample), `test_acc` = shifted condition. These shift tests are diagnostics, never used to choose a recipe.
Recipes: 2 backbones x {frozen mean, frozen cov, tuned mean, tuned cov, tuned cov + photometric augmentation}."""
from .common import VARIANT

TUNED = {"dinov2_s14": dict(mode="lora", lr_lora=3e-4), "efficientnet_b0": dict(mode="ft", lr_bb=1e-4)}
RECIPES = {   # name -> (head, tuned?, photo)
    "fz_mean": ("mean", False, False), "fz_cov": ("cov-d24-nln", False, False),
    "tn_mean": ("mean", True, False), "tn_cov": ("cov-d24-nln", True, False), "tn_cov_photo": ("cov-d24-nln", True, True),
}
R4 = [("DTD", "split1"), ("FMD", "r0"), ("KTH-TIPS2-b", "f0"), ("KTH-TIPS2-b", "f1"), ("KTH-TIPS2-b", "f2"), ("KTH-TIPS2-b", "f3"), ("Leather", "f0")]
SHIFT = [("KTH-TIPS2-b", f"{n}_{k}") for k in range(4) for n in ("scl_up", "scl_dn")] + [("KTH-TIPS2-b", f"pose{g}_{k}") for k in (0, 1) for g in range(3)]
R5 = [("Leather", "dark2light", v) for v in ("gray_norm", "rgb")]


def cfg(bb, rn, ds, p, variant, robust):
    head, tuned, photo = RECIPES[rn]
    c = dict(exp="r_robust", dataset=ds, protocol=p, backbone=bb, head=head, epochs=30, variant=variant, eval_every=10,
             tag=f"r__{ds}__{p}__{bb}__{rn}__{variant}", **(TUNED[bb] if tuned else dict(mode="frozen")))
    if photo: c["photo"] = True
    if robust: c["robust"] = True
    return c


def configs():
    out = []
    for ds, p in R4:
        for bb in TUNED:
            for rn in RECIPES: out.append(cfg(bb, rn, ds, p, VARIANT.get(ds, "rgb"), True))
    for ds, p in SHIFT:
        for bb in TUNED:
            for rn in RECIPES: out.append(cfg(bb, rn, ds, p, "rgb", False))
    for ds, p, v in R5:
        for bb in TUNED:
            for rn in RECIPES: out.append(cfg(bb, rn, ds, p, v, False))
    return out
