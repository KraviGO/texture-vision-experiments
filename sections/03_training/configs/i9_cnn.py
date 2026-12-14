"""I9: why does full fine-tuning of EfficientNet-B0 destroy robustness to blur / noise / downscale (R4, docs/reference/research-log.md §11), and what restores it?
Same R4 protocols and recipe as r_robust (head cov-d24-nln, 30 epochs, val only, test sealed); one factor at a time on the CNN fine-tuning:
  fbn        BatchNorm statistics frozen (train-mode BN re-estimates statistics on sharp training crops)
  lr3e5      backbone lr 3x lower (less drift from the ImageNet features)
  llrd       layer-wise lr decay 0.7 (early layers move least)
  deg        training-time degradation (random blur sigma 0.5-3, downscale 0.4-0.8, noise std 0.02-0.12; shared.lt.robust.degrade)
  pdeg       photometric + degradation;  pdeg_fbn = + frozen BN
DINOv2-S (LoRA): deg, pdeg.   References are re-run here (tn_cov, tn_cov_photo, fz_cov) so that all rows also carry `rob_extra` = four perturbations
OUTSIDE the training ranges (blur sigma 4, noise 0.15, downscale 0.3, blur+noise): do the gains transfer beyond the tested values or just fit them?
Criterion (plan §11): mca +>= 3 pp without losing > 1 pp clean accuracy."""
from .common import VARIANT
from .r_robust import R4, TUNED, RECIPES

NEW = {   # name -> extra args (on top of tuned cov recipe)
    "fbn": dict(freeze_bn=True), "lr3e5": dict(lr_bb=3e-5), "llrd": dict(llrd=0.7),
    "deg": dict(degrade=True), "pdeg": dict(photo=True, degrade=True), "pdeg_fbn": dict(photo=True, degrade=True, freeze_bn=True),
}
PLAN = {"efficientnet_b0": ["tn_cov", "tn_cov_photo", "fz_cov"] + list(NEW), "dinov2_s14": ["tn_cov", "tn_cov_photo", "deg", "pdeg"]}


def cfg(bb, rn, ds, p):
    if rn in RECIPES:
        head, tuned, photo = RECIPES[rn]; extra = dict(photo=True) if photo else {}
    else:
        head, tuned, extra = "cov-d24-nln", True, NEW[rn]
    v = VARIANT.get(ds, "rgb")
    return dict(exp="i9_cnn", dataset=ds, protocol=p, backbone=bb, head=head, epochs=30, variant=v, eval_every=10, robust=True, robust_extra=True,
                tag=f"i9__{ds}__{p}__{bb}__{rn}", **{**(TUNED[bb] if tuned else dict(mode="frozen")), **extra})


def configs():
    return [cfg(bb, rn, ds, p) for ds, p in R4 for bb in PLAN for rn in PLAN[bb]]
