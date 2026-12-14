"""E6: WHY do the variants differ? Controlled ablations on top of E1-E5 (val only; protocols as in E5).
  E6a  head: is the cov gain the second-order statistics, or the projection / LayerNorm / dropped-first-order around it?
       heads: mean | cov-d24-nln (reference) | cov-d24-nln-o1 (same projection + LN, mean of projection instead of covariance) | cov-d24-nln-od (mean+std) | cov-d24-nln-f0 (covariance only, no first-order part).
       frozen backbones (one run, heads are independent) + DINOv2-S under LoRA (separate runs: heads must not share the tuned backbone).
  E6b  LoRA: one factor at a time from the E5 recipe (rank 8, all 12 blocks, lr 3e-4): rank {2, 32}, last blocks {2, 6}, lr {1e-4, 1e-3}; head mean. Which part of the LoRA gain is needed, and where does it hurt (KTH)?"""
PROT = [("DTD", "split1"), ("FMD", "r0"), ("KTH-TIPS2-b", "f0"), ("KTH-TIPS2-b", "f1"), ("Leather", "f0")]
HEADS = ["mean", "cov-d24-nln", "cov-d24-nln-o1", "cov-d24-nln-od", "cov-d24-nln-f0"]
VAR = {"Leather": "gray_norm"}
LORA = {"base": {}, "r2": dict(lora_r=2), "r32": dict(lora_r=32), "last2": dict(lora_last=2), "last6": dict(lora_last=6), "lr1e-4": dict(lr_lora=1e-4), "lr1e-3": dict(lr_lora=1e-3)}


def configs():
    out = []
    for ds, p in PROT:
        v = VAR.get(ds, "rgb")
        for bb in ("dinov2_s14", "efficientnet_b0"):
            out.append(dict(exp="e6_explain", dataset=ds, protocol=p, backbone=bb, head=",".join(HEADS), mode="frozen", epochs=30, variant=v, eval_every=10,
                            tag=f"e6a__{ds}__{p}__{bb}__frozen__{{head}}"))
        for h in HEADS:
            out.append(dict(exp="e6_explain", dataset=ds, protocol=p, backbone="dinov2_s14", head=h, mode="lora", lr_lora=3e-4, epochs=30, variant=v, eval_every=10,
                            tag=f"e6a__{ds}__{p}__dinov2_s14__lora__{h}"))
        for n, kw in LORA.items():
            out.append(dict(exp="e6_explain", dataset=ds, protocol=p, backbone="dinov2_s14", head="mean", mode="lora", **{"lr_lora": 3e-4, **kw}, epochs=30, variant=v, eval_every=10,
                            tag=f"e6b__{ds}__{p}__dinov2_s14__{n}"))
    return out
