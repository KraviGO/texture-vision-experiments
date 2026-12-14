#!/usr/bin/env python3
"""I9 (runs/i9_cnn/metrics.jsonl) -> reports/I9_RESULTS.md. Needs only numpy + pandas. Val only (sealed test never read); one seed, differences < ~2 pp are noise.

  python sections/03_training/scripts/analyze_i9.py

mca = mean accuracy over the 12 R4 corruptions; extra = mean accuracy over 4 perturbations outside the training-degradation ranges.
Criterion (docs/reference/research-log.md section 11): a measure helps if mca rises >= 3 pp over `tn_cov` while clean accuracy drops <= 1 pp.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from shared.lt import report as R  # noqa: E402
from shared.lt.run_paths import run_log  # noqa: E402

ORDER = ["fz_cov", "tn_cov", "tn_cov_photo", "fbn", "lr3e5", "llrd", "deg", "pdeg", "pdeg_fbn"]
NOTE = {"fz_cov": "frozen (reference)", "tn_cov": "FT, как в R4", "tn_cov_photo": "FT + photo", "fbn": "FT + замороженный BN", "lr3e5": "FT, lr 3e-5", "llrd": "FT + LLRD 0.7",
        "deg": "FT + blur/down/noise", "pdeg": "FT + photo + blur/down/noise", "pdeg_fbn": "pdeg + замороженный BN"}


def md(df, nd=1):
    d = df.reset_index()
    for c in d.columns:
        if d[c].dtype.kind == "f": d[c] = d[c].map(lambda x: "" if pd.isna(x) else f"{x:.{nd}f}")
    d = d.fillna("").astype(str)
    return "\n".join(["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)] + ["| " + " | ".join(r) + " |" for r in d.values])


def main():
    if not run_log("i9_cnn").exists(): sys.exit("runs/i9_cnn/metrics.jsonl not found")
    d = R.load("i9_cnn"); d["recipe"] = d.tag.str.split("__").str[-1]; d["key"] = d.dataset.str[:4] + "/" + d.protocol
    cor = list(next(iter(d.rob)).keys()); ext = list(next(iter(d.rob_extra)).keys())
    for c in cor: d[c] = d.rob.map(lambda x: x[c])
    for c in ext: d[c] = d.rob_extra.map(lambda x: x[c])
    d["clean"] = d.rob_clean; d["mca"] = d[cor].mean(axis=1); d["extra"] = d[ext].mean(axis=1)
    out = ["# I9: что возвращает устойчивость EfficientNet-B0 после дообучения\n",
           f"Сгенерировано `sections/03_training/scripts/analyze_i9.py` из `runs/i9_cnn/metrics.jsonl` ({len(d)} запусков, 7 протоколов R4, val). `clean` — без искажений, `mca` — среднее по 12 искажениям R4, "
           "`extra` — среднее по 4 возмущениям ВНЕ диапазона обучающей деградации (blur σ=4, noise 0.15, downscale ×0.3, blur σ=2+noise 0.05). Все числа в %, один seed.\n"]
    for bb in d.backbone.unique():
        s = d[d.backbone == bb]
        g = s.groupby("recipe")[["clean", "mca", "extra"] + cor + ext].mean() * 100
        g = g.reindex([r for r in ORDER if r in g.index])
        base = g.loc["tn_cov"]
        t = pd.DataFrame({"описание": [NOTE[r] for r in g.index], "clean": g.clean, "mca": g.mca, "extra": g.extra,
                          "Δclean vs tn_cov": g.clean - base.clean, "Δmca vs tn_cov": g.mca - base.mca, "Δextra vs tn_cov": g.extra - base.extra,
                          "n": s.groupby("recipe").size().reindex(g.index)}, index=g.index).rename_axis("рецепт")
        t["критерий"] = np.where((t["Δmca vs tn_cov"] >= 3) & (t["Δclean vs tn_cov"] >= -1), "✔", np.where(t.index == "tn_cov", "—", "✘"))
        out += [f"## {bb}\n", md(t), ""]
        drop = pd.DataFrame({c: g.clean - g[c] for c in cor + ext}).T   # drop in pp per corruption
        out += ["Падение accuracy, п.п. (clean − искажённая):\n", md(drop[[r for r in ORDER if r in drop.columns]]), ""]
        piv = s.pivot_table(index="recipe", columns="key", values="mca") * 100
        out += ["mca по протоколам:\n", md(piv.reindex([r for r in ORDER if r in piv.index])), ""]
    (ROOT / "reports" / "training" / "I9_RESULTS.md").write_text("\n".join(out) + "\n")
    print("reports/training/I9_RESULTS.md written,", len(d), "runs")


if __name__ == "__main__":
    main()
