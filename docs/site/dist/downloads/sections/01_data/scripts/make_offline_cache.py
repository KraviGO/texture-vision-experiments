#!/usr/bin/env python3
"""Save everything the EDA notebook needs from `data/` as small CSVs, so it can run on a computer WITHOUT the datasets.

  python sections/01_data/scripts/make_offline_cache.py        # needs data/ ; writes reports/data_audit/offline/*.csv (~3 MB)

Written: meta_<dataset>.csv (one row per file: parsed metadata + width/height/mode; paths relative to data/),
pyafbf_features.csv (labels of the 20000 synthetic textures), pyafbf_stats.csv (image statistics of the 1000-image sample the notebook uses).
Per-image statistics of the other datasets are already in reports/data_audit/image_stats_all.csv (written by the notebook itself).
sections/01_data/reference/eda_source.py switches to these files automatically when data/ is missing (or with EDA_OFFLINE=1).
"""
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "shared" / "src"))
import eda_utils as eu  # noqa: E402

DATA, OUT = ROOT / "data", ROOT / "reports" / "data_audit" / "offline"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 0


def rel(p):
    return str(Path(p).relative_to(DATA))


def with_size(df):
    wh = []
    for p in df.path:
        with Image.open(p) as im:
            wh.append((im.size[0], im.size[1], im.mode))
    df = df.copy()
    df["width"], df["height"], df["mode"] = zip(*wh)
    df["path"] = df.path.map(rel)
    return df


def main():
    kyl = next((DATA / n for n in ("kylberg", "archive") if (DATA / n).exists() and any((DATA / n).rglob("*.*"))), None)
    sets = {"Kylberg": eu.kylberg_meta(kyl) if kyl else pd.DataFrame(),
            "KTH-TIPS2-b": eu.kth_meta(DATA / "KTH-TIPS2-b") if (DATA / "KTH-TIPS2-b").exists() else pd.DataFrame(),
            "DTD": eu.dtd_meta(DATA / "dtd") if (DATA / "dtd").exists() else pd.DataFrame(),
            "Leather": eu.leather_meta(DATA / "leather") if (DATA / "leather").exists() else pd.DataFrame()}
    for k, df in sets.items():
        if not len(df):
            print(f"{k}: no data, skipped"); continue
        df = with_size(df)
        df.to_csv(OUT / f"meta_{k}.csv", index=False)
        print(f"{k}: {len(df)} rows -> reports/data_audit/offline/meta_{k}.csv")
    if (DATA / "pyafbf" / "features.csv").exists():
        pf = eu.pyafbf_meta(DATA / "pyafbf")
        ps = eu.compute_stats(pf.sample(1000, random_state=SEED))          # same call as the notebook (section 11)
        pf.drop(columns="path").to_csv(OUT / "pyafbf_features.csv", index=False)
        ps.drop(columns="path").to_csv(OUT / "pyafbf_stats.csv", index=False)
        print(f"PyAFBF: {len(pf)} labels, {len(ps)} sampled stats")


if __name__ == "__main__":
    main()
