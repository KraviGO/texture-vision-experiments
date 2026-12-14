#!/usr/bin/env python3
"""Build splits/baseline_audit/manifest.csv: one table for the classification datasets with leakage-safe splits.

Datasets: Kylberg, KTH-TIPS2-b, DTD, Leather (PyAFBF has no classes -> not included).
Columns: dataset, path (relative to data/), cls, label_id, group, fold, split, width, height, mode, md5, exclude, note
  group  - leakage unit: Kylberg class+source image, KTH physical sample, Leather md5, DTD image
  fold   - 0..3 for Kylberg/KTH (source image / physical sample a-d: leave-one-out CV), 0..4 for Leather, -1 for DTD
  split  - fixed train/val/test:
           Kylberg, KTH: a,b -> train, c -> val, d -> test (use `fold` for the full 4-fold protocol)
           DTD: official split1; Leather: StratifiedGroupKFold(5) by near-copy cluster (md5 if near_dup.csv is absent), fold 0 -> test, fold 1 -> val, rest -> train
  exclude - True for files whose exact content (md5) also sits in a higher-priority split (train > val > test), and (DTD)
            for val/test files with a near-copy in train (needs splits/baseline_audit/near_dup.csv from sections/01_data/scripts/leakage_check.py);
            filter `exclude == False` before training/evaluating. DTD's official split1 has such cross-split duplicates.
"""
import hashlib
import sys
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "shared" / "src"))
import eda_utils as eu  # noqa: E402

DATA, OUT = ROOT / "data", ROOT / "splits" / "baseline_audit"
SEED = 0
BIG = 1000  # px: images larger than this are flagged (Leather has two 4608x3288 files)


def first_dir(*names):
    for n in names:
        if (DATA / n).exists() and any((DATA / n).rglob("*.*")):
            return DATA / n
    raise FileNotFoundError(f"none of {names} in {DATA}")


def letter_split(letter):
    return {"a": "train", "b": "train", "c": "val", "d": "test"}[letter]


def kylberg():
    d = eu.kylberg_meta(first_dir("kylberg", "archive"))
    d["group"] = d.cls + "-" + d.src
    d["fold"] = d.src.map(lambda x: ord(x) - 97)
    d["split"] = d.src.map(letter_split)
    return d[["path", "cls", "group", "fold", "split"]]


def kth():
    d = eu.kth_meta(first_dir("KTH-TIPS2-b", "kth_tips2b"))
    d["fold"] = d["sample"].map(lambda x: ord(x) - 97)
    d["split"] = d["sample"].map(letter_split)
    return d[["path", "cls", "group", "fold", "split"]]


def dtd():
    d = eu.dtd_meta(DATA / "dtd")
    d = d.assign(group=d.path, fold=-1, split=d["split1"])
    return d[["path", "cls", "group", "fold", "split"]]


def near_dup():
    """splits/baseline_audit/near_dup.csv (from sections/01_data/scripts/leakage_check.py): Leather clusters of near-copies, DTD val/test near-copies of train."""
    f = OUT / "near_dup.csv"
    return pd.read_csv(f) if f.exists() else None


def leather():
    d = eu.leather_meta(DATA / "leather")
    nd = near_dup()
    if nd is not None:  # group = cluster of near-copies (flips/rotations/re-encodes of one photo), not just exact md5
        c = nd[nd.dataset == "Leather"].set_index("path").cluster
        d["group"] = [c[str(Path(p).relative_to(DATA))] for p in d.path]
    skf = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    d["fold"] = -1
    for k, (_, te) in enumerate(skf.split(d, d.cls, d.group)):
        d.loc[d.index[te], "fold"] = k
    d["split"] = d.fold.map(lambda k: "test" if k == 0 else "val" if k == 1 else "train")
    return d[["path", "cls", "group", "fold", "split"]]


def build():
    parts = []
    for name, fn in {"Kylberg": kylberg, "KTH-TIPS2-b": kth, "DTD": dtd, "Leather": leather}.items():
        d = fn().assign(dataset=name)
        d["label_id"] = d.cls.map({c: i for i, c in enumerate(sorted(d.cls.unique()))})
        parts.append(d)
    m = pd.concat(parts, ignore_index=True)
    info = []
    for p in m.path:
        with Image.open(p) as im:
            info.append((im.size[0], im.size[1], im.mode))
    m[["width", "height", "mode"]] = pd.DataFrame(info, index=m.index)
    m["md5"] = [hashlib.md5(Path(p).read_bytes()).hexdigest() for p in m.path]
    m["note"] = ""
    nd = near_dup()
    m.loc[(m.width > BIG) | (m.height > BIG), "note"] = "oversize"
    rank = m.split.map({"train": 0, "val": 1, "test": 2})
    best = rank.groupby([m.dataset, m.md5]).transform("min")  # best split in which this content occurs
    m["exclude"] = rank > best
    m.loc[m.exclude, "note"] = "dup_in_higher_priority_split"
    if nd is not None:  # DTD: official val/test images that have a near-copy in train
        bad = set(nd[(nd.dataset == "DTD") & nd.near_copy_in_train].path)
        rel = m.path.map(lambda p: str(Path(p).relative_to(DATA)))  # paths are still absolute here
        hit = (m.dataset == "DTD") & rel.isin(bad) & ~m.exclude
        m.loc[hit, "note"] = "near_copy_of_train"
        m.loc[hit, "exclude"] = True
    m["path"] = [str(Path(p).relative_to(DATA)) for p in m.path]
    cols = ["dataset", "path", "cls", "label_id", "group", "fold", "split", "width", "height", "mode", "md5", "exclude", "note"]
    return m[cols]


def validate(m):
    ok = True
    for ds, d in m.groupby("dataset"):
        n_raw = int((d.groupby("md5").split.nunique() > 1).sum())
        d = d[~d.exclude]
        leaks = d.groupby("group").split.nunique()
        n_leak = int((leaks > 1).sum()) + int((d.groupby("md5").split.nunique() > 1).sum())
        missing = {s: sorted(set(d.cls) - set(d[d.split == s].cls)) for s in ("train", "val", "test")}
        miss = {s: v for s, v in missing.items() if v}
        dup_paths = int(d.path.duplicated().sum())
        nan_split = int(d.split.isna().sum())
        print(f"{ds:12s} excluded: {int(m[m.dataset == ds].exclude.sum())} (raw cross-split md5 groups: {n_raw}) "
              f"| leaks left (group+md5): {n_leak} | classes missing from a split: {miss or 'none'} "
              f"| duplicate paths: {dup_paths} | unlabeled split: {nan_split}")
        ok &= n_leak == 0 and not miss and dup_paths == 0 and nan_split == 0
        missing_files = [p for p in d.path if not (DATA / p).exists()]
        ok &= not missing_files
        if missing_files:
            print("  missing files:", missing_files[:3])
    return ok


if __name__ == "__main__":
    m = build()
    OUT.mkdir(parents=True, exist_ok=True)
    m.to_csv(OUT / "manifest.csv", index=False)
    summ = m[~m.exclude].pivot_table(index="dataset", columns="split", values="path", aggfunc="count")[["train", "val", "test"]]
    summ["classes"] = m.groupby("dataset").cls.nunique()
    summ["excluded"] = m.groupby("dataset").exclude.sum()
    summ["unique_md5_kept"] = m[~m.exclude].groupby("dataset").md5.nunique()
    summ.to_csv(OUT / "split_summary.csv")
    print(summ, "\n")
    ok = validate(m)
    print("OK" if ok else "VALIDATION FAILED", "->", OUT / "manifest.csv", len(m), "rows")
    sys.exit(0 if ok else 1)
