"""Unified data layer: item tables, protocols (train/val/test index sets) and a uint8 256x256 memmap cache for every dataset.

items:     splits/dataset_protocols/<ds>/items.csv   idx, src, label, cls, group
protocols: splits/dataset_protocols/<ds>/protocols.json   {name: {"train": [...], "val": [...], "test": [...]}}  (indices into items)
cache:     artifacts/images/<S>px/<ds>_<S>.u8   NumPy array uint8 (N, S, S, 3); image = short side resized to S, center square crop.

Protocol rule: hyper-parameters are chosen on val only; `test` is read only by final-evaluation code.
"""
import io, json, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATA, SPL = ROOT / "data", ROOT / "splits" / "dataset_protocols"
IMAGE_CACHES = ROOT / "artifacts" / "images"
S = 256
DATASETS = ["DTD", "KTH-TIPS2-b", "FMD", "GTOS-Mobile", "MINC-2500", "Leather", "Kylberg", "KTH-TIPS"]
MAIN = ["DTD", "KTH-TIPS2-b", "FMD", "GTOS-Mobile", "MINC-2500", "Leather"]


# ----------------------------------------------------------------------------- item tables
def _items_dtd():
    root = DATA / "dtd" / "dtd"
    cls = sorted(p.name for p in (root / "images").iterdir() if p.is_dir())
    rows = [(str(p.relative_to(DATA)), c, c) for c in cls for p in sorted((root / "images" / c).glob("*.jpg"))]
    d = pd.DataFrame(rows, columns=["src", "cls", "group"]); d["group"] = d.src
    return d


def _items_kth(sub="KTH-TIPS2-b"):
    rows = []
    for p in sorted((DATA / sub).glob("*/sample_*/*.png")):
        m = p.parent.name.split("_")[1]
        rows.append((str(p.relative_to(DATA)), p.parent.parent.name, p.parent.parent.name + "/" + m))
    return pd.DataFrame(rows, columns=["src", "cls", "group"])


def _items_fmd():
    rows = [(str(p.relative_to(DATA)), p.parent.name, str(p.relative_to(DATA))) for p in sorted((DATA / "fmd" / "image").glob("*/*.jpg"))]
    return pd.DataFrame(rows, columns=["src", "cls", "group"])


def _items_minc():
    cls = [l.strip() for l in open(DATA / "minc-2500" / "categories.txt") if l.strip()]
    rows = [(f"minc-2500/images/{c}/{p.name}", c, p.name) for c in cls for p in sorted((DATA / "minc-2500" / "images" / c).glob("*.jpg"))]
    return pd.DataFrame(rows, columns=["src", "cls", "group"])


def _items_leather():
    base = pd.read_csv(ROOT / "splits" / "baseline_audit" / "manifest.csv"); base = base[base.dataset == "Leather"]
    return pd.DataFrame(dict(src=base.path.values, cls=base.cls.values, group=base.group.astype(str).values, fold=base.fold.values))


def _items_kylberg():
    base = pd.read_csv(ROOT / "splits" / "baseline_audit" / "manifest.csv"); base = base[base.dataset == "Kylberg"]
    return pd.DataFrame(dict(src=base.path.values, cls=base.cls.values, group=base.group.astype(str).values, fold=base.fold.values))


def _items_gtos():
    import pyarrow.parquet as pq
    rows = []
    for f in sorted((DATA / "_hf_gtos" / "data").glob("*.parquet")):
        sp = f.name.split("-")[0]
        t = pq.read_table(f, columns=["image", "label"])
        names = [i["path"] for i in t.column("image").to_pylist()]; labs = t.column("label").to_pylist()
        for i, (n, l) in enumerate(zip(names, labs)):
            m = re.search(r"(sample\d+)", n)
            g = m.group(1) if m else re.sub(r"_frame\d+.*", "", n)
            rows.append((f"parquet:{f.relative_to(DATA)}:{i}", str(l), g, sp))
    d = pd.DataFrame(rows, columns=["src", "cls", "group", "part"])
    return d


# ----------------------------------------------------------------------------- protocols
def _rot_folds(fold, k_n):
    """rotating folds: test = k, val = k+1, train = rest."""
    out = {}
    for k in range(k_n):
        te, va = k, (k + 1) % k_n
        out[f"f{k}"] = dict(train=np.flatnonzero(~np.isin(fold, [te, va])), val=np.flatnonzero(fold == va), test=np.flatnonzero(fold == te))
    return out


def _protocols(ds, d):
    y = d.label.values
    P = {}
    if ds == "DTD":
        root = DATA / "dtd" / "dtd" / "labels"; ix = {s: i for i, s in enumerate(d.src.str.replace("dtd/dtd/images/", "", regex=False))}
        m = pd.read_csv(ROOT / "splits" / "baseline_audit" / "manifest.csv"); excl = set(m[(m.dataset == "DTD") & m.exclude].path)   # 82 exact/near copies across official parts
        for k in range(1, 11):
            P[f"split{k}"] = {p: np.array([ix[l.strip()] for l in open(root / f"{n}{k}.txt") if l.strip() in ix]) for p, n in [("train", "train"), ("val", "val"), ("test", "test")]}
            for p in ("val", "test"):
                P[f"split{k}"][p] = np.array([i for i in P[f"split{k}"][p] if d.src.iloc[i] not in excl])
    elif ds == "KTH-TIPS2-b":
        smp = d.group.str[-1].values; fold = pd.Series(smp).map({"a": 0, "b": 1, "c": 2, "d": 3}).values
        P.update(_rot_folds(fold, 4))
        sc = d.src.str.extract(r"scale_(\d+)")[0].astype(int).values; im = d.src.str.extract(r"_im_(\d+)")[0].astype(int).values
        pose = np.select([np.isin(im, [1, 2, 3, 10]), np.isin(im, [4, 5, 6, 11])], [0, 1], 2)
        for k in range(4):   # R1 scale shift / R2 pose shift: train on two samples, val = third (same condition), test_id = fourth (same condition), test = fourth (shifted condition)
            a_, b_, v_, t_ = k, (k + 1) % 4, (k + 2) % 4, (k + 3) % 4
            tr_s, va_s, te_s = np.isin(fold, [a_, b_]), fold == v_, fold == t_
            for name, c_tr, c_te in [("scl_up", sc <= 4, sc >= 7), ("scl_dn", sc >= 7, sc <= 4)] + [(f"pose{g}", pose != g, pose == g) for g in range(3)]:
                P[f"{name}_{k}"] = dict(train=np.flatnonzero(tr_s & c_tr), val=np.flatnonzero(va_s & c_tr), test_id=np.flatnonzero(te_s & c_tr), test=np.flatnonzero(te_s & c_te))
        for k in range(4):   # standard literature protocol: train on ONE sample, test on the other three (no val: configs fixed beforehand)
            P[f"std{k}"] = dict(train=np.flatnonzero(fold == k), val=np.flatnonzero(fold == (k + 1) % 4)[:0], test=np.flatnonzero(fold != k))
    elif ds == "FMD":
        for k in range(10):
            rng = np.random.default_rng(1000 + k); tr, va, te = [], [], []
            for c in np.unique(y):
                idx = rng.permutation(np.flatnonzero(y == c)); n = len(idx)
                te += list(idx[: n // 2]); va += list(idx[n // 2: n // 2 + n // 10]); tr += list(idx[n // 2 + n // 10:])
            P[f"r{k}"] = dict(train=np.array(sorted(tr)), val=np.array(sorted(va)), test=np.array(sorted(te)))
    elif ds == "GTOS-Mobile":
        trm = (d.part == "train").values
        g = d.group.values; ug = np.array(sorted(set(g[trm]))); rng = np.random.default_rng(7); vg = set(rng.choice(ug, size=max(1, int(0.15 * len(ug))), replace=False))
        isv = np.array([x in vg for x in g]) & trm
        P["official"] = dict(train=np.flatnonzero(trm & ~isv), val=np.flatnonzero(isv), test=np.flatnonzero(~trm))
    elif ds == "MINC-2500":
        ix = {s: i for i, s in enumerate(d.src.str.replace("minc-2500/", "", regex=False))}
        for k in range(1, 6):
            P[f"split{k}"] = {p: np.array([ix[l.strip()] for l in open(DATA / "minc-2500" / "labels" / f"{n}{k}.txt") if l.strip() in ix]) for p, n in [("train", "train"), ("val", "validate"), ("test", "test")]}
    elif ds in ("Leather", "Kylberg"):
        P.update(_rot_folds(d.fold.values, 5 if ds == "Leather" else 4))
        if ds == "Leather":   # R5: per class, train on the darkest 60 % of files (grouped by md5), val next 10 %, test the brightest 30 % ; test_id = held-out dark files
            mm = images(ds); lum = np.array([mm[i].mean() for i in range(len(d))]); g = d.group.values
            gl = pd.Series(lum).groupby(g).mean(); gcls = d.groupby("group").label.first()
            tr, va, te, tid = [], [], [], []
            for c in np.unique(y):
                gs = gl[gcls[gl.index] == c].sort_values().index.values; n = len(gs)
                a_, b_, c_ = gs[: int(.5 * n)], gs[int(.5 * n): int(.6 * n)], gs[int(.7 * n):]
                tr += list(np.flatnonzero(np.isin(g, a_))); va += list(np.flatnonzero(np.isin(g, b_))); te += list(np.flatnonzero(np.isin(g, c_)))
                tid += list(np.flatnonzero(np.isin(g, gs[int(.6 * n): int(.7 * n)])))
            P["dark2light"] = dict(train=np.array(sorted(tr)), val=np.array(sorted(va)), test_id=np.array(sorted(tid)), test=np.array(sorted(te)))
    elif ds == "KTH-TIPS":
        P["all"] = dict(train=np.array([], int), val=np.array([], int), test=np.arange(len(d)))
    return P


def build_items(ds):
    f = {"DTD": _items_dtd, "KTH-TIPS2-b": _items_kth, "KTH-TIPS": lambda: _items_kth("KTH_TIPS") if False else _items_kth_orig(), "FMD": _items_fmd,
         "GTOS-Mobile": _items_gtos, "MINC-2500": _items_minc, "Leather": _items_leather, "Kylberg": _items_kylberg}[ds]
    d = f()
    classes = sorted(d.cls.unique(), key=lambda c: (int(c) if str(c).isdigit() else 0, str(c)))
    d["label"] = d.cls.map({c: i for i, c in enumerate(classes)}).astype(int)
    d.insert(0, "idx", np.arange(len(d)))
    return d


def _items_kth_orig():
    rows = []
    for p in sorted((DATA / "KTH_TIPS").rglob("*.png")) + sorted((DATA / "KTH_TIPS").rglob("*.jpg")):
        rows.append((str(p.relative_to(DATA)), p.parent.name if p.parent.name != "KTH_TIPS" else "unk", p.stem))
    return pd.DataFrame(rows, columns=["src", "cls", "group"])


def save(ds):
    folder = SPL / ds
    folder.mkdir(parents=True, exist_ok=True)
    d = build_items(ds); P = _protocols(ds, d)
    d.to_csv(folder / "items.csv", index=False)
    tmp = folder / "protocols.json.tmp"
    json.dump({k: {p: [int(i) for i in v] for p, v in pr.items()} for k, pr in P.items()}, open(tmp, "w")); tmp.rename(folder / "protocols.json")
    return d


def load(ds):
    d = pd.read_csv(SPL / ds / "items.csv"); P = json.load(open(SPL / ds / "protocols.json"))
    return d, {k: {p: np.array(v, int) for p, v in pr.items()} for k, pr in P.items()}


# ----------------------------------------------------------------------------- image cache
def _square(im, size):
    im = im.convert("RGB"); w, h = im.size; s = size / min(w, h)
    nw, nh = max(size, round(w * s)), max(size, round(h * s))
    if (nw, nh) != (w, h):
        im = im.resize((nw, nh), Image.BICUBIC if s > 1 else Image.LANCZOS)
    l, t = (nw - size) // 2, (nh - size) // 2
    return np.asarray(im.crop((l, t, l + size, t + size)))


def _load_file(args):
    src, size = args
    with Image.open(DATA / src) as im:
        return _square(im, size)


def image_cache_dir(size):
    return IMAGE_CACHES / f"{size}px"


def build_cache(ds, size=S, workers=10):
    cache = image_cache_dir(size)
    out = cache / f"{ds}_{size}.u8"
    meta = cache / f"{ds}_{size}.json"
    d = pd.read_csv(SPL / ds / "items.csv")
    if out.exists() and meta.exists() and json.load(open(meta))["n"] == len(d):
        return
    cache.mkdir(parents=True, exist_ok=True)
    mm = np.lib.format.open_memmap(str(out) + ".tmp.npy", mode="w+", dtype=np.uint8, shape=(len(d), size, size, 3))
    if ds == "GTOS-Mobile":
        import pyarrow.parquet as pq
        pos = 0
        for f in sorted((DATA / "_hf_gtos" / "data").glob("*.parquet")):
            col = pq.read_table(f, columns=["image"]).column("image").to_pylist()
            def dec(b): return _square(Image.open(io.BytesIO(b["bytes"])), size)
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(workers) as ex:
                for i, a in enumerate(ex.map(dec, col)):
                    mm[pos + i] = a
            pos += len(col); print(ds, f.name, pos, flush=True)
    else:
        with ProcessPoolExecutor(workers) as ex:
            for i, a in enumerate(ex.map(_load_file, [(s, size) for s in d.src], chunksize=64)):
                mm[i] = a
                if i % 5000 == 0:
                    print(ds, i, len(d), flush=True)
    mm.flush(); del mm
    Path(str(out) + ".tmp.npy").rename(out)
    json.dump(dict(n=len(d), size=size), open(meta, "w"))


def images(ds, size=S):
    """memmap (N, size, size, 3) uint8 aligned with items.csv (npy header present -> np.load handles it)."""
    return np.load(image_cache_dir(size) / f"{ds}_{size}.u8", mmap_mode="r")


if __name__ == "__main__":
    for ds in (sys.argv[1:] or DATASETS):
        d = save(ds); print(ds, len(d), d.label.nunique(), flush=True)
        build_cache(ds)
