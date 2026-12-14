"""T3: final TEST evaluation of frozen-feature pipelines (docs/reference/research-log.md section 14). Run ONCE, after the configuration was fixed on val.

Fit on train + val of every protocol, evaluate on its test part. Protocols:
  DTD split1-10, FMD r0-r9, KTH-TIPS2-b f0-f3 (train+val = 3 physical samples per class, test = the 4th: the literature '3 train / 1 test' protocol)
  and std0-3 (train on 1 sample, test on the other 3), Leather f0-f4 (gray_norm), MINC-2500 split1-5 and GTOS-Mobile official on the FULL data.
Pipelines are given as  name=bb|views|res|spec|clf  (views joined by '+' are averaged, view groups joined by '&' are concatenated - e.g. 'c&q' (S12);
several resolutions joined by '/' are concatenated; every concatenated block is z-scored and scaled by 1/sqrt(dim)).

  python -m shared.lt.final --pipe "ours_d3sp=dinov3_sp16|c+q|224|all:mean+std+cov|ridge" "probe_d3sp=dinov3_sp16|c|224|last4:cls+mean|lr" ...
Results: reports/final_test/results.csv (one row per pipeline x protocol) + per-image predictions reports/final_test/preds/<pipe>__<ds>__<protocol>.npy
"""
import argparse, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import data as D
from . import fbench as B

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "reports" / "final_test"
FINAL = {"DTD": [f"split{i}" for i in range(1, 11)], "FMD": [f"r{i}" for i in range(10)], "KTH-TIPS2-b": [f"f{i}" for i in range(4)] + [f"std{i}" for i in range(4)],
         "Leather": [f"f{i}" for i in range(5)], "MINC-2500": [f"split{i}" for i in range(1, 6)], "GTOS-Mobile": ["official"]}
FULL = {"MINC-2500": "MINC-2500@full", "GTOS-Mobile": "GTOS-Mobile@full"}


def final_protocols(ds):
    _, pr = D.load(ds)
    return {p: (np.concatenate([pr[p]["train"], pr[p]["val"]]).astype(int), np.asarray(pr[p]["test"], int)) for p in FINAL[ds]}


def features(bb, ds, views, res_list, spec):
    """Concatenate (block-normalised) features over resolutions and view groups; rows = all items of the dataset. views: list of groups, each a list of views."""
    name = FULL.get(ds, ds); blocks = []; nb = len(res_list) * len(views)
    for r in res_list:
        for group in views:
            for v in group:
                B.extract(bb, name, r, (v,), enc="both" if ("cov" in spec or "rae" in spec) else False)
            X, sel, ks = B.load_feats(bb, name, r, tuple(group), keys=B.keysel(spec))
            assert (sel == np.arange(len(sel))).all() and ks
            X = X.astype(np.float32, copy=False)
            if nb > 1:   # in place: full GTOS-Mobile with two 8.4k-dim blocks is ~7 GB
                mu, sd = X.mean(0), X.std(0); X -= mu; X /= (sd + 1e-6) * np.sqrt(X.shape[1])
            blocks.append(X)
    if len(blocks) == 1: return blocks[0]
    out = np.empty((len(blocks[0]), sum(b.shape[1] for b in blocks)), np.float32); c = 0
    for i in range(len(blocks)): w = blocks[i].shape[1]; out[:, c:c + w] = blocks[i]; blocks[i] = None; c += w
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pipe", nargs="+", required=True); ap.add_argument("--ds", nargs="+", default=list(FINAL))
    a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True); (OUT / "preds").mkdir(exist_ok=True)
    f = OUT / "results.csv"; old = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["pipe", "ds", "protocol"])
    done = set(zip(old["pipe"], old["ds"], old["protocol"]))
    for spec_ in a.pipe:
        name, cfg = spec_.split("=", 1); bb, views, res, spec, clf = cfg.split("|")
        vstr = views; views = [g.split("+") for g in views.split("&")]; res_list = [int(r) for r in res.split("/")]
        for ds in a.ds:
            todo = [p for p in FINAL[ds] if (name, ds, p) not in done]
            if not todo: continue
            t0 = time.time(); X = features(bb, ds, views, res_list, spec)
            it, _ = D.load(ds); yn = it.label.values; K = int(yn.max()) + 1; big = len(X) > 30000
            y = torch.from_numpy(yn).long().to(B.DEV); Xt = None if (big and clf == "ridge") else torch.from_numpy(X).to(B.DEV)
            rows = []
            for p, (tr, te) in final_protocols(ds).items():
                if p not in todo: continue
                if Xt is None: pred = B.ridge_stream(X, yn, tr, te, K)   # full MINC / GTOS: the feature matrix does not fit the GPU several times
                else: pred = B.CLF[clf](Xt[tr], y[tr], Xt[te], K).cpu().numpy()
                acc = float((pred == yn[te]).mean()); np.save(OUT / "preds" / f"{name}__{ds}__{p}.npy", pred)
                rows.append(dict(pipe=name, bb=bb, views=vstr, res=res, spec=spec, clf=clf, ds=ds, protocol=p, acc=acc, n_test=len(te), dim=X.shape[1]))
            pd.concat([pd.read_csv(f) if f.exists() else pd.DataFrame(), pd.DataFrame(rows)]).to_csv(f, index=False)
            print(f"{name} {ds}: " + " ".join(f"{r['protocol']}={100 * r['acc']:.1f}" for r in rows) + f"  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
