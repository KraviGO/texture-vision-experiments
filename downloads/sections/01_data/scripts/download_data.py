#!/usr/bin/env python3
"""Download / verify Kylberg, KTH-TIPS2-b and DTD into ./data.

Usage:
  python sections/01_data/scripts/download_data.py                 # all three
  python sections/01_data/scripts/download_data.py --only dtd      # kylberg | kth | dtd
  python sections/01_data/scripts/download_data.py --check         # only verify layout
  python sections/01_data/scripts/download_data.py --only kth --url <direct archive url>

Kylberg / KTH links are discovered by scraping the dataset pages (hrefs change
over time); use --url to pass a direct link if scraping fails.
"""
import argparse, re, sys, tarfile, zipfile, urllib.request
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
PAGES = {  # several mirrors: pages move / go down (502, 404)
    "kylberg": ["https://user.it.uu.se/~gusky180/texture/", "https://www.cb.uu.se/~gustaf/texture/",
                "http://www.cb.uu.se/~gustaf/texture/"],
    "kth": ["https://www.csc.kth.se/cvap/databases/kth-tips/download.html",
            "http://www.nada.kth.se/cvap/databases/kth-tips/download.html",
            "https://www.nada.kth.se/cvap/databases/kth-tips/download.html"],
}
ARCHIVE_EXT = (".zip", ".7z", ".tar", ".tar.gz", ".tgz")
KAGGLE = {"kylberg": "phattanunthabarsa/kylberg-texture-dataset",
          "kth": "ag3ntsp1d3rx/kth-tips-2"}  # mirror via kagglehub
# folders the loaders accept; the first one is where this script downloads to
DIRS = {"kylberg": ("kylberg", "archive"), "kth": ("kth_tips2b", "KTH-TIPS2-b"), "dtd": ("dtd",)}
DTD_URL = "https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz"


class _Links(HTMLParser):
    def __init__(self):
        super().__init__(); self.links = []
    def handle_starttag(self, tag, attrs):
        if tag == "a":
            for k, v in attrs:
                if k == "href" and v:
                    self.links.append(v)


def archive_links(name):
    """All archive links found on the dataset pages (tries every mirror, 3 retries each)."""
    import time
    from urllib.parse import urljoin
    found = []
    for page in PAGES[name]:
        for attempt in range(3):
            try:
                html = urllib.request.urlopen(page, timeout=60).read().decode("utf8", "ignore")
            except Exception as e:
                print(f"  {page}: {e}"); time.sleep(2); continue
            p = _Links(); p.feed(html)
            found += [urljoin(page, h) for h in p.links if h.lower().endswith(ARCHIVE_EXT)]
            break
        if found:
            break
    return list(dict.fromkeys(found))


def find_link(name, patterns):
    links = archive_links(name)
    for u in links:
        if all(re.search(x, u, re.I) for x in patterns):
            return u
    raise RuntimeError("no matching archive link; links found: " + (", ".join(links) or "none") +
                       ". Open the page in a browser, copy the link and pass --url")


def download(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print("  already downloaded:", dest); return
    print("  GET", url)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0)); done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk); done += len(chunk)
            if total:
                print(f"\r  {done/1e6:.0f}/{total/1e6:.0f} MB", end="")
    tmp.rename(dest); print()


def extract(archive, out):
    out.mkdir(parents=True, exist_ok=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            z.extractall(out)
    else:
        with tarfile.open(archive) as t:
            t.extractall(out, filter="data")


def _site_ok(name):
    return bool(archive_links(name))


def get_kaggle(name):
    """Download a Kaggle mirror with kagglehub (pip install kagglehub) and copy it into data/."""
    import shutil
    try:
        import kagglehub
    except ImportError:
        raise RuntimeError("pip install kagglehub (and, if asked, set up Kaggle credentials)")
    src = Path(kagglehub.dataset_download(KAGGLE[name]))
    out = DATA / {"kylberg": "kylberg", "kth": "kth_tips2b"}[name]
    if not out.exists():
        shutil.copytree(src, out)
    print(f"[{name}] Kaggle copy in {out}")


def get(name, url=None, source="auto"):
    present = next((DATA / d for d in DIRS[name] if (DATA / d).exists() and any((DATA / d).rglob("*.*"))), None)
    if present:
        print(f"[{name}] data already present in {present}"); return
    out = DATA / DIRS[name][0]
    if name in KAGGLE and (source == "kaggle" or (source == "auto" and not url and not _site_ok(name))):
        return get_kaggle(name)
    if name == "dtd":
        url = url or DTD_URL
    elif name == "kylberg":
        # non-rotated version (~0.9 GB); the rotated one is ~10.7 GB
        url = url or find_link("kylberg", [r"without|no.?rot|norot", r"\.zip$"])
    else:
        url = url or find_link("kth", [r"tips2-?b", r"col"])
    arc = DATA / "_archives" / Path(url).name
    download(url, arc)
    extract(arc, out)
    print(f"[{name}] extracted to {out}")


def check():
    ok = True
    for name, exts in {"kylberg": ("*.png",), "kth": ("*.png", "*.jpg", "*.bmp"), "dtd": ("*.jpg",)}.items():
        counts = {d: sum(len(list((DATA / d).rglob(g))) for g in exts) for d in DIRS[name] if (DATA / d).exists()}
        n = max(counts.values(), default=0)
        where = max(counts, key=counts.get) if counts else "-"
        print(f"{name:8s} {n:6d} files in data/{where}"); ok &= n > 0
    for extra, ext in {"leather": "*.jpg", "pyafbf": "*.png"}.items():  # manually added datasets (Kaggle), optional
        n = len(list((DATA / extra).rglob(ext))) if (DATA / extra).exists() else 0
        print(f"{extra:8s} {n:6d} files in data/{extra} (optional)")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["kylberg", "kth", "dtd"])
    ap.add_argument("--source", choices=["auto", "site", "kaggle"], default="auto",
                    help="kylberg/kth: official site, or Kaggle mirror (auto = site first, Kaggle if the site is unreachable)")
    ap.add_argument("--url"); ap.add_argument("--check", action="store_true")
    ap.add_argument("--list-links", choices=["kylberg", "kth"], help="print archive links found on the page")
    a = ap.parse_args()
    if a.list_links:
        print(*archive_links(a.list_links), sep="\n"); sys.exit(0)
    if not a.check:
        for n in ([a.only] if a.only else ["dtd", "kth", "kylberg"]):
            try:
                get(n, a.url, a.source)
            except Exception as e:
                print(f"[{n}] FAILED: {e}\n  -> download manually, see README", file=sys.stderr)
    sys.exit(0 if check() else 1)
