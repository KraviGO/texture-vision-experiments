#!/usr/bin/env python3
"""Build 448 px caches (short side -> 448, centre square) for the frozen-feature bench (docs/reference/research-log.md section 14). Output goes to artifacts/images/448px/ (re-computable)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from shared.lt import data as D  # noqa: E402

for ds in sys.argv[1:] or ["FMD", "KTH-TIPS", "Leather", "KTH-TIPS2-b", "DTD", "Kylberg"]:
    D.build_cache(ds, size=448, workers=10); print("done", ds, flush=True)
