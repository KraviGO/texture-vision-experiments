#!/usr/bin/env python3
"""Build sections/01_data/reference/01_eda_textures.ipynb from sections/01_data/reference/eda_source.py (# %% cells) without nbformat."""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
src = (ROOT / "sections" / "01_data" / "reference" / "eda_source.py").read_text()
parts = re.split(r"^# %%(.*)$", src, flags=re.M)
cells = []
for i, (hdr, body) in enumerate(zip(parts[1::2], parts[2::2])):
    body = body.strip("\n")
    if "[markdown]" in hdr:
        text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines())
        cells.append({"cell_type": "markdown", "id": f"cell-{i}", "metadata": {}, "source": text.splitlines(True)})
    else:
        cells.append({"cell_type": "code", "id": f"cell-{i}", "metadata": {}, "execution_count": None, "outputs": [],
                      "source": body.splitlines(True)})
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "sections" / "01_data" / "reference" / "01_eda_textures.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print("written", out, len(cells), "cells")
