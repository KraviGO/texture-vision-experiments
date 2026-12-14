"""Protocol lists and per-dataset defaults shared by the experiment definitions."""
# protocols used for development (val-based decisions): all rotations for the group-limited datasets, first splits for the big ones
DEV = {
    "DTD": ["split1", "split2", "split3"],
    "KTH-TIPS2-b": ["f0", "f1", "f2", "f3"],
    "FMD": ["r0", "r1", "r2"],
    "GTOS-Mobile": ["official"],
    "MINC-2500": ["split1"],
    "Leather": ["f0", "f1", "f2", "f3", "f4"],
}
FINAL = {
    "DTD": [f"split{k}" for k in range(1, 11)],
    "KTH-TIPS2-b": ["f0", "f1", "f2", "f3"],
    "FMD": [f"r{k}" for k in range(10)],
    "GTOS-Mobile": ["official"],
    "MINC-2500": [f"split{k}" for k in range(1, 6)],
    "Leather": ["f0", "f1", "f2", "f3", "f4"],
}
BIG = {"GTOS-Mobile", "MINC-2500"}
VARIANT = {"Leather": "gray_norm"}   # main Leather input: colour removed (colour alone gives 0.97 -> shortcut)


def frozen_epochs(ds):
    return 6 if ds in BIG else 30
