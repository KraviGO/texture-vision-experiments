"""Storage paths for model weights and experiment checkpoints."""

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = ROOT / "checkpoints"
PRETRAINED = CHECKPOINTS / "pretrained"
E4 = CHECKPOINTS / "e4_pretrain"
T1 = CHECKPOINTS / "t1_finetune"
T2 = CHECKPOINTS / "t2_distill"
WISE = CHECKPOINTS / "wise"

LEGACY_DISTILL = ROOT / "distill"
LEGACY_FOLDERS = {E4: ROOT / "pretrain", T1: LEGACY_DISTILL / "t1",
                  T2: LEGACY_DISTILL / "t2", WISE: LEGACY_DISTILL / "wise"}


def checkpoint_path(folder, filename):
    """Prefer the organized path while allowing files copied from an older checkout."""
    path = folder / filename
    candidates = (path, LEGACY_FOLDERS[folder] / filename)
    if folder != E4:
        candidates += (LEGACY_DISTILL / filename,)
    return next((candidate for candidate in candidates if candidate.is_file()), path)


def checkpoint_files(name):
    """Return the metadata and weights for the name after the bench's D_ prefix."""
    run = re.sub(r"_s\d+$", "", name)
    matches = []
    families = (T1, T2, WISE)
    for folder in families:
        metadata, weights = folder / f"{run}.json", folder / f"{name}.pt"
        if metadata.is_file() and weights.is_file():
            matches.append((metadata, weights))
    if len(matches) == 1:
        return matches[0]
    if matches:
        raise ValueError(f"Checkpoint {name!r} exists in more than one folder under {CHECKPOINTS}")

    older_folders = [LEGACY_FOLDERS[family] for family in families] + [LEGACY_DISTILL]
    for folder in older_folders:
        metadata, weights = folder / f"{run}.json", folder / f"{name}.pt"
        if metadata.is_file() and weights.is_file():
            return metadata, weights
    raise FileNotFoundError(f"No matching metadata and weights for checkpoint {name!r} under {CHECKPOINTS}")
