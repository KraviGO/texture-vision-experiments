"""Paths shared by the experiment runner and report tools."""

from pathlib import Path


RUNS = Path(__file__).resolve().parents[2] / "runs"


def run_log(exp):
    return RUNS / exp / "metrics.jsonl"


def predictions_dir(exp):
    return RUNS / exp / "predictions"
