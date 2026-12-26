"""Experiment identifiers and numerical design."""
import csv

SCHEDULE_HASH = "aa2bccc22dee24d1021d5b5542be23ff0f4e5b00b7d1e316f853f6d4b9feefb2"
SCALES = (0.5, 1, 2, 0.5, 1, 2, 0.5, 2)
BASE = "baseline_jrngc"
MATCH = "baseline_width37"
CONCAT = "concat_x_only"
REPAIR = "coverage_aligned_raw_chain"
SHORT = "legacy_shortcut_diagnostics_var1"
FULL = "legacy_full_aux_penalty_var1"
VAR3 = "KBS-R1-VAR3-v1"


def check(ok, message):
    if not ok:
        raise ValueError(str(message))


def records(data):
    with (data / "design.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for field in ("data_seed", "model_seed", "future_seed", "T", "K", "hidden",
                      "d_cond", "steps", "test_n", "prediction_params"):
            row[field] = int(row[field])
        row["reg"] = float(row["reg"])
    check(len({r["task"] for r in rows}) == len(rows) == 138, "Expected 138 unique records")
    return rows
