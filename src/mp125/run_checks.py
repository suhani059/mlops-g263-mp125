
"""Run all seven checks and print/save the result.

Usage: python -m mp125.run_checks
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

from mp125 import data_checks as dc


def main(params_path="params.yaml"):
    params_file = Path(params_path)

    with params_file.open("r", encoding="utf-8") as file:
        params = yaml.safe_load(file)

    data = params["data"]
    checks = params["checks"]

    train_path = Path(data["raw_train"])
    holdout_path = Path(data["raw_holdout"])

    train = pd.read_csv(train_path)
    holdout = pd.read_csv(holdout_path)

    sha = hashlib.sha256(train_path.read_bytes()).hexdigest()

    results = {
        "data_sha256": sha,
        "leaking_column": dc.check_leaking_column(
            train, holdout, data["target"]
        ),
        "unit_mixup": dc.check_unit_mixup(
            train,
            data["group_col"],
            data["target"],
            checks["unit_factors"],
            checks["unit_tolerance"],
        ),
        "sentinel_value": dc.check_sentinel(
            train, checks["sentinel_candidates"]
        ),
        "duplicate_rows": dc.check_duplicates(train),
        "stuck_sensor": dc.check_stuck_sensor(
            train, data["date_col"], checks["stuck_min_run"]
        ),
        "target_typos": dc.check_target_typos(
            train, data["target"], checks["typo_gap_ratio"]
        ),
        "spelling_variants": dc.check_spelling(train),
    }

    output = json.dumps(results, indent=2, default=str)
    print(output)

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    output_path = reports_dir / "data_checks.json"
    output_path.write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
