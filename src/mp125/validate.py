"""Validate required columns in MP125 datasets."""

from mp125.cleaning import FEATURES

REQUIRED_COLUMNS = ["record_id", "date"] + FEATURES


def validate_columns(df, require_target=True):
    """Check whether all required dataset columns are present."""
    required = REQUIRED_COLUMNS.copy()

    if require_target:
        required.append("delay_min")

    missing = sorted(set(required) - set(df.columns))

    if missing:
        raise ValueError(
            f"Missing required columns: {', '.join(missing)}"
        )

    return True