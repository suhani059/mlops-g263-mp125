import pandas as pd
import pytest

from mp125.validate import validate_columns, REQUIRED_COLUMNS


def test_valid_columns():
    df = pd.DataFrame(columns=REQUIRED_COLUMNS + ["delay_min"])
    assert validate_columns(df) is True


def test_missing_column():
    columns = [c for c in REQUIRED_COLUMNS if c != "hour"]
    df = pd.DataFrame(columns=columns + ["delay_min"])

    with pytest.raises(ValueError, match="hour"):
        validate_columns(df)


def test_holdout_without_target():
    df = pd.DataFrame(columns=REQUIRED_COLUMNS)
    assert validate_columns(df, require_target=False) is True