import numpy as np
import pandas as pd

from mp125 import cleaning as cl
from tests.test_cleaning import dirty, PARAMS


def test_text_normalization():
    df = pd.DataFrame({
        "weather": [" Rain ", "CLEAR", "fog."],
        "depot_zone": [" north ", "SOUTH", "east"]
    })

    out = cl.clean_text_columns(df)

    assert out["weather"].tolist() == ["rain", "clear", "fog"]
    assert out["depot_zone"].tolist() == ["North", "South", "East"]


def test_median_ignores_missing_values():
    df = pd.DataFrame({
        col: [10.0, 20.0, np.nan, 30.0]
        for col in cl.NUMERIC
    })

    fill = cl.fit_fill_values(df)

    assert all(value == 20.0 for value in fill.values())


def test_cleaning_preserves_original_data():
    raw = dirty()
    original = raw.copy(deep=True)

    cl.clean_train(raw, PARAMS)

    pd.testing.assert_frame_equal(raw, original)