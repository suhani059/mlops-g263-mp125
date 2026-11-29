import joblib
import pandas as pd


def test_committed_model_loads_and_predicts():
    bundle = joblib.load("models/model.joblib")

    row = pd.DataFrame([{
        "route_km": 12.5,
        "stops": 30,
        "passengers": 45,
        "hour": 8,
        "temp_c": 31.0,
        "driver_exp_yr": 6.0,
        "weather": "rain",
        "depot_zone": "North"
    }])

    pred = bundle["model"].predict(row)[0]

    assert 0 < pred < 100
    assert bundle["version"] in (1, 2)