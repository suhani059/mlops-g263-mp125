import pytest
from fastapi.testclient import TestClient
from app.main import app

GOOD = {
    "route_km": 12.5,
    "stops": 30,
    "passengers": 45,
    "hour": 8,
    "temp_c": 31.0,
    "driver_exp_yr": 6,
    "weather": "rain",
    "depot_zone": "North"
}


@pytest.mark.parametrize("field,value", [
    ("hour", 24),
    ("weather", "snow"),
    ("depot_zone", "West"),
])
def test_invalid_input_rejected(field, value):
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json={**GOOD, field: value}
        )
        assert response.status_code == 422