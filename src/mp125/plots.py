"""Generate graphs from saved monitoring results."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


def generate_plots():
    report = Path("reports/monitoring.json")
    data = json.loads(report.read_text(encoding="utf-8"))

    output = Path("reports/figures")
    output.mkdir(parents=True, exist_ok=True)

    # PSI data drift graph
    psi = data["psi"]

    plt.figure(figsize=(10, 5))
    plt.bar(psi.keys(), psi.values(), color="steelblue")
    plt.title("Data Drift - PSI by Feature")
    plt.xlabel("Features")
    plt.ylabel("PSI Score")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(output / "psi_by_feature.png", dpi=150)
    plt.close()

    # MAE by depot graph
    mae = data["mae_by_group"]

    plt.figure(figsize=(7, 5))
    plt.bar(mae.keys(), mae.values(), color="orange")
    plt.title("Prediction Error by Depot")
    plt.xlabel("Depot Zone")
    plt.ylabel("MAE (minutes)")
    plt.tight_layout()
    plt.savefig(output / "mae_by_depot.png", dpi=150)
    plt.close()

    print("Both graphs saved successfully in reports/figures")


if __name__ == "__main__":
    generate_plots()