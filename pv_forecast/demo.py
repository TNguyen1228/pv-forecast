"""Synthetic input tables, only for trying the pipeline without real plant data."""

from pathlib import Path

import numpy as np
import pandas as pd

from .solar import clear_sky_poa

# Mounting, tilt and azimuth follow Table 2; coordinates are approximate town locations.
PLANTS = [
    ("corato", 41.15, 16.41, 230, "tracking", 0, 180),
    ("ortona", 42.35, 14.40, 70, "fixed", 25, 90),
    ("modica", 36.86, 14.76, 300, "fixed", 25, 90),
]


def write_demo(directory, days: int = 240, inverters_per_plant: int = 3, seed: int = 0) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    plants = pd.DataFrame(PLANTS, columns=["plant_id", "latitude", "longitude", "altitude_m",
                                           "mounting", "tilt_deg", "azimuth_deg"])
    plants["utc_offset_hours"] = 1
    # Whole local days: local midnight is 23:00 UTC.
    hours = pd.date_range("2023-02-28 23:00", periods=24 * days, freq="h", tz="UTC")
    fine = pd.date_range(hours[0], periods=24 * 12 * days, freq="5min")
    inverters, weather, power = [], [], []
    for plant in plants.itertuples(index=False):
        # Slowly varying cloudiness (autocorrelated noise squeezed into 0..100 %).
        noise = np.zeros(len(hours))
        for i in range(1, len(hours)):
            noise[i] = 0.95 * noise[i - 1] + rng.normal(0, 0.6)
        cloud = 100 / (1 + np.exp(-(noise - 0.5)))
        solar_hour = (hours.hour + 1).to_numpy()
        season = np.sin(2 * np.pi * (hours.day_of_year.to_numpy() - 110) / 365)
        temperature = 17 + 9 * season + 5 * np.sin(2 * np.pi * (solar_hour - 9) / 24) \
            - 0.03 * cloud + rng.normal(0, 0.7, len(hours))
        weather.append(pd.DataFrame({
            "time_utc": hours, "plant_id": plant.plant_id,
            "temperature_2m": temperature,
            "relative_humidity_2m": np.clip(55 + 0.25 * cloud + rng.normal(0, 5, len(hours)), 5, 100),
            "cloud_cover": np.clip(cloud + rng.normal(0, 6, len(hours)), 0, 100),  # forecast error
            "wind_speed_10m": rng.gamma(2, 1.5, len(hours)),
            "precipitation": np.where(cloud > 85, rng.exponential(0.5, len(hours)), 0),
        }))
        poa = clear_sky_poa(fine, plant)["poa_clear"].to_numpy()
        cloud_fine = np.repeat(cloud, 12)
        temperature_fine = np.repeat(temperature, 12)
        irradiance = poa * (1 - 0.72 * (cloud_fine / 100) ** 2.5)
        cell = temperature_fine + 0.03 * irradiance
        for number in range(1, inverters_per_plant + 1):
            nominal = float(rng.choice([99.8, 128.0, 164.5]))
            inverter_id = f"{plant.plant_id}-{number}"
            inverters.append((inverter_id, plant.plant_id, nominal))
            ideal = nominal * 0.88 * irradiance / 1000 * (1 - 0.004 * (cell - 25))
            output = np.clip(ideal * rng.normal(1, 0.03, len(fine)), 0, nominal)
            power.append(pd.DataFrame({"time_utc": fine, "inverter_id": inverter_id,
                                       "power_kw": output}))
    plants.to_csv(directory / "plants.csv", index=False)
    pd.DataFrame(inverters, columns=["inverter_id", "plant_id", "nominal_kwp"]).to_csv(
        directory / "inverters.csv", index=False)
    pd.concat(weather).to_csv(directory / "weather.csv", index=False, float_format="%.3f")
    pd.concat(power).to_csv(directory / "power.csv", index=False, float_format="%.3f")
