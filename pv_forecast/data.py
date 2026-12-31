"""Read the input tables and turn them into (inverter, day) samples of 24 hours."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .solar import clear_sky_poa

HOURS = 24
MIN_READINGS_FRACTION = 0.5  # of the readings expected in an hour
SOLAR_FEATURES = [
    "poa_clear",
    "cos_zenith",
    "cos_aoi",
    "surface_tilt",
    "surface_azimuth_sin",
    "surface_azimuth_cos",
]
CALENDAR_FEATURES = ["hour_sin", "hour_cos", "year_sin", "year_cos"]
INVERTER_FEATURES = ["nominal_kwp", "is_tracking"]
REQUIRED = {
    "plants": [
        "plant_id", "latitude", "longitude", "altitude_m",
        "utc_offset_hours", "mounting", "tilt_deg", "azimuth_deg",
    ],
    "inverters": ["inverter_id", "plant_id", "nominal_kwp"],
    "weather": ["time_utc", "plant_id"],
    "power": ["time_utc", "inverter_id", "power_kw"],
}


@dataclass
class Samples:
    x: np.ndarray  # [samples, 24, features], unscaled
    y: np.ndarray | None  # [samples, 24], power / nominal power; None when forecasting
    index: pd.DataFrame  # plant_id, inverter_id, nominal_kwp, day (local date)
    features: list[str]
    times: np.ndarray  # [samples, 24], start of each hour in UTC

    def subset(self, rows: np.ndarray) -> "Samples":
        return Samples(
            self.x[rows],
            None if self.y is None else self.y[rows],
            self.index.iloc[rows].reset_index(drop=True),
            self.features,
            self.times[rows],
        )


def read_table(directory: Path, name: str) -> pd.DataFrame:
    path = Path(directory) / f"{name}.csv"
    table = pd.read_csv(path, dtype={"plant_id": str, "inverter_id": str})
    missing = [column for column in REQUIRED[name] if column not in table]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if "time_utc" in table:
        table["time_utc"] = pd.to_datetime(table["time_utc"], utc=True)
    return table


def hourly_power(power: pd.DataFrame) -> pd.Series:
    """Average the readings of each hour; hours with too few readings are dropped."""
    power = power.dropna(subset=["power_kw"])
    if power.duplicated(["inverter_id", "time_utc"]).any():
        raise ValueError("power.csv: duplicate (inverter_id, time_utc) rows")
    ordered = power.sort_values(["inverter_id", "time_utc"])
    step = ordered.groupby("inverter_id")["time_utc"].diff().median()
    expected = max(1, round(pd.Timedelta(hours=1) / step))
    hour = power["time_utc"].dt.floor("h")
    grouped = power.groupby(["inverter_id", hour])["power_kw"].agg(["mean", "size"])
    return grouped.loc[grouped["size"] >= MIN_READINGS_FRACTION * expected, "mean"]


def weather_columns(weather: pd.DataFrame) -> list[str]:
    return [column for column in weather if column not in REQUIRED["weather"]]


def plant_features(plant, weather: pd.DataFrame, weather_names: list[str]) -> pd.DataFrame:
    """Hourly features of one plant, indexed by the UTC start of each hour."""
    rows = weather[weather["plant_id"] == plant.plant_id].set_index("time_utc").sort_index()
    if rows.index.has_duplicates:
        raise ValueError(f"weather.csv: duplicate hours for plant {plant.plant_id}")
    if (rows.index != rows.index.floor("h")).any():
        raise ValueError("weather.csv: time_utc must be on the hour")
    frame = rows[weather_names].astype(float)
    # Mid-hour sun position represents the hourly mean better than the hour's start.
    solar = clear_sky_poa(rows.index + pd.Timedelta(minutes=30), plant)
    frame[SOLAR_FEATURES] = solar[SOLAR_FEATURES].to_numpy()

    local = rows.index + pd.Timedelta(hours=plant.utc_offset_hours)
    hour_angle = 2 * np.pi * local.hour / HOURS
    year_angle = 2 * np.pi * local.day_of_year / 365.25
    frame["hour_sin"], frame["hour_cos"] = np.sin(hour_angle), np.cos(hour_angle)
    frame["year_sin"], frame["year_cos"] = np.sin(year_angle), np.cos(year_angle)
    frame["is_tracking"] = float(plant.mounting == "tracking")
    frame["day"] = local.date
    return frame


def build_samples(directory, with_power: bool, weather_names: list[str] | None = None) -> Samples:
    """Build one sample per inverter and complete local day."""
    plants = read_table(directory, "plants")
    inverters = read_table(directory, "inverters")
    weather = read_table(directory, "weather")
    weather_names = weather_names or weather_columns(weather)
    absent = [name for name in weather_names if name not in weather]
    if absent:
        raise ValueError(f"weather.csv: missing variables {absent}")
    unknown = set(inverters["plant_id"]) - set(plants["plant_id"])
    if unknown:
        raise ValueError(f"inverters.csv: unknown plants {sorted(unknown)}")
    if not (inverters["nominal_kwp"] > 0).all():
        raise ValueError("inverters.csv: nominal_kwp must be positive")
    power = hourly_power(read_table(directory, "power")) if with_power else None

    features = weather_names + SOLAR_FEATURES + CALENDAR_FEATURES + INVERTER_FEATURES
    x, y, index, times = [], [], [], []
    for plant in plants.itertuples(index=False):
        frame = plant_features(plant, weather, weather_names)
        for inverter in inverters[inverters["plant_id"] == plant.plant_id].itertuples(index=False):
            table = frame.assign(nominal_kwp=float(inverter.nominal_kwp))
            needed = list(features)
            if with_power:
                if inverter.inverter_id not in power.index.get_level_values(0):
                    raise ValueError(f"power.csv: no usable data for {inverter.inverter_id}")
                table["target"] = power.loc[inverter.inverter_id] / inverter.nominal_kwp
                needed.append("target")
            table = table.dropna(subset=needed)
            for day, hours in table.groupby("day"):
                if len(hours) != HOURS:
                    continue  # incomplete day
                x.append(hours[features].to_numpy(np.float32))
                if with_power:
                    y.append(hours["target"].to_numpy(np.float32))
                times.append(hours.index.tz_localize(None).to_numpy())
                index.append((plant.plant_id, inverter.inverter_id, inverter.nominal_kwp, day))
    if not x:
        raise ValueError("no complete 24-hour day found in the input data")
    return Samples(
        np.stack(x),
        np.stack(y) if with_power else None,
        pd.DataFrame(index, columns=["plant_id", "inverter_id", "nominal_kwp", "day"]),
        features,
        np.stack(times),
    )


def chronological_split(samples: Samples, fractions=(0.8, 0.1)) -> tuple[Samples, Samples, Samples]:
    """80/10/10 split in time order within each plant, so every plant is in each part."""
    parts = np.empty(len(samples.index), dtype=int)
    for _, rows in samples.index.groupby("plant_id"):
        days = np.sort(rows["day"].unique())
        train_end = int(len(days) * fractions[0])
        validation_end = int(len(days) * (fractions[0] + fractions[1]))
        if not 0 < train_end < validation_end < len(days):
            raise ValueError("each plant needs at least 10 complete days")
        position = np.searchsorted(days, rows["day"].to_numpy())
        parts[rows.index] = (position >= train_end).astype(int) + (position >= validation_end)
    return tuple(samples.subset(np.flatnonzero(parts == part)) for part in range(3))
