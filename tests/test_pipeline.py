import numpy as np
import pandas as pd
import pvlib
import pytest
import torch

from pv_forecast.data import build_samples, chronological_split, hourly_power
from pv_forecast.demo import write_demo
from pv_forecast.metrics import evaluate
from pv_forecast.models import MODELS, count_parameters
from pv_forecast.solar import ALBEDO, clear_sky_poa
from pv_forecast.training import Forecaster, cosine_rate


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    directory = tmp_path_factory.mktemp("demo")
    write_demo(directory, days=20, inverters_per_plant=1)
    return directory


def test_poa_matches_pvlib_isotropic():
    plant = pd.Series(dict(latitude=42.35, longitude=14.4, altitude_m=70,
                           mounting="fixed", tilt_deg=25, azimuth_deg=180))
    times = pd.date_range("2023-06-21", periods=24, freq="h", tz="UTC")
    location = pvlib.location.Location(42.35, 14.4, altitude=70)
    sun, sky = location.get_solarposition(times), location.get_clearsky(times)
    expected = pvlib.irradiance.get_total_irradiance(
        25, 180, sun["apparent_zenith"], sun["azimuth"], sky["dni"], sky["ghi"], sky["dhi"],
        albedo=ALBEDO, model="isotropic")["poa_global"]
    result = clear_sky_poa(times, plant)["poa_clear"]
    np.testing.assert_allclose(result, expected, atol=1e-6)
    assert result.max() > 900 and result.iloc[0] == 0


def test_samples_are_whole_local_days(data):
    samples = build_samples(data, with_power=True)
    assert samples.x.shape == (60, 24, 17)
    assert samples.y.shape == (60, 24)
    first = samples.times[0]
    assert pd.Timestamp(first[0]).hour == 23  # local midnight at UTC+1
    assert (np.diff(first) == np.timedelta64(1, "h")).all()
    midday = samples.features.index("poa_clear")
    assert samples.x[:, 0, midday].max() == 0 and samples.x[:, 12, midday].min() > 0


def test_target_is_hourly_mean_over_nominal(data):
    samples = build_samples(data, with_power=True)
    row = samples.index.iloc[0]
    power = pd.read_csv(data / "power.csv", parse_dates=["time_utc"])
    start = pd.Timestamp(samples.times[0, 12], tz="UTC")
    chosen = power[(power["inverter_id"] == row["inverter_id"]) & (power["time_utc"] >= start)
                   & (power["time_utc"] < start + pd.Timedelta(hours=1))]
    assert len(chosen) == 12
    assert samples.y[0, 12] == pytest.approx(chosen["power_kw"].mean() / row["nominal_kwp"], rel=1e-5)


def test_sparse_hours_are_dropped():
    times = pd.date_range("2023-01-01", periods=24, freq="5min", tz="UTC")
    power = pd.DataFrame({"time_utc": times, "inverter_id": "a", "power_kw": 1.0})
    power.loc[12:19, "power_kw"] = np.nan  # second hour keeps 4 of 12 readings
    assert len(hourly_power(power)) == 1


def test_split_is_chronological_and_covers_every_plant(data):
    parts = chronological_split(build_samples(data, with_power=True))
    assert [len(p.x) for p in parts] == [48, 6, 6]
    for plant in ("corato", "ortona", "modica"):
        days = [p.index.loc[p.index["plant_id"] == plant, "day"] for p in parts]
        assert days[0].max() < days[1].min() and days[1].max() < days[2].min()


@pytest.mark.parametrize("name", MODELS)
def test_model_output_shape(name):
    assert MODELS[name](17)(torch.rand(3, 24, 17)).shape == (3, 24)


def test_transformer_size_is_close_to_paper():
    assert count_parameters(MODELS["trn"](17)) == pytest.approx(3_786_080, rel=0.02)


def test_cosine_rate():
    assert cosine_rate(0, 600) == pytest.approx(1e-6)
    assert cosine_rate(20, 600) == cosine_rate(29, 600) == 1e-2
    assert cosine_rate(599, 600) == pytest.approx(1e-8)


def test_metrics():
    actual, forecast = np.array([[0.0, 10.0]]), np.array([[1.0, 8.0]])
    result = evaluate(actual, forecast, np.array([20.0]))
    assert result["mbe_kw"] == 0.5 and result["mae_kw"] == 1.5
    assert result["mae_percent"] == pytest.approx(7.5) and result["mape_percent"] == 20  # zero hour left out
    assert result["nrmse_percent"] == pytest.approx(100 * np.sqrt(2.5) / 10)


def test_save_load_and_forecast_without_power(data, tmp_path):
    samples = build_samples(data, with_power=True)
    train, validation, _ = chronological_split(samples)
    forecaster = Forecaster("trn", samples.features, samples.features[:5])
    forecaster.fit(train, validation, epochs=2, batch_size=16, log=lambda _: None)
    forecaster.save(tmp_path / "model.pt")
    loaded = Forecaster.load(tmp_path / "model.pt")
    future = build_samples(data, with_power=False, weather_names=loaded.weather_names)
    assert future.y is None
    np.testing.assert_allclose(loaded.predict_kw(future), forecaster.predict_kw(samples), rtol=1e-5)
