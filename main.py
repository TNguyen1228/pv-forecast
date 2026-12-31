"""Command line: demo-data, train, predict. See README.md for the file formats."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from pv_forecast.data import build_samples, chronological_split, read_table, weather_columns
from pv_forecast.demo import write_demo
from pv_forecast.metrics import evaluate
from pv_forecast.models import MODELS, count_parameters
from pv_forecast.training import BATCH_SIZE, Forecaster


def forecast_table(samples, forecast_kw) -> pd.DataFrame:
    table = samples.index.loc[samples.index.index.repeat(24), ["plant_id", "inverter_id"]]
    table = table.reset_index(drop=True)
    table.insert(0, "time_utc", pd.to_datetime(samples.times.ravel(), utc=True))
    table["forecast_kw"] = forecast_kw.ravel()
    if samples.y is not None:
        table["actual_kw"] = (samples.y * samples.index[["nominal_kwp"]].to_numpy()).ravel()
    return table


def train(args) -> None:
    weather_names = weather_columns(read_table(args.data, "weather"))
    samples = build_samples(args.data, with_power=True)
    parts = chronological_split(samples)
    print("samples (inverter-days) train/validation/test:", *(len(p.x) for p in parts))
    print(f"input [batch, {samples.x.shape[1]}, {samples.x.shape[2]}]; features: {samples.features}")
    args.out.mkdir(parents=True, exist_ok=True)
    forecaster = Forecaster(args.model, samples.features, weather_names)
    parameters = count_parameters(forecaster.model)
    print(f"model {args.model}: {parameters:,} trainable parameters")
    history = forecaster.fit(
        parts[0], parts[1], epochs=args.epochs, batch_size=args.batch_size,
        peak_rate=args.peak_rate, step_rate=args.step_rate, seed=args.seed, device=args.device)
    test = parts[2]
    forecast = forecaster.predict_kw(test)
    nominal = test.index["nominal_kwp"].to_numpy()
    metrics = {"model": args.model, "parameters": parameters,
               **evaluate(test.y * nominal[:, None], forecast, nominal)}
    forecaster.save(args.out / "model.pt")
    pd.DataFrame(history).to_csv(args.out / "history.csv", index=False)
    forecast_table(test, forecast).to_csv(
        args.out / "test_forecast.csv", index=False, float_format="%.3f")
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


def predict(args) -> None:
    forecaster = Forecaster.load(args.model_file)
    samples = build_samples(args.data, with_power=False, weather_names=forecaster.weather_names)
    table = forecast_table(samples, forecaster.predict_kw(samples))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False, float_format="%.3f")
    print(f"wrote {len(table)} hourly forecasts to {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)

    command = commands.add_parser("demo-data", help="write synthetic input tables")
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--days", type=int, default=240)
    command.set_defaults(run=lambda args: write_demo(args.out, args.days))

    command = commands.add_parser("train", help="train, test and save one model")
    command.add_argument("--data", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--model", choices=MODELS, default="trn")
    command.add_argument("--epochs", type=int, help="default: 400 (lr, mlp) or 600 (lstm, trn)")
    command.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    command.add_argument("--peak-rate", type=float, default=1e-2, help="lstm and trn")
    command.add_argument("--step-rate", type=float, default=1e-4, help="lr and mlp")
    command.add_argument("--seed", type=int, default=0)
    command.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    command.set_defaults(run=train)

    command = commands.add_parser("predict", help="forecast from weather only")
    command.add_argument("--data", type=Path, required=True)
    command.add_argument("--model-file", type=Path, required=True)
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(run=predict)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
