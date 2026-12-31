"""Clear-sky plane-of-array (POA) irradiance, Section 4.1 of the paper.

POA = DNI * cos(AOI) + DHI * (1 + cos(tilt)) / 2 + GHI * albedo * (1 - cos(tilt)) / 2
"""

import numpy as np
import pandas as pd
import pvlib

ALBEDO = 0.2  # not given in the paper; the usual value for ordinary ground
GROUND_COVERAGE_RATIO = 0.35  # not given in the paper; only used for backtracking
MAX_TRACKER_ANGLE = 60.0  # not given in the paper


def clear_sky_poa(times: pd.DatetimeIndex, plant) -> pd.DataFrame:
    """Return modelled irradiance and geometry for each time.

    times: timezone-aware instants.
    plant: row with latitude, longitude, altitude_m, mounting, tilt_deg, azimuth_deg.
        For a tracking plant azimuth_deg is the azimuth of the tracker axis.
    """
    location = pvlib.location.Location(
        plant.latitude, plant.longitude, tz="UTC", altitude=plant.altitude_m
    )
    sun = location.get_solarposition(times)
    sky = location.get_clearsky(times, model="ineichen", solar_position=sun)

    if plant.mounting == "tracking":
        tracker = pvlib.tracking.singleaxis(
            sun["apparent_zenith"],
            sun["azimuth"],
            axis_tilt=0,
            axis_azimuth=plant.azimuth_deg,
            max_angle=MAX_TRACKER_ANGLE,
            backtrack=True,
            gcr=GROUND_COVERAGE_RATIO,
        )
        # The tracker angle is undefined at night; treat it as stowed flat.
        tilt = tracker["surface_tilt"].fillna(0.0)
        azimuth = tracker["surface_azimuth"].fillna(plant.azimuth_deg)
    elif plant.mounting == "fixed":
        tilt = pd.Series(float(plant.tilt_deg), index=times)
        azimuth = pd.Series(float(plant.azimuth_deg), index=times)
    else:
        raise ValueError(f"mounting must be 'fixed' or 'tracking', got {plant.mounting!r}")

    cos_aoi = pvlib.irradiance.aoi_projection(
        tilt, azimuth, sun["apparent_zenith"], sun["azimuth"]
    ).clip(lower=0)
    cos_tilt = np.cos(np.radians(tilt))
    poa = (
        sky["dni"] * cos_aoi
        + sky["dhi"] * (1 + cos_tilt) / 2
        + sky["ghi"] * ALBEDO * (1 - cos_tilt) / 2
    )
    return pd.DataFrame(
        {
            "poa_clear": poa,
            "cos_zenith": np.cos(np.radians(sun["apparent_zenith"])).clip(lower=0),
            "cos_aoi": cos_aoi,
            "surface_tilt": tilt,
            "surface_azimuth_sin": np.sin(np.radians(azimuth)),
            "surface_azimuth_cos": np.cos(np.radians(azimuth)),
        },
        index=times,
    )
