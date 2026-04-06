from typing import Dict, List

import numpy as np

import model

# Cached seasonal profiles keyed by dataset row index.
_SOLAR_SEASONAL_CACHE: Dict[int, Dict[str, List[float]]] = {}
_WIND_SEASONAL_CACHE: Dict[int, Dict[str, List[float]]] = {}

_SEASONS = ("winter", "spring", "summer", "autumn")


def _ensure_dataset_loaded() -> None:
    """Make sure the core dataset is loaded exactly once."""
    if model.DF is None:
        model.load_dataset()


def _split_into_seasons(series: np.ndarray) -> Dict[str, List[float]]:
    """
    Split a 365‑element daily series into four seasons.

    For simplicity and predictability we use four equal‑length blocks:
    - winter : days 1–91
    - spring : days 92–182
    - summer : days 183–273
    - autumn : days 274–365
    """
    if series.shape[0] != 365:
        raise ValueError("Expected 365 daily values for seasonal split")

    # Use integer slicing; the last slice may be slightly longer due to 365.
    q1 = series[0:91]
    q2 = series[91:182]
    q3 = series[182:273]
    q4 = series[273:365]

    return {
        "winter": q1.tolist(),
        "spring": q2.tolist(),
        "summer": q3.tolist(),
        "autumn": q4.tolist(),
    }


def _synthetic_profile(base: float, seasonal_amplitude: float = 0.2) -> np.ndarray:
    """
    Generate a smooth synthetic 365‑day profile around a base value.

    The real NASA dataset contains detailed temporal structure; on the
    lightweight demo dataset we instead approximate a realistic seasonal
    pattern using a cosine wave plus a small random variation:
    - peak in summer, trough in winter
    - average value equals ``base``
    """
    days = np.arange(365)
    # Cosine wave with period 365 days, shifted so that day ~200 is peak.
    seasonal = np.cos(2 * np.pi * (days - 200) / 365.0)
    seasonal = (seasonal - seasonal.min()) / (seasonal.max() - seasonal.min())
    seasonal = (1.0 - seasonal_amplitude) + seasonal_amplitude * seasonal

    # Light deterministic jitter to avoid perfectly flat lines.
    rng = np.random.default_rng(seed=42)
    noise = rng.normal(loc=1.0, scale=0.02, size=365)

    profile = base * seasonal * noise
    return profile.astype(float)


def _build_caches() -> None:
    """Pre‑compute seasonal profiles for every row in the dataset."""
    global _SOLAR_SEASONAL_CACHE, _WIND_SEASONAL_CACHE

    if _SOLAR_SEASONAL_CACHE and _WIND_SEASONAL_CACHE:
        return

    _ensure_dataset_loaded()
    df = model.DF

    for idx, row in df.iterrows():
        irr = float(row["irradiance"])
        wind = float(row["wind_speed"])

        solar_daily = _synthetic_profile(irr)
        wind_daily = _synthetic_profile(wind, seasonal_amplitude=0.15)

        _SOLAR_SEASONAL_CACHE[int(idx)] = _split_into_seasons(solar_daily)
        _WIND_SEASONAL_CACHE[int(idx)] = _split_into_seasons(wind_daily)


def get_seasonal_data(lat: float, lon: float) -> Dict[str, Dict[str, List[float]]]:
    """
    Return cached seasonal profiles for the site nearest to (lat, lon).

    The values are lightweight daily series that can be plotted on the
    Android client as interactive seasonal graphs without recomputing any
    heavy statistics on every request.
    """
    _build_caches()

    idx = model.get_nearest_index(lat, lon)

    solar = _SOLAR_SEASONAL_CACHE.get(idx)
    wind = _WIND_SEASONAL_CACHE.get(idx)

    if solar is None or wind is None:
        # Fallback – this should not normally trigger once caches are built.
        row = model.get_nearest_data(lat, lon)
        irr = float(row["irradiance"])
        wnd = float(row["wind_speed"])
        solar = _split_into_seasons(_synthetic_profile(irr))
        wind = _split_into_seasons(_synthetic_profile(wnd, seasonal_amplitude=0.15))

    return {
        "solar_seasons": solar,
        "wind_seasons": wind,
    }

