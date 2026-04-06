from typing import Dict


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    """Clamp a numeric value into the inclusive [low, high] range."""
    return max(low, min(high, value))


def _relative_score(value: float, avg: float, spread: float) -> float:
    """
    Map a physical quantity to a 0–100 score using a simple relative scale.

    The intent is explainability, not perfect physical accuracy:
    - values around the long‑term average map near 50
    - values ~2 * ``spread`` above average map near 100
    - values ~2 * ``spread`` below average map near 0
    """
    if spread <= 0:
        return 50.0

    z = (value - avg) / (2.0 * spread)
    score = 50.0 + 50.0 * z
    return round(_clamp(score), 1)


def compute_score_breakdown(
    irradiance: float,
    wind_speed: float,
    stability: float,
    temperature: float,
    humidity: float,
    avg_irradiance: float,
    avg_wind_speed: float,
    std_irradiance: float,
    std_wind_speed: float,
) -> Dict[str, float]:
    """
    Compute an explainable score breakdown for a single site.

    These component scores are designed to be:
    - normalized to a 0–100 range
    - monotonic with respect to the underlying variable
    - straightforward to explain to end‑users
    """

    # Higher irradiance relative to the long‑term mean is better for solar.
    irradiance_score = _relative_score(
        value=irradiance,
        avg=avg_irradiance,
        spread=max(std_irradiance, 0.1),
    )

    # Higher wind speed relative to the long‑term mean is better for wind.
    wind_speed_score = _relative_score(
        value=wind_speed,
        avg=avg_wind_speed,
        spread=max(std_wind_speed, 0.1),
    )

    # Stability is already a unit‑less index in [0, 1]; scale to [0, 100].
    stability_score = round(_clamp(stability * 100.0), 1)

    # Temperatures near 25 °C are considered ideal for PV derating.
    # Each degree away from 25 °C reduces the score linearly.
    temp_delta = abs(temperature - 25.0)
    temperature_score = round(_clamp(100.0 - 3.0 * temp_delta), 1)

    # Moderate humidity (~40–70 %) is ideal for both PV soiling and wind gear.
    # Values far outside this band are penalized.
    if humidity <= 40.0:
        humidity_score = 70.0 - (40.0 - humidity) * 1.0
    elif humidity <= 70.0:
        humidity_score = 100.0 - abs(55.0 - humidity) * 1.0
    else:
        humidity_score = 70.0 - (humidity - 70.0) * 1.0
    humidity_score = round(_clamp(humidity_score), 1)

    return {
        "irradiance_score": irradiance_score,
        "wind_speed_score": wind_speed_score,
        "stability_score": stability_score,
        "temperature_score": temperature_score,
        "humidity_score": humidity_score,
    }


def build_score_reason(
    recommendation: str,
    irradiance: float,
    wind_speed: float,
    stability: float,
    temperature: float,
    humidity: float,
) -> str:
    """
    Construct a short, human‑readable explanation for the recommendation.

    The wording is intentionally high‑level so that it remains valid even
    as the underlying ML model is improved, while still referencing the
    same physical quantities that are shown in the score breakdown.
    """

    base_parts = []

    base_parts.append(
        f"average solar irradiation of {irradiance:.1f} kWh/m²/day"
    )
    base_parts.append(f"average wind speed of {wind_speed:.1f} m/s")

    if stability >= 0.85:
        stability_text = "highly stable yearly weather pattern"
    elif stability >= 0.75:
        stability_text = "stable yearly weather pattern"
    else:
        stability_text = "moderately varying weather pattern"

    temp_text = f"typical temperature around {temperature:.1f} °C"
    humidity_text = f"relative humidity near {humidity:.0f} %"

    if recommendation.lower() == "solar":
        reason = (
            "Solar is recommended because the location has "
            f"{base_parts[0]} and {stability_text}, while "
            f"wind potential ({base_parts[1]}) is moderate. "
            f"This, combined with {temp_text} and {humidity_text}, "
            "favours photovoltaic generation."
        )
    elif recommendation.lower() == "wind":
        reason = (
            "Wind is recommended because the location shows "
            f"{base_parts[1]} and {stability_text}, while "
            f"solar resource ({base_parts[0]}) is comparatively lower. "
            f"{temp_text} and {humidity_text} are also compatible with "
            "reliable turbine operation."
        )
    else:
        reason = (
            "A hybrid solar‑wind system is recommended because the site has "
            f"{base_parts[0]} and {base_parts[1]}, along with a {stability_text}. "
            f"{temp_text} and {humidity_text} support using both resources "
            "to balance seasonal variability."
        )

    return reason

