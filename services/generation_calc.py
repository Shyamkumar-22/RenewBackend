from typing import Dict

import numpy as np

import model

# Physical constants / assumptions for engineering estimates.
PANEL_AREA_M2 = 1.7          # m² per panel
PANEL_EFFICIENCY = 0.18      # 18 % DC efficiency
AIR_DENSITY = 1.225          # kg/m³ at sea level
ROTOR_DIAMETER_M = 50.0      # m
TURBINE_EFFICIENCY = 0.4     # 40 % mechanical‑to‑electric
HOURS_PER_YEAR = 24 * 365

# Approximate grid emission factor: 0.7 kg CO₂ per kWh.
CO2_TONS_PER_KWH = 0.0007


def _ensure_dataset_loaded() -> None:
    if model.DF is None:
        model.load_dataset()


def estimate_generation(
    lat: float,
    lon: float,
    solar_panels: int,
    wind_turbines: int,
) -> Dict[str, float]:
    """
    Estimate yearly energy yield for configurable solar and wind capacity.

    Solar:
        Energy ≈ Irradiance * Panel Area * Efficiency * Days * N_panels
        where Irradiance is in kWh/m²/day (NASA GHI style).

    Wind:
        P = 0.5 * ρ * A * v³ * η   [Watts]
        E_year ≈ P * 24 * 365 * N_turbines  [Wh] → kWh
    """
    _ensure_dataset_loaded()

    row = model.get_nearest_data(lat, lon)
    irr = float(row["irradiance"])          # kWh/m²/day
    wind = float(row["wind_speed"])         # m/s

    days = 365.0

    # Solar energy in kWh/year for the given number of panels.
    solar_generation_kwh = (
        irr * PANEL_AREA_M2 * PANEL_EFFICIENCY * days * max(solar_panels, 0)
    )

    # Wind energy using the standard power equation.
    swept_area = np.pi * (ROTOR_DIAMETER_M / 2.0) ** 2  # m²
    power_watts = (
        0.5 * AIR_DENSITY * swept_area * (wind ** 3) * TURBINE_EFFICIENCY
    )
    wind_generation_kwh = (
        power_watts * HOURS_PER_YEAR * max(wind_turbines, 0) / 1000.0
    )

    total_kwh = solar_generation_kwh + wind_generation_kwh
    co2_saved_tons = total_kwh * CO2_TONS_PER_KWH

    return {
        "solar_generation_kwh": round(solar_generation_kwh, 1),
        "wind_generation_kwh": round(wind_generation_kwh, 1),
        "co2_saved_tons": round(co2_saved_tons, 3),
    }

