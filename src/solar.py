"""Solar geometry helpers (NOAA low-precision formulas, accurate to ~1 minute).

Used to decide whether sunlight readings are physically possible and to
cross-check logger clocks against the sun.
"""
import numpy as np
import pandas as pd

SOLAR_CONSTANT = 1361.0  # W/m2 at top of atmosphere


def _fractional_year(ts: pd.DatetimeIndex) -> np.ndarray:
    doy = ts.dayofyear.values
    hour = ts.hour.values + ts.minute.values / 60.0
    return 2 * np.pi / 365.0 * (doy - 1 + (hour - 12) / 24.0)


def equation_of_time_min(ts: pd.DatetimeIndex) -> np.ndarray:
    """Equation of time in minutes (apparent minus mean solar time)."""
    g = _fractional_year(ts)
    return 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                     - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))


def declination_rad(ts: pd.DatetimeIndex) -> np.ndarray:
    g = _fractional_year(ts)
    return (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g)
            - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
            - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))


def solar_elevation_deg(ts: pd.DatetimeIndex, lat: float, lon: float) -> np.ndarray:
    """Sun elevation above the horizon (degrees) for UTC timestamps."""
    eqt = equation_of_time_min(ts)
    decl = declination_rad(ts)
    minutes = ts.hour.values * 60 + ts.minute.values + ts.second.values / 60.0
    true_solar_min = minutes + eqt + 4.0 * lon          # lon east-positive
    hour_angle = np.radians(true_solar_min / 4.0 - 180.0)
    la = np.radians(lat)
    cos_zen = np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(hour_angle)
    return 90.0 - np.degrees(np.arccos(np.clip(cos_zen, -1, 1)))


def solar_noon_utc_minutes(date: pd.Timestamp, lon: float) -> float:
    """Minutes after 00:00 UTC at which the sun is highest."""
    eqt = float(equation_of_time_min(pd.DatetimeIndex([date + pd.Timedelta(hours=12)]))[0])
    return 720.0 - 4.0 * lon - eqt


def clear_sky_max_ghi(elev_deg: np.ndarray) -> np.ndarray:
    """Top-of-atmosphere horizontal irradiance: an upper bound for ghi."""
    return SOLAR_CONSTANT * np.clip(np.sin(np.radians(elev_deg)), 0, None)
