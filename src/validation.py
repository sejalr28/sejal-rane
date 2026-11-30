"""Schema, timestamp, duplicate, sampling, missing-value and physical-limit checks.

Hard physical limits live here. Statistical anomaly thresholds live in
anomaly_detection.py - the two are deliberately kept apart: a value beyond a
physical limit is wrong whatever the weather, a statistical outlier might be real.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from .flag_generator import group_mask, make_flag
from .loader import KNOWN_CHANNELS
from .maintenance import notes_near
from .solar import clear_sky_max_ghi, solar_elevation_deg

# ---- hard physical limits (value outside = impossible, not merely unusual) ----------
HARD_LIMITS = {
    "temp_c": (-90.0, 60.0),        # below record cold / above record heat on Earth
    "rh_pct": (0.0, 100.0),         # relative humidity cannot exceed saturation
    "wind_kmh": (0.0, 250.0),       # 10-min mean above this has never been observed
    "wind_dir_deg": (0.0, 360.0),
    "rain_mm": (0.0, 50.0),         # per interval; 50 mm/10 min = 300 mm/h, beyond any record
    "ghi_wm2": (-5.0, 1500.0),      # small negative = sensor noise tolerance
}
PRESSURE_WINDOW_HPA = 60.0          # allowed distance from standard-atmosphere pressure at the station elevation
NIGHT_SUN_ELEV_DEG = -10.0          # sun well below the horizon (past nautical twilight, when diffuse light has faded)
LOW_SUN_ELEV_DEG = 5.0              # the "above top-of-atmosphere" test is only meaningful with the sun clearly up
NIGHT_GHI_MAX = 10.0                # W/m2 noise floor allowed at night


def standard_pressure(elev_m: float) -> float:
    return 1013.25 * (1 - 2.25577e-5 * elev_m) ** 5.25588


# ---- 1. schema ------------------------------------------------------------------------
def validate_schema(sd) -> list:
    flags = []
    t0 = sd.df.ts.min() if sd.df.ts.notna().any() else pd.Timestamp("1970-01-01")
    t1 = sd.df.ts.max() if sd.df.ts.notna().any() else t0
    missing = [c for c in KNOWN_CHANNELS if c not in sd.channels]
    for c in missing:
        flags.append(make_flag(sd.station_id, c, t0, t1, "channel missing from file", "exclude",
                               f"Column '{c}' is absent from {sd.station_id}'s CSV, so this channel cannot be assessed.", len(sd.df)))
    for c, junk in sd.bad_text.items():
        idx = pd.DatetimeIndex(sd.df.ts[junk])
        idx = idx[idx.notna()]
        for a, b, n in group_mask(idx, np.ones(len(idx), bool), pd.Timedelta(minutes=1.5 * sd.interval_min)):
            flags.append(make_flag(sd.station_id, c, a, b, "non-numeric text in data", "exclude",
                                   f"{n} cells in '{c}' contain text that is not a number and were treated as missing.", n))
    return flags


# ---- 2. timestamps and clock segments --------------------------------------------------
def invalid_timestamp_flags(sd) -> list:
    """Rows whose timestamp could not be parsed. They are dropped from further checks.

    The flag spans only the neighbourhood of each bad run (previous good row to next good row), because
    the bad rows cannot be placed in time any more precisely than that.
    """
    ts = sd.df.ts
    bad = ts.isna()
    if not bad.any():
        return []
    prev_ok, next_ok = ts.ffill(), ts.bfill()
    run_id = (bad != bad.shift()).cumsum()
    flags = []
    for _, rows in bad[bad].groupby(run_id[bad]):
        i0, i1 = rows.index[0], rows.index[-1]
        start = prev_ok[i0] if pd.notna(prev_ok[i0]) else next_ok[i1]
        end = next_ok[i1] if pd.notna(next_ok[i1]) else prev_ok[i0]
        if pd.isna(start):
            continue
        flags.append(make_flag(sd.station_id, "all", start, end, "unparseable timestamps", "exclude",
                               f"{len(rows)} row(s) at file line {i0 + 2} have a timestamp that is not 'YYYY-MM-DD HH:MM', "
                               f"so they cannot be placed in time and were dropped.", len(rows)))
    return flags


def clock_segments(ts: pd.Series) -> pd.Series:
    """Segment id per row; increments wherever the logger clock jumps backwards."""
    t = ts.ffill()
    return (t.diff() < pd.Timedelta(0)).cumsum()


def apply_clock_corrections(sd, offsets: pd.DataFrame, mlog=None):
    """Work out a corrected UTC timestamp for every row.

    Evidence for a clock error is the GPS: GPS UTC inside RMC sentences versus the
    logger stamp. The original timestamps are never overwritten; a new Series is returned.
    """
    ts = sd.df.ts
    seg = clock_segments(ts)
    corrected = ts.copy()
    flags = []
    n_seg = int(seg.max()) + 1
    g_offsets = offsets.reset_index(drop=True) if offsets is not None else pd.DataFrame()
    for k in range(n_seg):
        rows = seg == k
        t = ts[rows].dropna()
        if t.empty:
            continue
        # match this weather segment to a GPS segment
        match = None
        if len(g_offsets):
            if len(g_offsets) == n_seg:
                match = g_offsets.iloc[k]
            else:  # fall back to overlap in logger time, taking the best-supported GPS segment
                ov = g_offsets[(g_offsets.first_logger <= t.max()) & (g_offsets.last_logger >= t.min())]
                match = ov.sort_values("n").iloc[-1] if len(ov) else None
        if match is None:
            if k > 0:  # clock jumped backwards and nothing can tell us what time it really is
                flags.append(make_flag(sd.station_id, "all", t.min(), t.max(), "clock reset, true time unknown", "exclude",
                                       "Logger clock jumped backwards here and no GPS record covers this stretch, so timestamps cannot be trusted."
                                       + notes_near(mlog, sd.station_id, t.min(), topic="clock"), len(t)))
            continue
        off = float(match.offset_s)
        if abs(off) <= 120:
            continue
        if match.spread_s > 300:
            flags.append(make_flag(sd.station_id, "all", t.min(), t.max(), "unstable logger clock", "exclude",
                                   f"GPS-minus-logger time varies by {match.spread_s:.0f} s over {int(match.n)} fixes, so no single correction is defensible."
                                   + notes_near(mlog, sd.station_id, t.min(), topic="clock"), len(t)))
            continue
        off_rounded = pd.Timedelta(seconds=round(off / 60.0) * 60.0)
        corrected[rows] = ts[rows] - off_rounded
        hours = off_rounded.total_seconds() / 3600.0
        direction = "behind" if hours < 0 else "ahead of"
        sign = "+" if hours < 0 else "-"
        flags.append(make_flag(
            sd.station_id, "all", corrected[rows].min(), corrected[rows].max(), f"logger clock {abs(hours):g} h {direction} UTC", "correct",
            f"GPS RMC time minus logger stamp is {hours:+.2f} h on all {int(match.n)} fixes in this stretch (spread {match.spread_s:.0f} s); "
            f"apply {sign}{abs(hours):g} h to every timestamp from the clock jump onward."
            + notes_near(mlog, sd.station_id, corrected[rows].min(), topic="clock"), int(rows.sum()), hours=hours))
    return corrected, flags


# ---- 3. duplicates ---------------------------------------------------------------------
def detect_duplicates(sd, ts: pd.Series, mlog=None):
    """Returns (keep_mask, flags). Exact repeats keep the first copy; conflicting copies are all dropped."""
    flags = []
    keep = ts.notna().copy()
    val = sd.df[sd.channels].fillna(-9e9)
    dup_any = ts.duplicated(keep=False) & ts.notna()
    if not dup_any.any():
        return keep, flags
    sig = val.astype(str).agg("|".join, axis=1)
    for kind in ("identical", "conflicting"):
        flagged = pd.Series(False, index=ts.index)
        for t, idx in ts[dup_any].groupby(ts[dup_any]).groups.items():
            idx = list(idx)
            same = sig[idx].nunique() == 1
            if kind == "identical" and same:
                flagged[idx[1:]] = True
            if kind == "conflicting" and not same:
                flagged[idx] = True
        if not flagged.any():
            continue
        keep[flagged] = False
        tt = pd.DatetimeIndex(ts[flagged]).sort_values()
        lines = np.flatnonzero(flagged.values) + 2
        for a, b, n in group_mask(tt, np.ones(len(tt), bool), pd.Timedelta(minutes=1.5 * sd.interval_min)):
            if kind == "identical":
                flags.append(make_flag(sd.station_id, "all", a, b, "duplicated records", "exclude",
                                       f"{n} rows (file lines {lines.min()}-{lines.max()}) repeat timestamps already present with identical values in every channel; "
                                       f"the first copy is kept, these extra copies are not new data." + notes_near(mlog, sd.station_id, a, days=3, topic="data"), n))
            else:
                flags.append(make_flag(sd.station_id, "all", a, b, "conflicting duplicate timestamps", "exclude",
                                       f"{n} rows share a timestamp with another row but carry different values, so neither can be trusted.", n))
    return keep, flags


# ---- 4. sampling intervals and missing values --------------------------------------------
def check_sampling_intervals(station: str, index: pd.DatetimeIndex, interval_min: float, mlog=None) -> list:
    flags = []
    step = pd.Timedelta(minutes=interval_min)
    d = pd.Series(index[1:] - index[:-1], index=index[1:])
    for t, gap in d[d > 1.5 * step].items():
        n_missing = int(round(gap / step)) - 1
        start = t - gap + step
        flags.append(make_flag(station, "all", start, t - step, "missing records (gap)", "exclude",
                               f"No records between {t - gap:%Y-%m-%d %H:%M} and {t:%Y-%m-%d %H:%M} ({n_missing} expected readings missing); treat as missing, do not interpolate." + notes_near(mlog, station, start, days=3, topic="data"), n_missing))
    short = d[d < 0.5 * step]
    if len(short):
        for a, b, n in group_mask(pd.DatetimeIndex(short.index), np.ones(len(short), bool), 1.5 * step):
            flags.append(make_flag(station, "all", a, b, "irregular sampling interval", "exclude",
                                   f"{n} readings arrive less than half a logging interval ({interval_min:g} min) after the previous one.", n))
    return flags


def check_missing_values(station: str, clean: pd.DataFrame, channels, interval_min: float) -> list:
    flags = []
    for c in channels:
        for a, b, n in group_mask(clean.index, clean[c].isna(), pd.Timedelta(minutes=1.5 * interval_min)):
            flags.append(make_flag(station, c, a, b, "missing values", "exclude",
                                   f"{n} consecutive readings of '{c}' are empty although other channels were logged.", n))
    return flags


# ---- 5. physical limits -------------------------------------------------------------------
def check_physical_ranges(station: str, clean: pd.DataFrame, meta: dict, interval_min: float) -> list:
    flags = []
    gap = pd.Timedelta(minutes=1.5 * interval_min)
    limits = dict(HARD_LIMITS)
    if "pressure_hpa" in clean:
        if "elevation_m" in meta:
            ref = standard_pressure(meta["elevation_m"])
            limits["pressure_hpa"] = (ref - PRESSURE_WINDOW_HPA, ref + PRESSURE_WINDOW_HPA)
            basis = f"standard-atmosphere {ref:.0f} hPa at {meta['elevation_m']:.0f} m"
        else:
            limits["pressure_hpa"] = (300.0, 1100.0)
            basis = "global 300-1100 hPa limits"
    for c, (lo, hi) in limits.items():
        if c not in clean:
            continue
        bad = (clean[c] < lo) | (clean[c] > hi)
        for a, b, n in group_mask(clean.index, bad, gap):
            vals = clean[c][(clean.index >= a) & (clean.index <= b) & bad]
            extra = f" ({basis}+/-{PRESSURE_WINDOW_HPA:g})" if c == "pressure_hpa" else ""
            span = f"{vals.min():g}" if vals.min() == vals.max() else f"{vals.min():g} to {vals.max():g}"
            flags.append(make_flag(station, c, a, b, f"{c} outside physical limits", "exclude",
                                   f"{n} reading(s) of {c} ({span}) lie outside the physically possible range {lo:g} to {hi:g}{extra}"
                                   + ("; 85 is also a classic power-on default of digital temperature chips." if c == "temp_c" and (vals == 85).any() else "."), n))
    return flags


def check_daylight(station: str, clean: pd.DataFrame, meta: dict, interval_min: float) -> list:
    """Sunlight at night, or more sunlight than reaches the top of the atmosphere."""
    if "ghi_wm2" not in clean or "lat" not in meta or "lon" not in meta:
        return []
    flags = []
    elev = pd.Series(solar_elevation_deg(clean.index, meta["lat"], meta["lon"]), index=clean.index)
    ghi = clean["ghi_wm2"]
    night = (elev < NIGHT_SUN_ELEV_DEG) & (ghi > NIGHT_GHI_MAX)
    over = ghi > 1.5 * clear_sky_max_ghi(elev.values) + 50   # 1.5x allows cloud/snow reflection enhancement
    over = over & (elev >= LOW_SUN_ELEV_DEG)
    for mask, issue, text in ((night, "sunlight at night", "{n} readings show more than {t:g} W/m2 while the sun is more than 10 degrees below the horizon"),
                              (over, "sunlight above physical maximum", "{n} readings exceed 150% of the top-of-atmosphere irradiance for the sun's height")):
        for a, b, n in group_mask(clean.index, mask, pd.Timedelta(hours=6)):
            flags.append(make_flag(station, "ghi_wm2", a, b, issue, "exclude",
                                   text.format(n=n, t=NIGHT_GHI_MAX) + "; either the sensor or the logger clock is wrong here.", n))
    return flags
