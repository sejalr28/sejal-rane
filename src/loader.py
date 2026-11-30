"""Discover and load a data pack (station CSVs + stations.csv).

Nothing here modifies readings. Problems found while parsing (bad timestamps,
non-numeric text) are recorded on the StationData object for validation.py.
"""
from __future__ import annotations
import glob
import logging
import os
from dataclasses import dataclass, field

import pandas as pd

log = logging.getLogger("checker")

TS_COL = "timestamp_utc"
TS_FORMAT = "%Y-%m-%d %H:%M"
# Channels we know how to validate. Any extra numeric column is still loaded.
KNOWN_CHANNELS = ["temp_c", "rh_pct", "pressure_hpa", "wind_kmh", "wind_dir_deg", "rain_mm", "ghi_wm2"]


@dataclass
class StationData:
    station_id: str
    path: str
    df: pd.DataFrame                       # columns: ts (parsed logger time), channels...; RangeIndex = file order
    channels: list
    meta: dict                             # lat, lon, elevation_m (may be empty)
    interval_min: float
    bad_text: dict = field(default_factory=dict)   # channel -> bool Series: cell had non-numeric text
    notes: list = field(default_factory=list)      # loader warnings (strings)


def find_data_files(folder: str) -> dict:
    """Return {station_id: csv_path}. Looks in <folder>/data first, then <folder>."""
    for sub in (os.path.join(folder, "data"), folder):
        files = sorted(glob.glob(os.path.join(sub, "*.csv")))
        files = [f for f in files if os.path.basename(f).lower() != "stations.csv"]
        if files:
            return {os.path.splitext(os.path.basename(f))[0]: f for f in files}
    return {}


def find_gps_files(folder: str) -> dict:
    files = glob.glob(os.path.join(folder, "gps", "*.nmea")) + glob.glob(os.path.join(folder, "gps", "*.txt"))
    return {os.path.splitext(os.path.basename(f))[0]: f for f in sorted(files)}


def load_station_table(folder: str) -> pd.DataFrame:
    path = os.path.join(folder, "stations.csv")
    if not os.path.exists(path):
        log.warning("stations.csv not found: location/elevation based checks will be skipped")
        return pd.DataFrame()
    return pd.read_csv(path).set_index("station_id")


def load_station_csv(station_id: str, path: str, table: pd.DataFrame) -> StationData | None:
    """Read one station file. Returns None if it is unusable (no timestamp column)."""
    notes = []
    try:
        raw = pd.read_csv(path, dtype=str, keep_default_na=False, skipinitialspace=True)
    except pd.errors.ParserError:
        raw = pd.read_csv(path, dtype=str, keep_default_na=False, skipinitialspace=True, on_bad_lines="skip")
        notes.append("some malformed CSV lines were skipped by the parser")
    except Exception as exc:  # unreadable file
        log.error("%s: cannot read %s (%s)", station_id, path, exc)
        return None
    raw.columns = [c.strip() for c in raw.columns]
    if TS_COL not in raw.columns:
        log.error("%s: no '%s' column, station skipped", station_id, TS_COL)
        return None

    df = pd.DataFrame({"ts": pd.to_datetime(raw[TS_COL].str.strip(), format=TS_FORMAT, errors="coerce")})
    channels, bad_text = [], {}
    for c in raw.columns:
        if c == TS_COL:
            continue
        txt = raw[c].str.strip()
        num = pd.to_numeric(txt, errors="coerce")
        junk = num.isna() & ~txt.str.lower().isin(["", "nan", "null", "none", "na"])
        df[c] = num
        channels.append(c)
        if junk.any():
            bad_text[c] = junk

    meta = {}
    interval = None
    if len(table) and station_id in table.index:
        row = table.loc[station_id]
        for k in ("lat", "lon", "elevation_m"):
            if k in row and pd.notna(row[k]):
                meta[k] = float(row[k])
        if "name" in row and pd.notna(row["name"]):
            meta["name"] = str(row["name"])
        if "logger_interval_min" in row and pd.notna(row["logger_interval_min"]):
            interval = float(row["logger_interval_min"])
    if interval is None:
        d = df["ts"].diff().dropna()
        d = d[d > pd.Timedelta(0)]
        interval = d.median().total_seconds() / 60 if len(d) else 10.0
        notes.append(f"logging interval not in stations.csv; estimated {interval:g} min from data")
    return StationData(station_id, path, df, channels, meta, interval, bad_text, notes)


def load_pack(folder: str):
    """Load every station found in `folder`. Returns (stations dict, table)."""
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"data pack folder not found: {folder}")
    files = find_data_files(folder)
    if not files:
        raise FileNotFoundError(f"no station CSV files found in {folder} (expected data/*.csv)")
    table = load_station_table(folder)
    stations = {}
    for sid, path in files.items():
        sd = load_station_csv(sid, path, table)
        if sd is not None:
            stations[sid] = sd
    return stations, table
