"""GPS (NMEA) parsing, validation, and comparison with the logger clock.

File format: `logger_timestamp,NMEA sentence`. The GPS time inside RMC sentences
is true UTC, so (logger timestamp - GPS time) measures the logger clock error.
We never invent coordinates or times: unparsable sentences are dropped and counted.
"""
from __future__ import annotations
import math
import numpy as np
import pandas as pd

from .flag_generator import make_flag

CLOCK_TOLERANCE_S = 120      # logger clocks synced by GPS are within seconds; 2 min = clearly wrong
POSITION_TOLERANCE_KM = 0.5  # install-sheet coords have 4 decimals (~11 m); GPS jitter is tens of metres


def _checksum_ok(sentence: str) -> bool:
    if not sentence.startswith("$") or "*" not in sentence:
        return False
    body, _, tail = sentence[1:].partition("*")
    cs = 0
    for ch in body:
        cs ^= ord(ch)
    return f"{cs:02X}" == tail.strip()[:2].upper()


def _dm_to_deg(value: str, hemi: str) -> float:
    v = float(value)
    deg = int(v // 100)
    out = deg + (v - deg * 100) / 60.0
    return -out if hemi in ("S", "W") else out


def parse_nmea_file(path: str) -> tuple[pd.DataFrame, dict]:
    """Return (fixes DataFrame, counts). One row per RMC/GGA sentence that parsed."""
    rows, counts = [], dict(total=0, bad_checksum=0, malformed=0)
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            counts["total"] += 1
            ts_txt, _, sent = line.partition(",")
            try:
                logger_ts = pd.Timestamp(ts_txt)
            except (ValueError, TypeError):
                counts["malformed"] += 1
                continue
            if not _checksum_ok(sent):
                counts["bad_checksum"] += 1
                rows.append(dict(line_no=line_no, logger_ts=logger_ts, kind="BAD"))
                continue
            f = sent.split("*")[0].split(",")
            try:
                if f[0] == "$GPRMC" and f[2] != "A":      # status V: receiver has no fix; a normal event, not corruption
                    rows.append(dict(line_no=line_no, logger_ts=logger_ts, kind="RMC", valid=False))
                elif f[0] == "$GPGGA" and int(f[6] or 0) == 0:  # quality 0: no fix
                    rows.append(dict(line_no=line_no, logger_ts=logger_ts, kind="GGA", valid=False))
                elif f[0] == "$GPRMC":
                    gps_utc = pd.to_datetime(f[9] + f[1][:6], format="%d%m%y%H%M%S", errors="coerce")
                    rows.append(dict(line_no=line_no, logger_ts=logger_ts, kind="RMC", valid=f[2] == "A",
                                     lat=_dm_to_deg(f[3], f[4]), lon=_dm_to_deg(f[5], f[6]), gps_utc=gps_utc))
                elif f[0] == "$GPGGA":
                    rows.append(dict(line_no=line_no, logger_ts=logger_ts, kind="GGA", valid=int(f[6] or 0) > 0,
                                     lat=_dm_to_deg(f[2], f[3]), lon=_dm_to_deg(f[4], f[5]),
                                     alt=float(f[9]) if f[9] else np.nan, sats=int(f[7] or 0)))
                else:
                    counts["malformed"] += 1
            except (ValueError, IndexError):
                counts["malformed"] += 1
    cols = ["line_no", "logger_ts", "kind", "valid", "lat", "lon", "gps_utc", "alt", "sats"]
    return pd.DataFrame(rows).reindex(columns=cols), counts


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(np.asarray(lon2) - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def gps_segments(fixes: pd.DataFrame) -> pd.Series:
    """Segment id for each GPS row: increments when the logger timestamp jumps backwards."""
    return (fixes["logger_ts"].diff() < pd.Timedelta(0)).cumsum()


def clock_offsets(fixes: pd.DataFrame) -> pd.DataFrame:
    """Logger-minus-GPS time (seconds) per clock segment, from valid RMC fixes."""
    r = fixes[(fixes.kind == "RMC") & (fixes.valid == True) & fixes.gps_utc.notna()].copy()  # noqa: E712
    if r.empty:
        return pd.DataFrame(columns=["seg", "offset_s", "spread_s", "n", "first_logger", "last_logger"])
    r["seg"] = gps_segments(fixes).loc[r.index]
    r["off"] = (r.logger_ts - r.gps_utc).dt.total_seconds()
    g = r.groupby("seg")
    return pd.DataFrame({"offset_s": g.off.median(), "spread_s": g.off.max() - g.off.min(), "n": g.size(),
                         "first_logger": g.logger_ts.min(), "last_logger": g.logger_ts.max()}).reset_index()


def check_gps_quality(station: str, fixes: pd.DataFrame, counts: dict, network_bad_rate: float) -> list:
    """Flag a station whose GPS sentences fail checksums far more often than its peers."""
    flags = []
    bad = counts["bad_checksum"] + counts["malformed"]
    rate = bad / max(counts["total"], 1)
    if bad >= 5 and rate > 3 * max(network_bad_rate, 0.002):
        badrows = fixes[fixes.kind == "BAD"]
        t0 = badrows.logger_ts.min() if len(badrows) else fixes.logger_ts.min()
        t1 = badrows.logger_ts.max() if len(badrows) else fixes.logger_ts.max()
        flags.append(make_flag(station, "metadata", t0, t1, "GPS sentences corrupted", "exclude",
                               f"{bad} of {counts['total']} NMEA sentences ({rate:.1%}) failed checksum/parsing versus a "
                               f"network median of {network_bad_rate:.1%}; they were ignored for position and clock checks.", bad))
    return flags


def check_gps_position(station: str, fixes: pd.DataFrame, meta: dict) -> list:
    """Compare the median GPS fix with the install-sheet coordinates and elevation."""
    if "lat" not in meta or "lon" not in meta:
        return []
    good = fixes[(fixes.kind.isin(["RMC", "GGA"])) & (fixes.valid == True)]  # noqa: E712
    if len(good) < 10:
        return []
    mlat, mlon = good.lat.median(), good.lon.median()
    dist = float(haversine_km(meta["lat"], meta["lon"], mlat, mlon))
    jitter = haversine_km(mlat, mlon, good.lat.values, good.lon.values)
    if dist <= POSITION_TOLERANCE_KM:
        return []
    alt = good.alt.median()
    alt_txt = ""
    if "elevation_m" in meta and not np.isnan(alt):
        alt_txt = f"; GPS altitude {alt:.0f} m vs sheet {meta['elevation_m']:.0f} m"
    stable = float(np.percentile(jitter, 95)) < 0.1
    return [make_flag(station, "metadata", good.logger_ts.min(), good.logger_ts.max(),
                      "GPS position differs from install sheet", "correct" if stable else "keep",
                      f"Median GPS fix ({mlat:.4f}, {mlon:.4f}) is {dist:.1f} km from the install-sheet position "
                      f"({meta['lat']:.4f}, {meta['lon']:.4f}), while 95% of fixes lie within {np.percentile(jitter, 95) * 1000:.0f} m "
                      f"of each other{alt_txt}; " + ("use the GPS position unless the site visit says otherwise." if stable
                                                     else "GPS is unstable so the sheet value is kept."), len(good), km=dist)]
