"""Orchestrates all checks for one data pack and returns the list of flags."""
from __future__ import annotations
import logging
import os

import pandas as pd

from . import anomaly_detection as ad
from . import gps_analysis as gps
from . import validation as val
from .loader import find_gps_files, load_pack
from .maintenance import parse_maintenance_log

log = logging.getLogger("checker")


def prepare_station(sd, gps_offsets, mlog):
    """Validation steps that decide which rows exist and what time they belong to.

    Returns (clean DataFrame indexed by corrected UTC time, flags). `sd.df` is never altered.
    """
    flags = val.validate_schema(sd) + val.invalid_timestamp_flags(sd)
    ts, f = val.apply_clock_corrections(sd, gps_offsets, mlog)
    flags += f
    keep, f = val.detect_duplicates(sd, ts, mlog)
    flags += f
    clean = sd.df.loc[keep].copy()
    clean.index = pd.DatetimeIndex(ts[keep], name="timestamp_utc")
    clean = clean.drop(columns="ts").sort_index()
    return clean, flags


def apply_exclusions(net: dict, flags: list) -> dict:
    """Copy of the data with NaN inside intervals already flagged `exclude` (never changes the originals)."""
    out = {s: d.copy() for s, d in net.items()}
    for f in flags:
        if f["action"] != "exclude" or f["station_id"] not in out or f["channel"] == "metadata":
            continue
        d = out[f["station_id"]]
        cols = list(d.columns) if f["channel"] == "all" else [f["channel"]]
        for c in cols:
            if c in d:
                d.loc[f["start_utc"]: f["end_utc"], c] = float("nan")
    return out


def run_checks(folder: str):
    """Run every check. Returns (flags, context) where context holds data for reporting."""
    stations, table = load_pack(folder)
    mlog = parse_maintenance_log(folder)
    gps_files = find_gps_files(folder)
    log.info("found %d stations: %s", len(stations), ", ".join(sorted(stations)))

    # ---- GPS ----------------------------------------------------------------------------------
    gps_data, gps_flags_all = {}, []
    for sid, path in gps_files.items():
        try:
            fixes, counts = gps.parse_nmea_file(path)
        except OSError as exc:
            log.warning("%s: cannot read GPS file (%s)", sid, exc)
            continue
        gps_data[sid] = (fixes, counts)
    rates = [(c["bad_checksum"] + c["malformed"]) / max(c["total"], 1) for _, c in gps_data.values()]
    net_bad = float(pd.Series(rates).median()) if rates else 0.0
    for sid in stations:
        if sid not in gps_data:
            log.warning("%s: no GPS file, clock cannot be verified", sid)

    flags, net, metas, ctx = [], {}, {}, {"stations": {}, "gps": gps_data, "stuck": None}
    for sid, sd in stations.items():
        fixes, counts = gps_data.get(sid, (None, None))
        offsets = gps.clock_offsets(fixes) if fixes is not None and len(fixes) else None
        clean, f = prepare_station(sd, offsets, mlog)
        flags += f
        flags += val.check_sampling_intervals(sid, clean.index, sd.interval_min, mlog)
        flags += val.check_missing_values(sid, clean, sd.channels, sd.interval_min)
        flags += val.check_physical_ranges(sid, clean, sd.meta, sd.interval_min)
        flags += val.check_daylight(sid, clean, sd.meta, sd.interval_min)
        if fixes is not None:
            flags += gps.check_gps_quality(sid, fixes, counts, net_bad)
            flags += gps.check_gps_position(sid, fixes, sd.meta)
        net[sid], metas[sid] = clean, sd.meta
        ctx["stations"][sid] = sd
        for note in sd.notes:
            log.info("%s: %s", sid, note)

    # ---- per-station statistical checks (need network-wide thresholds first) -----------------
    thr = ad.stuck_thresholds(net, metas)
    ctx["stuck"] = thr
    for sid, clean in net.items():
        sd = ctx["stations"][sid]
        others_rh = pd.DataFrame({s: d["rh_pct"] for s, d in net.items() if s != sid and "rh_pct" in d}).median(axis=1)
        flags += ad.detect_spikes(sid, clean, sd.interval_min)
        flags += ad.detect_stuck(sid, clean, metas[sid], thr, sd.interval_min)
        flags += ad.check_rh_saturation(sid, clean, others_rh, metas[sid], sd.interval_min, mlog)

    # ---- network-wide comparisons ---------------------------------------------------------------
    # Readings already condemned (stuck, spikes, impossible values) must not distort the reference, so mask them first.
    masked = apply_exclusions(net, flags)
    interval = pd.Series([sd.interval_min for sd in stations.values()]).median()
    flags += ad.level_shift_flags(masked, metas, mlog, interval)
    flags += ad.solar_heating_bias(masked, metas, mlog, interval)
    flags += ad.check_rain(masked, mlog)
    flags += ad.check_wind_events(masked)
    ctx["clean"] = net
    return flags, ctx
