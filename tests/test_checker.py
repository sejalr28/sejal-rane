"""Tests for the weather-network checker.

Each test builds a small SYNTHETIC data pack (so no private data is needed), injects
one known fault, runs the real pipeline and checks that exactly that fault is reported.
Run with:  python -m pytest -q
"""
import os
import re
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from main import main                                   # noqa: E402
from src.flag_generator import COLUMNS, flags_to_frame, group_mask  # noqa: E402
from src.pipeline import run_checks                      # noqa: E402
from src.solar import solar_elevation_deg, solar_noon_utc_minutes  # noqa: E402

TS = "%Y-%m-%d %H:%M"
STATIONS = {"A1": (40.00, -105.00, 1500), "B2": (40.05, -105.10, 1600), "C3": (39.95, -105.05, 1700),
            "D4": (40.10, -104.95, 1800), "E5": (40.02, -105.20, 1550), "F6": (39.90, -105.15, 1650)}


def _nmea(body: str) -> str:
    cs = 0
    for ch in body:
        cs ^= ord(ch)
    return f"${body}*{cs:02X}"


def _deg_min(v, pos, neg):
    h = pos if v >= 0 else neg
    v = abs(v)
    d = int(v)
    return f"{d * 100 + (v - d) * 60:09.4f}" if h in "EW" else f"{d * 100 + (v - d) * 60:08.4f}", h


def make_pack(root, days=14, seed=1, names=None, with_gps=True, with_stations=True):
    """Write a synthetic but physically coherent pack and return the DataFrames for later editing."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-03-01 00:10", periods=days * 144, freq="10min")
    n = len(idx)
    common_T = np.convolve(rng.normal(0, 1, n), np.ones(60) / 60, "same") * 4
    common_P = np.cumsum(rng.normal(0, 0.05, n))
    common_W = np.convolve(np.abs(rng.normal(8, 5, n)), np.ones(12) / 12, "same")
    storm = np.zeros(n)
    storm[300:312] = 1.0                                  # a real network-wide rain event
    data, meta_rows = {}, []
    for k, (sid, (lat, lon, elev)) in enumerate(STATIONS.items()):
        sid = names[k] if names else sid
        hour = idx.hour.values + idx.minute.values / 60
        el = solar_elevation_deg(idx, lat, lon)
        toa = 1361 * np.clip(np.sin(np.radians(el)), 0, None)
        df = pd.DataFrame({
            "timestamp_utc": idx.strftime(TS),
            "temp_c": (8 - elev / 400 + 6 * np.sin(2 * np.pi * (hour - 9) / 24) + common_T + rng.normal(0, 0.15, n)).round(1),
            "rh_pct": np.clip(55 - 3 * common_T - 15 * np.sin(2 * np.pi * (hour - 9) / 24) + rng.normal(0, 1, n), 5, 97).round(0),
            "pressure_hpa": (1013.25 * (1 - 2.25577e-5 * elev) ** 5.25588 + common_P + rng.normal(0, 0.05, n)).round(1),
            "wind_kmh": np.clip(common_W + rng.normal(0, 1.5, n), 0.2, None).round(1),
            "wind_dir_deg": (180 + np.cumsum(rng.normal(0, 4, n))).round(0) % 360,
            "rain_mm": (storm * rng.choice([0.2, 0.6, 1.0], n)).round(1),
            "ghi_wm2": (toa * rng.uniform(0.55, 0.7, n)).round(0),
        })
        data[sid] = df
        meta_rows.append(dict(station_id=sid, name=sid, lat=lat, lon=lon, elevation_m=elev, logger_interval_min=10))
    write_pack(root, data, meta_rows if with_stations else None, with_gps)
    return data, meta_rows


def write_pack(root, data, meta_rows, with_gps=True, gps_overrides=None):
    os.makedirs(os.path.join(root, "data"), exist_ok=True)
    os.makedirs(os.path.join(root, "gps"), exist_ok=True)
    for sid, df in data.items():
        df.to_csv(os.path.join(root, "data", f"{sid}.csv"), index=False)
    if meta_rows is not None:
        pd.DataFrame(meta_rows).to_csv(os.path.join(root, "stations.csv"), index=False)
    if with_gps and meta_rows is not None:
        for m in meta_rows:
            sid = m["station_id"]
            lat, lon = (gps_overrides or {}).get(sid, (m["lat"], m["lon"]))
            lines = []
            t = pd.Timestamp(data[sid].timestamp_utc.iloc[0]).floor("h")
            end = pd.Timestamp(data[sid].timestamp_utc.iloc[-1])
            la, lh = _deg_min(lat, "N", "S")
            lo, oh = _deg_min(lon, "E", "W")
            while t <= end:
                gps_t = t
                logger_t = gps_t
                if gps_overrides and sid in (gps_overrides.get("_clock") or {}):
                    fn = gps_overrides["_clock"][sid]
                    logger_t = fn(gps_t)
                body = f"GPRMC,{gps_t:%H%M%S}.00,A,{la},{lh},{lo},{oh},0.0,0.0,{gps_t:%d%m%y},,,A"
                lines.append(f"{logger_t:%Y-%m-%d %H:%M:%S},{_nmea(body)}")
                t += pd.Timedelta(hours=1)
            with open(os.path.join(root, "gps", f"{sid}.nmea"), "w") as fh:
                fh.write("\n".join(lines) + "\n")
    with open(os.path.join(root, "maintenance_log.md"), "w") as fh:
        fh.write("# log\n")


def run(root):
    flags, _ = run_checks(str(root))
    return flags_to_frame(flags)       # same de-duplication the real CSV export applies


def real_problems(df):
    return df[df.action != "keep"] if len(df) else df


# ------------------------------------------------------------------ unit tests ----------------
def test_group_mask_merges_consecutive_readings():
    idx = pd.date_range("2025-01-01", periods=10, freq="10min")
    mask = np.array([0, 1, 1, 1, 0, 0, 0, 1, 1, 0], bool)
    groups = group_mask(idx, mask, pd.Timedelta(minutes=15))
    assert [(a.minute, b.minute, n) for a, b, n in groups] == [(10, 30, 3), (10, 20, 2)] or len(groups) == 2
    assert groups[0][2] == 3 and groups[1][2] == 2


def test_solar_noon_for_by_hand_question():
    # sanity check of the solar module: noon at lon -105.15 on 20 Mar is near 19:08 UTC
    m = solar_noon_utc_minutes(pd.Timestamp("2025-03-20"), -105.15)
    assert 19 * 60 + 5 < m < 19 * 60 + 12


# ------------------------------------------------------------------ clean data -----------------
def test_clean_pack_produces_no_faults(tmp_path):
    make_pack(tmp_path)
    df = run(tmp_path)
    assert len(real_problems(df)) == 0, real_problems(df)[["station_id", "channel", "issue"]]


def test_unusual_but_real_storm_is_kept_not_excluded(tmp_path):
    make_pack(tmp_path)
    df = run(tmp_path)
    assert not ((df.channel == "rain_mm") & (df.action == "exclude")).any()


# ------------------------------------------------------------------ injected faults ------------
def _inject(tmp_path, edit, **kw):
    data, meta = make_pack(tmp_path, **kw)
    edit(data)
    write_pack(tmp_path, data, meta)
    return run(tmp_path)


def test_stuck_sensor(tmp_path):
    def edit(d):
        d["B2"].loc[500:540, "temp_c"] = 3.3
    df = _inject(tmp_path, edit)
    hit = df[(df.station_id == "B2") & (df.issue == "sensor stuck at constant value")]
    assert len(hit) == 1 and hit.iloc[0].action == "exclude" and hit.iloc[0].channel == "temp_c"


def test_spike_and_impossible_value(tmp_path):
    def edit(d):
        d["C3"].loc[700, "temp_c"] = -40.0
        d["C3"].loc[900, "temp_c"] = 85.0
        d["C3"].loc[1100, "rh_pct"] = 130.0
    df = _inject(tmp_path, edit)
    c = df[(df.station_id == "C3") & (df.action == "exclude")]
    assert {"temp_c", "rh_pct"} <= set(c.channel)
    assert len(c[c.channel == "temp_c"]) == 2


def test_gap_is_one_flag(tmp_path):
    def edit(d):
        d["D4"] = d["D4"].drop(range(800, 860)).reset_index(drop=True)
    df = _inject(tmp_path, edit)
    g = df[(df.station_id == "D4") & (df.issue == "missing records (gap)")]
    assert len(g) == 1 and "60 expected readings" in g.iloc[0].note


def test_duplicate_block_is_excluded_once(tmp_path):
    def edit(d):
        d["E5"] = pd.concat([d["E5"], d["E5"].iloc[1000:1144]], ignore_index=True)
    df = _inject(tmp_path, edit)
    dup = df[(df.station_id == "E5") & (df.issue == "duplicated records")]
    assert len(dup) == 1 and dup.iloc[0].action == "exclude"


def test_missing_values_grouped(tmp_path):
    def edit(d):
        d["F6"].loc[300:330, "wind_kmh"] = np.nan
    df = _inject(tmp_path, edit)
    m = df[(df.station_id == "F6") & (df.issue == "missing values")]
    assert len(m) == 1 and m.iloc[0].channel == "wind_kmh"


def test_pressure_step_gets_corrected_by_derived_offset(tmp_path):
    def edit(d):
        d["B2"].loc[1200:, "pressure_hpa"] = (d["B2"].loc[1200:, "pressure_hpa"] + 6.0).round(1)
    df = _inject(tmp_path, edit, days=21)
    p = df[(df.station_id == "B2") & (df.channel == "pressure_hpa") & (df.action != "keep")]
    assert len(p) == 1 and p.iloc[0].action == "correct"
    amount = float(re.search(r"subtract ([\d.]+) hPa", p.iloc[0].note).group(1))
    assert abs(amount - 6.0) < 0.3          # the injected raw offset, not the sea-level-reduced one


def test_clock_behind_utc_detected_from_gps_and_corrected(tmp_path):
    data, meta = make_pack(tmp_path, days=14)
    cut = 1000
    d = data["A1"]
    t = pd.to_datetime(d.timestamp_utc)
    t.iloc[cut:] = t.iloc[cut:] - pd.Timedelta(hours=6)          # logger rebooted 6 h behind
    d["timestamp_utc"] = t.dt.strftime(TS)
    cut_time = pd.Timestamp("2025-03-01 00:10") + pd.Timedelta(minutes=10 * cut)
    fn = lambda g: g - pd.Timedelta(hours=6) if g >= cut_time else g
    write_pack(tmp_path, data, meta, gps_overrides={"_clock": {"A1": fn}})
    df = run(tmp_path)
    c = df[(df.station_id == "A1") & (df.issue.str.contains("clock"))]
    assert len(c) == 1 and c.iloc[0].action == "correct" and "+6 h" in c.iloc[0].note
    assert not ((df.station_id == "A1") & (df.issue == "duplicated records")).any()


def test_gps_far_from_install_sheet(tmp_path):
    data, meta = make_pack(tmp_path)
    write_pack(tmp_path, data, meta, gps_overrides={"B2": (40.25, -105.10)})
    df = run(tmp_path)
    g = df[(df.station_id == "B2") & (df.channel == "metadata")]
    assert len(g) == 1 and "km" in g.iloc[0].note


def test_corrupt_gps_lines_flagged_only_when_unusual(tmp_path):
    data, meta = make_pack(tmp_path)
    path = os.path.join(tmp_path, "gps", "C3.nmea")
    lines = open(path).read().splitlines()
    for i in range(5, 120, 4):
        lines[i] = lines[i][:-3] + "*00"            # break checksum
    open(path, "w").write("\n".join(lines) + "\n")
    df = run(tmp_path)
    assert ((df.station_id == "C3") & (df.issue == "GPS sentences corrupted")).sum() == 1
    assert not (df.station_id == "A1").any() or not ((df.station_id == "A1") & (df.channel == "metadata")).any()


# ------------------------------------------------------------------ robustness -----------------
def test_works_with_unseen_station_names(tmp_path):
    make_pack(tmp_path, names=["north", "south", "east", "west", "hill", "dam"])
    df = run(tmp_path)
    assert len(real_problems(df)) == 0


def test_runs_without_stations_csv_or_gps(tmp_path):
    make_pack(tmp_path, with_gps=False, with_stations=False)
    run(tmp_path)           # must not raise


def test_malformed_rows_do_not_crash(tmp_path):
    def edit(d):
        d["A1"].loc[100, "timestamp_utc"] = "not a time"
        d["A1"]["temp_c"] = d["A1"]["temp_c"].astype(object)
        d["A1"].loc[200, "temp_c"] = "ERR"
    df = _inject(tmp_path, edit)
    assert ((df.station_id == "A1") & (df.issue == "unparseable timestamps")).any()
    assert ((df.station_id == "A1") & (df.issue == "non-numeric text in data")).any()


def test_original_data_is_never_modified(tmp_path):
    data, _ = make_pack(tmp_path)
    before = open(os.path.join(tmp_path, "data", "A1.csv")).read()
    run(tmp_path)
    assert open(os.path.join(tmp_path, "data", "A1.csv")).read() == before


def test_empty_folder_gives_clear_error(tmp_path, capsys):
    assert main([str(tmp_path)]) == 2
    assert "no station CSV files" in capsys.readouterr().err


def test_output_schema(tmp_path, monkeypatch):
    make_pack(tmp_path / "pack")
    monkeypatch.chdir(tmp_path)
    assert main([str(tmp_path / "pack")]) == 0
    out = pd.read_csv(tmp_path / "flags.csv")
    assert list(out.columns) == COLUMNS
    assert set(out.action) <= {"exclude", "correct", "keep"}
    for c in ("start_utc", "end_utc"):
        assert out[c].astype(str).map(lambda s: bool(re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d", s))).all()
    assert (out.note.str.len() > 0).all()


def test_report_is_built_from_the_flags(tmp_path, monkeypatch):
    from src.report_generator import build_report
    data, meta = make_pack(tmp_path / "pack", days=21)
    data["B2"].loc[400:440, "temp_c"] = 3.3            # one fault to talk about
    write_pack(tmp_path / "pack", data, meta)
    flags, ctx = run_checks(str(tmp_path / "pack"))
    monkeypatch.chdir(tmp_path)
    stats = build_report(flags, ctx)
    page = open(tmp_path / "report.html", encoding="utf-8").read()
    assert "B2" in page and "froze" in page
    assert 0 < stats["net_ok"] <= 1 and stats["labels"]["A1"] == "Reliable"
