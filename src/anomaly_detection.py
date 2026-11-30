

from __future__ import annotations
import math
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from .flag_generator import group_mask, make_flag
from .maintenance import notes_near
from .solar import SOLAR_CONSTANT, solar_elevation_deg

SENTINELS = {-40.0, 85.0, -127.0, -999.0, -9999.0, 999.0, 9999.0, 255.0}   # typical "sensor error" codes
SPIKE_FLOOR = {"temp_c": 5.0, "rh_pct": 25.0, "pressure_hpa": 4.0, "wind_kmh": 30.0}  # min jump, physical units
SPIKE_K = 8.0               # jump must exceed 8 robust standard deviations of the local scatter
SPIKE_MAX_LEN = 3           # a "spike" lasts at most 3 readings; longer changes are not spikes
STUCK_ALPHA = 0.01          # tolerated expected number of false stuck runs per station-channel
STUCK_MIN_LEN = 12          # never call fewer than 12 readings (2 h) stuck, so calm-weather plateaus survive
STUCK_CHANNELS = ["temp_c", "rh_pct", "pressure_hpa", "wind_kmh", "wind_dir_deg", "ghi_wm2"]


# =========================== spikes ===============================================================
def detect_spikes(station: str, clean: pd.DataFrame, interval_min: float) -> list:
    """Isolated readings far from the local median (Hampel filter with a physical floor)."""
    flags, step = [], pd.Timedelta(minutes=interval_min)
    for c, floor in SPIKE_FLOOR.items():
        if c not in clean or clean[c].notna().sum() < 50:
            continue
        s = clean[c]
        med = s.rolling(7, center=True, min_periods=4).median()
        r = s - med
        sigma = 1.4826 * r.abs().median()
        thr = max(SPIKE_K * sigma, floor)
        for a, b, n in group_mask(clean.index, r.abs() > thr, 1.5 * step):
            if n > SPIKE_MAX_LEN:
                continue  # persists: a step or a real change, not a spike
            seg = s[a:b]
            local = med[a:b].median()
            code = " (a typical sensor error code)" if any(v in SENTINELS for v in seg.values) else ""
            flags.append(make_flag(station, c, a, b, f"isolated spike in {c}", "exclude",
                                   f"{c} reads {seg.iloc[0]:g}{code} against a local median of {local:.1f}, a jump of {abs(seg.iloc[0] - local):.1f} "
                                   f"(threshold {thr:.1f}) that reverts within {n} reading(s).", n))
    return flags


# =========================== stuck sensors ==========================================================
def _valid_for_stuck(c: str, df: pd.DataFrame, meta: dict) -> pd.Series:
    """Readings where a repeated value is NOT physically normal (calm wind, night, saturation are excluded)."""
    if c == "wind_kmh":
        return df[c] > 0
    if c == "wind_dir_deg":
        return df["wind_kmh"] >= 1 if "wind_kmh" in df else pd.Series(True, index=df.index)
    if c == "rh_pct":
        return df[c] < 99.5
    if c == "ghi_wm2":
        if "lat" in meta and "lon" in meta:
            return (pd.Series(solar_elevation_deg(df.index, meta["lat"], meta["lon"]), index=df.index) > 5) & (df[c] > 5)
        return df[c] > 5
    return pd.Series(True, index=df.index)


def stuck_thresholds(net: dict, metas: dict) -> dict:
    """Minimum run length per channel, derived from how often a healthy sensor repeats its value.

    p = fraction of consecutive reading pairs that are identical (median over stations, so a few
    stuck stations cannot inflate it). A run of n identical readings then has probability ~ p**(n-1);
    we require N * p**(n-1) < STUCK_ALPHA, with N = readings per station.
    """
    out = {}
    for c in STUCK_CHANNELS:
        ps, ns = [], []
        for sid, df in net.items():
            if c not in df:
                continue
            ok = _valid_for_stuck(c, df, metas.get(sid, {}))
            pair = ok & ok.shift(fill_value=False)
            same = (df[c].diff() == 0) & pair
            if pair.sum() > 100:
                ps.append(same.sum() / pair.sum())
                ns.append(pair.sum())
        if not ps:
            continue
        p = float(np.clip(np.median(ps), 1e-3, 0.9))
        N = float(np.median(ns))
        n_min = max(STUCK_MIN_LEN, math.ceil(1 + math.log(STUCK_ALPHA / N) / math.log(p)))
        out[c] = dict(n_min=n_min, p=p, N=N)
    return out


def detect_stuck(station: str, clean: pd.DataFrame, meta: dict, thr: dict, interval_min: float) -> list:
    flags = []
    for c, info in thr.items():
        if c not in clean:
            continue
        ok = _valid_for_stuck(c, clean, meta)
        x = clean[c].where(ok)
        new_run = (x != x.shift()) | x.isna()
        run_id = new_run.cumsum()
        lengths = x.groupby(run_id).transform("size")
        long_run = x.notna() & (lengths >= info["n_min"])
        for a, b, n in group_mask(clean.index, long_run, pd.Timedelta(minutes=1.5 * interval_min)):
            val = clean.loc[a, c]
            log10p = (n - 1) * math.log10(info["p"])
            flags.append(make_flag(station, c, a, b, "sensor stuck at constant value", "exclude",
                                   f"{c} repeats exactly {val:g} for {n} consecutive readings ({n * interval_min / 60:.1f} h); healthy sensors repeat a value "
                                   f"only {info['p']:.0%} of the time, so this has probability about 1e{log10p:.0f}.", n))
    return flags


# =========================== humidity saturation =====================================================
def check_rh_saturation(station: str, clean: pd.DataFrame, rh_others: pd.Series, meta: dict, interval_min: float, mlog=None) -> list:
    """Long runs at ~100% RH: genuine fog/cloud or a failed sensor? Decide with the neighbours and the sun."""
    if "rh_pct" not in clean:
        return []
    flags, step = [], pd.Timedelta(minutes=interval_min)
    rh = clean["rh_pct"]
    for a, b, n in group_mask(clean.index, rh >= 99.5, 3 * step):
        if n < 18:   # shorter than 3 h: ordinary saturation, nothing to say
            continue
        w = clean[a:b]
        share_over = float((w.rh_pct > 100).mean())
        neigh = float(rh_others[a:b].median()) if rh_others is not None else float("nan")
        kt_txt = ""
        if "ghi_wm2" in clean and "lat" in meta and "lon" in meta:
            el = solar_elevation_deg(w.index, meta["lat"], meta["lon"])
            day = el > 10
            if day.sum() >= 6:
                kt = float(np.median(w.ghi_wm2.values[day] / (SOLAR_CONSTANT * np.sin(np.radians(el[day])))))
                kt_txt = f" and a sunshine ratio of {kt:.2f} (1 = clear, <0.3 = overcast)"
        fault = share_over >= 0.2 or (not math.isnan(neigh) and neigh < 80)
        dur = n * interval_min / 60
        if fault:
            if share_over > 0:      # only the physically impossible part is condemned; an earlier genuine wet spell is not
                over_ts = w.index[(w.rh_pct > 100).values]
                a, b = over_ts[0], over_ts[-1]
                w = clean[a:b]
                n = len(w)
                dur = n * interval_min / 60
            flags.append(make_flag(station, "rh_pct", a, b, "humidity pinned at or above 100%", "exclude",
                                   f"rh_pct sits at {w.rh_pct.min():g}-{w.rh_pct.max():g}% for {dur:.0f} h ({share_over:.0%} of the run above the physical maximum of 100) while the other "
                                   f"stations' median is {neigh:.0f}%{kt_txt}, so this is a failed sensor, not fog."
                                   + notes_near(mlog, station, a + (b - a) / 2, days=(b - a).days / 2 + 1.5, topic="humidity"), n, neigh=neigh, dur_h=dur))
        else:
            flags.append(make_flag(station, "rh_pct", a, b, "long saturation, corroborated", "keep",
                                   f"rh_pct stays at about 100% for {dur:.0f} h but the other stations' median is {neigh:.0f}%{kt_txt}, consistent with real fog or cloud.", n))
    return flags


# =========================== rain =====================================================================
RAIN_EXTREME_MM_H = 20.0   # an hour this wet is a once-in-years downpour for a mountain front
RAIN_KEEP_MM_H = 5.0       # heavy rain worth explaining as genuine when neighbours agree


def check_rain(net: dict, mlog) -> list:
    """Heavy rain: genuine if neighbouring stations also saw rain within +-2 h, suspect if only one station did."""
    flags = []
    R = pd.DataFrame({s: d["rain_mm"] for s, d in net.items() if "rain_mm" in d})
    if R.shape[1] < 3:
        return flags
    H = R.resample("h").sum(min_count=1)
    for s in H.columns:
        cands = []
        for h, val in H[s].dropna().items():
            if val < RAIN_KEEP_MM_H:
                continue
            win = H.drop(columns=s).loc[h - pd.Timedelta(hours=2): h + pd.Timedelta(hours=2)]
            peak = win.max()
            need = max(1.0, val / 4)
            c = int((peak >= need).sum())
            cands.append((h, val, c, float(peak.max())))
        wet = [x for x in cands if x[1] >= RAIN_EXTREME_MM_H and x[2] == 0]
        if wet:
            hours = pd.DatetimeIndex([x[0] for x in wet])
            for a, b, n in group_mask(hours, np.ones(len(hours), bool), pd.Timedelta(hours=1)):
                r = net[s]["rain_mm"][a: b + pd.Timedelta(minutes=59)]
                pos = r[r > 0]
                tot = float(r.sum())
                peakv = [x for x in wet if a <= x[0] <= b][0]
                first = pos.index[0]
                flags.append(make_flag(s, "rain_mm", first, pos.index[-1], "implausible rain burst, no other station agrees", "exclude",
                                       f"{tot:.1f} mm fell in {len(pos)} readings (up to {pos.max():g} mm per 10 min = {pos.max() * 6:.0f} mm/h) while "
                                       + ("no other station recorded any rain" if peakv[3] < 0.05 else f"no other station recorded more than {peakv[3]:.1f} mm in an hour")
                                       + " within 2 h." + notes_near(mlog, s, first, topic="rain"), len(pos), mm=tot, peak=float(pos.max())))
        genuine = [x for x in cands if x[1] < RAIN_EXTREME_MM_H or x[2] > 0]
        genuine = [x for x in genuine if x[2] >= 2]
        if genuine:
            h, val, c, _ = max(genuine, key=lambda x: x[1])        # strongest corroborated event per station
            r = net[s]["rain_mm"][h: h + pd.Timedelta(minutes=59)]
            pos = r[r > 0]
            flags.append(make_flag(s, "rain_mm", pos.index[0], pos.index[-1], "heavy rain, corroborated", "keep",
                                   f"{val:.1f} mm in one hour is the heaviest of the period here, and {c} other stations also recorded rain within 2 h, so it is a real storm.", len(pos)))
    return flags


# =========================== strong wind that is real ===============================================
WIND_EVENT_MIN_STATIONS = 3   # an event is "network-wide" when at least 3 stations are simultaneously extreme


def check_wind_events(net: dict) -> list:
    """The strongest network-wide wind hour: stations in their own top 1% at the same time are real, not faulty (keep)."""
    flags = []
    W = pd.DataFrame({s: d["wind_kmh"] for s, d in net.items() if "wind_kmh" in d})
    if W.shape[1] < WIND_EVENT_MIN_STATIONS:
        return flags
    extreme = W >= W.quantile(0.99)
    hourly = extreme.astype(int).resample("h").max() > 0
    count = hourly.sum(axis=1)
    if count.max() < WIND_EVENT_MIN_STATIONS:
        return flags
    h = count.idxmax()
    for s in W.columns:
        w = W[s][h: h + pd.Timedelta(minutes=59)]
        w = w[extreme[s][h: h + pd.Timedelta(minutes=59)]]
        if w.empty:
            continue
        flags.append(make_flag(s, "wind_kmh", w.index[0], w.index[-1], "strong wind, corroborated", "keep",
                               f"{w.max():g} km/h is in this station's top 1% and {int(count[h]) - 1} other stations were in theirs within the same hour, "
                               f"so this is one real network-wide wind event.", len(w)))
    return flags


# =========================== level shifts against the network ========================================
# (channel, variant, kind, floor)  kind: add = additive offset, ratio = multiplicative scale
STEP_CONFIG = [("pressure_hpa", "all", "add", 1.0), ("temp_c", "night", "add", 1.0),
               ("rh_pct", "all", "add", 8.0), ("wind_kmh", "all", "ratio", 0.35)]
UNIT_FACTORS = {3.6: "m/s reported as km/h", 1.609: "mph reported as km/h", 1.852: "knots reported as km/h"}
MIN_SEG_DAYS = 5
PEER_ELEV_M = 500           # temperature and humidity are only compared with stations within +-500 m elevation (lapse-rate effects)
MIN_PEERS = 3


def find_changepoints(v: pd.Series, floor: float, min_seg: int = MIN_SEG_DAYS, depth: int = 2) -> list:
    """Positions where a new level starts (binary segmentation on a daily series).

    A split is kept only if the medians differ by more than the physical floor AND by more than
    3 robust standard deviations of the day-to-day noise AND a Mann-Whitney test gives p < 0.001.
    """
    n = len(v)
    if depth == 0 or n < 2 * min_seg:
        return []
    vals = v.values
    best_d, best_k = 0.0, None
    for k in range(min_seg, n - min_seg + 1):
        d = abs(np.median(vals[k:]) - np.median(vals[:k]))
        if d > best_d:
            best_d, best_k = d, k
    if best_k is None or best_d < floor:
        return []
    k = best_k
    resid = np.r_[vals[:k] - np.median(vals[:k]), vals[k:] - np.median(vals[k:])]
    sigma = 1.4826 * np.median(np.abs(resid))
    if best_d < 3 * sigma or mannwhitneyu(vals[:k], vals[k:]).pvalue > 1e-3:
        return []
    left = find_changepoints(v.iloc[:k], floor, min_seg, depth - 1)
    right = [k + x for x in find_changepoints(v.iloc[k:], floor, min_seg, depth - 1)]
    return left + [k] + right


def _refine(res: pd.Series, day_start: pd.Timestamp, window: int = 36) -> pd.Timestamp:
    """Locate the changepoint to the reading, scanning +-2 days around the daily estimate.

    Scores every candidate with |median(after) - median(before)|. Median windows give a flat
    top (a plateau) around the true step, so we take the middle of the plateau, not its first point.
    """
    r = res.dropna()
    lo = max(r.index.searchsorted(day_start - pd.Timedelta(days=2)), window)
    hi = min(r.index.searchsorted(day_start + pd.Timedelta(days=3)), len(r) - window)
    if hi <= lo:
        return day_start
    pos = np.arange(lo, hi)
    score = np.array([abs(np.median(r.values[i:i + window]) - np.median(r.values[i - window:i])) for i in pos])
    top = pos[score >= 0.98 * score.max()]
    centre = int(np.median(top))
    # second stage: best two-level fit (least absolute deviation) within +-window of the plateau centre
    w = window * 2
    vals = r.values
    best, best_i = np.inf, centre
    for i in range(max(centre - window, w // 2), min(centre + window, len(r) - w // 2)):
        a, b = vals[max(i - w, 0):i], vals[i:i + w]
        cost = np.abs(a - np.median(a)).sum() + np.abs(b - np.median(b)).sum()
        if cost < best:
            best, best_i = cost, i
    return r.index[best_i]


def _merge_small_steps(daily: pd.Series, cps: list, floor: float, ratio: bool) -> list:
    """Binary segmentation can leave an extra boundary inside one regime; drop boundaries whose level change is below the floor."""
    cps = list(cps)
    changed = True
    while changed and cps:
        changed = False
        b = [0] + cps + [len(daily)]
        med = [np.median(daily.values[b[i]:b[i + 1]]) for i in range(len(b) - 1)]
        diffs = [abs(math.log(max(med[i + 1], 1e-6) / max(med[i], 1e-6))) if ratio else abs(med[i + 1] - med[i]) for i in range(len(med) - 1)]
        small = int(np.argmin(diffs))
        if diffs[small] < (math.log(1 + floor) if ratio else floor):
            cps.pop(small)
            changed = True
    return cps


def level_shift_flags(net: dict, metas: dict, mlog, interval_min: float) -> list:
    """Find sustained level changes in one station relative to its peers, per channel."""
    flags = []
    if len(net) < 4:
        return flags      # need several neighbours to build a trustworthy reference
    step = pd.Timedelta(minutes=interval_min)
    for ch, variant, kind, floor in STEP_CONFIG:
        have = {s: d for s, d in net.items() if ch in d}
        if len(have) < 4:
            continue
        X = pd.DataFrame({s: d[ch] for s, d in have.items()})
        absolute = False
        if ch == "pressure_hpa" and all("elevation_m" in metas.get(s, {}) for s in X.columns):
            for s in X.columns:      # reduce to sea level so stations at different heights are comparable
                X[s] = X[s] * (1 - 2.25577e-5 * metas[s]["elevation_m"]) ** -5.25588
            absolute = True
        if variant != "all":
            m = pd.DataFrame(index=X.index)
            for s in X.columns:
                if "lat" in metas.get(s, {}):
                    el = solar_elevation_deg(X.index, metas[s]["lat"], metas[s]["lon"])
                    m[s] = el > 10 if variant == "day" else el < -6
                else:
                    m[s] = pd.Series(True, index=X.index)
            X = X.where(m)
        base = X.median()
        for s in X.columns:
            # reference stations: temperature/humidity use elevation peers only; pressure (reduced) and wind use everyone
            if kind == "add" and not absolute and "elevation_m" in metas.get(s, {}):
                refs = [o for o in X.columns if o != s and "elevation_m" in metas.get(o, {})
                        and abs(metas[o]["elevation_m"] - metas[s]["elevation_m"]) <= PEER_ELEV_M]
            else:
                refs = [o for o in X.columns if o != s]
            if len(refs) < MIN_PEERS:
                continue
            others = X[refs]
            if kind == "ratio":
                M = X.resample("D").mean()
                res = (M[s] / M[refs].median(axis=1)).replace([np.inf, -np.inf], np.nan)
                daily = res.dropna()
                # sample-level series for locating the change: 6-hour mean ratio
                roll = X.rolling(36, min_periods=18).mean()
                res_fine = (roll[s] / roll[refs].median(axis=1)).replace([np.inf, -np.inf], np.nan)
            else:
                if absolute:
                    res = X[s] - others.median(axis=1)
                else:
                    res = (X[s] - base[s]) - (others - base[refs]).median(axis=1)
                daily = res.resample("D").median().dropna()
                res_fine = res
            cps = _merge_small_steps(daily, find_changepoints(daily, floor), floor, kind == "ratio")
            if not cps:
                continue
            bounds = [0] + cps + [len(daily)]
            levels = [float(np.median(daily.values[bounds[i]:bounds[i + 1]])) for i in range(len(bounds) - 1)]
            if kind == "ratio":
                ok = int(np.argmin([abs(math.log(max(l, 1e-6))) for l in levels]))
            elif absolute:
                ok = int(np.argmin([abs(l) for l in levels]))
            else:
                ok = 0                       # no absolute reference: earlier regime is assumed to be the baseline
            starts = [X.index[0]]
            for k in cps:
                starts.append(_refine(res_fine, daily.index[k], 12 if variant != "all" else 36))
            ends = [t - step for t in starts[1:]] + [X.index[-1]]
            txt_ref = f"{len(refs)} {'peer' if kind == 'add' and not absolute else 'other'} stations"
            for i in range(len(levels)):
                if i == ok:
                    continue
                t0, t1 = starts[i], ends[i]
                seg_res = res[t0:t1].dropna()
                ok_res = res[starts[ok]:ends[ok]].dropna()
                nrows = int(X[s][t0:t1].notna().sum())
                if kind == "ratio":
                    fac = levels[ok] / levels[i]
                    hit = next((f for f in UNIT_FACTORS if abs(fac / f - 1) < 0.07 or abs(fac * f - 1) < 0.07), None)
                    if hit:
                        mult = hit if abs(fac / hit - 1) < 0.07 else 1 / hit
                        flags.append(make_flag(s, ch, t0, t1, "wind speed scale changed", "correct",
                                               f"Wind here averages {levels[i]:.2f}x the neighbours' versus {levels[ok]:.2f}x otherwise; the ratio matches {UNIT_FACTORS[hit]}, "
                                               f"so multiply by {mult:.3g} (= {levels[ok]:.2f}/{levels[i]:.2f}, {txt_ref} as reference)." + notes_near(mlog, s, t0, topic="wind"), nrows, ratio=levels[i], mult=mult))
                    else:
                        flags.append(make_flag(s, ch, t0, t1, "wind speed scale changed", "exclude",
                                               f"Wind here averages {levels[i]:.2f}x the neighbours' versus {levels[ok]:.2f}x otherwise and the ratio matches no known unit change, "
                                               f"so no correction is defensible." + notes_near(mlog, s, t0, topic="wind"), nrows))
                    continue
                off = levels[i] - levels[ok]
                if ch == "pressure_hpa":
                    mad = lambda a: 1.4826 * np.median(np.abs(a - np.median(a))) if len(a) else np.nan
                    stable = mad(seg_res.values) <= 2 * mad(ok_res.values) + 0.2
                    base_txt = (f"Sea-level-reduced pressure here minus the median of {txt_ref} was {levels[ok]:+.1f} hPa before and {levels[i]:+.1f} hPa after the step "
                                f"(the other stations agree with each other within about 1 hPa), a shift of {off:+.1f} hPa")
                    # `off` is in sea-level-reduced units; convert back to the station's own pressure scale before advising a correction
                    raw_off = off * (1 - 2.25577e-5 * metas[s]["elevation_m"]) ** 5.25588 if absolute else off
                    if stable:
                        flags.append(make_flag(s, ch, t0, t1, "pressure level step", "correct",
                                               base_txt + f"; subtract {raw_off:.1f} hPa from the logged station pressure in this period (same shift converted back from sea level; scatter unchanged, so it is a constant offset)." + notes_near(mlog, s, t0, topic="pressure"), nrows, raw_off=raw_off))
                    else:
                        flags.append(make_flag(s, ch, t0, t1, "pressure level step", "exclude",
                                               base_txt + " and the scatter also changed, so no constant correction is defensible." + notes_near(mlog, s, t0, topic="pressure"), nrows))
                    continue
                if ch == "temp_c":
                    label = {"day": "daytime temperature bias", "night": "night-time temperature offset"}[variant]
                    unit = "degC"
                else:
                    label, unit = "humidity level shift", "%"
                when = {"day": " in daytime (sun >10 degrees up)", "night": " at night", "all": ""}[variant]
                flags.append(make_flag(s, ch, t0, t1, label, "exclude",
                                       f"{ch}{when} runs {off:+.1f} {unit} relative to {txt_ref} in this period versus the earlier regime (daily medians, Mann-Whitney p<0.001); "
                                       f"no reference proves which level is right, so exclude{' the daytime readings' if variant == 'day' else ''}." + notes_near(mlog, s, t0, topic="temp" if ch == "temp_c" else "humidity"), nrows))
    return flags


# =========================== sunlight-dependent temperature bias =====================================
HEAT_HALF_WINDOW_DAYS = 3      # slope fitted over centred 7-day windows
HEAT_MIN_POINTS = 100          # daytime readings needed in a window
HEAT_BASELINE_DAYS = 10        # a station's own early slope is its normal
HEAT_MIN_DELTA = 0.2           # degC per 100 W/m2 (about 1.6 degC at 800 W/m2): beyond typical sensor accuracy
HEAT_MIN_DAYS = 5              # must persist, not a few sunny days


def solar_heating_bias(net: dict, metas: dict, mlog, interval_min: float) -> list:
    """Temperature that warms up too much in sunshine relative to peers (failing radiation shield, paint, blocked vents).

    For each station we regress (temperature - median of elevation peers) on sunlight over sliding 7-day windows.
    A healthy station has a slope near its own early value; a growing slope means sunshine is heating the sensor.
    """
    flags, rows = [], {}
    T = pd.DataFrame({s: d["temp_c"] for s, d in net.items() if "temp_c" in d})
    for s in T.columns:
        m = metas.get(s, {})
        if "elevation_m" not in m or "lat" not in m or "ghi_wm2" not in net[s]:
            continue
        refs = [o for o in T.columns if o != s and "elevation_m" in metas.get(o, {})
                and abs(metas[o]["elevation_m"] - m["elevation_m"]) <= PEER_ELEV_M]
        if len(refs) < MIN_PEERS:
            continue
        r = T[s] - T[refs].median(axis=1)
        g = net[s]["ghi_wm2"].reindex(T.index)
        el = pd.Series(solar_elevation_deg(T.index, m["lat"], m["lon"]), index=T.index)
        d = pd.DataFrame({"r": r, "g": g})[(el > 5) & (g > 50)].dropna()
        sl = {}
        for day in pd.date_range(T.index[0].normalize(), T.index[-1].normalize()):
            w = d[day - pd.Timedelta(days=HEAT_HALF_WINDOW_DAYS): day + pd.Timedelta(days=HEAT_HALF_WINDOW_DAYS, hours=23)]
            if len(w) >= HEAT_MIN_POINTS and w.g.std() > 0:
                sl[day] = np.polyfit(w.g, w.r, 1)[0] * 100
        if len(sl) >= 14:
            rows[s] = pd.Series(sl)
    if len(rows) < 3:
        return flags
    delta = {s: v - v.iloc[:HEAT_BASELINE_DAYS].median() for s, v in rows.items()}
    allv = pd.concat(delta.values())
    sigma = 1.4826 * (allv - allv.median()).abs().median()
    thr = max(HEAT_MIN_DELTA, 4 * sigma)
    for s, dv in delta.items():
        idx = pd.DatetimeIndex(dv.index)
        for a, b, n in group_mask(idx, (dv >= thr).values, pd.Timedelta(days=1.5)):
            if n < HEAT_MIN_DAYS:
                continue
            t0 = a - pd.Timedelta(days=0) + pd.Timedelta(minutes=interval_min)
            t1 = min(b + pd.Timedelta(hours=23, minutes=50), T.index[-1])
            late = float(dv[b])
            # onset: start of the unbroken stretch, ending at this run, where the slope had already left its normal by half the threshold
            half = dv[:b] >= thr / 2
            onset = a
            for day in reversed(list(dv[:a].index)):
                if half[day]:
                    onset = day
                else:
                    break
            base = float(rows[s].iloc[:HEAT_BASELINE_DAYS].median())
            flags.append(make_flag(s, "temp_c", t0, t1, "daytime temperature bias growing with sunshine", "exclude",
                                   f"Versus its elevation peers this station reads {base:+.2f} degC per 100 W/m2 of sunshine early on but up to {base + late:+.2f} later "
                                   f"(change {late:+.2f}, network noise {sigma:.2f}), i.e. about {(base + late) * 8:+.1f} degC at 800 W/m2; exclude daytime readings, night readings still agree; the drift first departs from normal around {onset:%Y-%m-%d}."
                                   + notes_near(mlog, s, onset, days=20, topic="temp"), int(n * 60), at800=(base + late) * 8, onset=onset, base=base, late=base + late))
    return flags
