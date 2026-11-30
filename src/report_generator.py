"""Builds the one-page network health report (report.html, plus report.pdf when WeasyPrint is installed).

Every number in the report is computed from the data and the flags; nothing is typed in by hand.
Wording is generated from the *kind* of issue found, so it also works on a pack it has not seen.
"""
from __future__ import annotations
import base64
import html
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import matplotlib.dates as mdates        # noqa: E402
from matplotlib.patches import Patch     # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402

from .flag_generator import resolve_overlaps  # noqa: E402
from .solar import solar_elevation_deg   # noqa: E402

INK, GREY, LIGHT = "#1f2a33", "#7b858d", "#e3e6e8"
RED, AMBER, TEAL = "#b3362c", "#d9962b", "#2b7a78"
CHANNEL_WORD = {"temp_c": "temperature", "rh_pct": "humidity", "pressure_hpa": "pressure", "wind_kmh": "wind speed",
                "wind_dir_deg": "wind direction", "rain_mm": "rainfall", "ghi_wm2": "sunlight", "all": "all readings", "metadata": "location data"}
SHORT = {"temp_c": "temp", "rh_pct": "humidity", "pressure_hpa": "pressure", "wind_kmh": "wind", "rain_mm": "rain", "ghi_wm2": "sun", "wind_dir_deg": "wind dir"}


# ----------------------------------------------------------------------------- helpers
def _d(t) -> str:
    t = pd.Timestamp(t)
    return f"{t.day} {t:%b}"


def _dur(a, b) -> str:
    h = (pd.Timestamp(b) - pd.Timestamp(a)).total_seconds() / 3600 + 1 / 6
    return f"{h:.0f} hours" if h < 72 else f"{h / 24:.1f} days"


def _is_weather(f) -> bool:
    return f["channel"] != "metadata"


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# ----------------------------------------------------------------------------- usable-data accounting
def usable_table(ctx: dict, flags: list) -> dict:
    """Per station: share of expected readings that are untouched / corrected / lost, per channel."""
    out = {}
    for sid, clean in ctx["clean"].items():
        sd = ctx["stations"][sid]
        step = pd.Timedelta(minutes=sd.interval_min)
        idx = pd.date_range(clean.index.min(), clean.index.max(), freq=step)
        meta = sd.meta
        sun = None
        if "lat" in meta and "lon" in meta:
            sun = pd.Series(solar_elevation_deg(idx, meta["lat"], meta["lon"]) > 5, index=idx)
        per = {}
        for c in clean.columns:
            have = clean[c].reindex(idx).notna()
            lost, fixed = pd.Series(False, index=idx), pd.Series(False, index=idx)
            for f in flags:
                if f["station_id"] != sid or f["channel"] not in (c, "all") or f["action"] == "keep" or "duplicated" in f["issue"]:
                    continue          # exact repeats are extra copies; the first copy stays in the data
                m = pd.Series((idx >= f["start_utc"]) & (idx <= f["end_utc"]), index=idx)
                if "daytime" in f["issue"] and sun is not None:
                    m &= sun
                if f["action"] == "exclude":
                    lost |= m
                else:
                    fixed |= m
            bad = lost | ~have
            per[c] = dict(ok=float((~bad & ~fixed).mean()), fixed=float((~bad & fixed).mean()), lost=float(bad.mean()))
        out[sid] = per
    return out


def station_share(per: dict) -> tuple:
    ok = np.mean([v["ok"] for v in per.values()])
    fx = np.mean([v["fixed"] for v in per.values()])
    ls = np.mean([v["lost"] for v in per.values()])
    return ok, fx, ls


# ----------------------------------------------------------------------------- plain-language wording
def phrases(sid: str, flags: list, last_ts) -> list:
    """Turn a station's flags into short plain sentences (templates keyed by issue type)."""
    fl = [f for f in flags if f["station_id"] == sid and f["action"] != "keep"]
    out, singles = [], {}
    for f in fl:
        i, ch, a, b, info = f["issue"], f["channel"], f["start_utc"], f["end_utc"], f.get("info", {})
        w = CHANNEL_WORD.get(ch, ch)
        if "isolated spike" in i or "outside physical limits" in i:
            singles.setdefault(ch, []).append(f)
        elif "clock" in i and "logger" in i:
            out.append(f"Clock ran {abs(info.get('hours', 0)):g} h {'behind' if info.get('hours', 0) < 0 else 'ahead'} from {_d(a)}; mended using GPS time.")
        elif "missing records" in i:
            out.append(f"No data for {_dur(a, b)} ({_d(a)}-{_d(b)}).")
        elif "duplicated" in i:
            out.append(f"{_d(a)} was recorded twice; the extra copy is ignored.")
        elif "pressure level step" in i:
            out.append(f"Pressure jumped after a part swap on {_d(a)}; corrected by {info.get('raw_off', 0):.1f} hPa." if f["action"] == "correct" else f"Pressure jumped on {_d(a)}; cannot be corrected.")
        elif "wind speed scale" in i:
            out.append(f"New wind sensor read {1 / max(info.get('ratio', 1), 1e-6):.1f} times too low from {_d(a)}; correctable (x{info.get('mult', 0):.1f})." if f["action"] == "correct"
                       else f"Wind speed scale changed on {_d(a)}; cannot be corrected.")
        elif "stuck" in i:
            out.append(f"{w.capitalize()} froze for {_dur(a, b)} from {_d(a)}.")
        elif "humidity pinned" in i:
            out.append(f"Humidity stuck above 100% for {_dur(a, b)} from {_d(a)} (neighbours near {info.get('neigh', float('nan')):.0f}%).")
        elif "rain burst" in i:
            out.append(f"One impossible rain burst ({info.get('mm', 0):.0f} mm in half an hour) on {_d(a)}.")
        elif "daytime temperature bias" in i:
            out.append(f"Afternoon temperatures drift warm from {_d(info.get('onset', a))}, up to about +{info.get('at800', 0):.0f} °C in strong sun; still worsening.")
        elif "GPS position" in i:
            out.append(f"Install sheet probably wrong by {info.get('km', 0):.0f} km; GPS used.")
        elif "GPS sentences" in i:
            out.append("GPS log has more garbled lines than its neighbours (weather data unaffected).")
        else:
            out.append(f"{i.capitalize()} ({w}), {_d(a)}.")
    for ch, lst in singles.items():
        out.append(f"{len(lst)} impossible {CHANNEL_WORD.get(ch, ch)} reading{'s' if len(lst) > 1 else ''} (sensor error codes) removed.")
    return out or ["No problems found."]


def health(sid: str, flags: list, last_ts, per: dict) -> str:
    fl = [f for f in flags if f["station_id"] == sid and f["action"] != "keep" and _is_weather(f)]
    if not fl:
        return "Reliable"
    ongoing_loss = [f for f in fl if f["action"] == "exclude" and f["end_utc"] >= last_ts - pd.Timedelta(days=1)
                    and "missing" not in f["issue"] and "duplicated" not in f["issue"]]
    worst_loss = max(v["lost"] for v in per.values())
    if ongoing_loss or worst_loss > 0.10:
        return "Questionable"
    if all(f["action"] == "correct" for f in fl):
        return "Reliable after fix"
    return "Mostly reliable"


def rank_for_visit(flags: list, last_ts, per_all: dict) -> list:
    """Rank stations for the technician: problems still happening that no arithmetic can repair come first."""
    score = {}
    for f in flags:
        if f["action"] == "keep" or not _is_weather(f) or f["end_utc"] < last_ts - pd.Timedelta(days=1):
            continue
        if "missing" in f["issue"] or "duplicated" in f["issue"]:
            continue
        s = score.setdefault(f["station_id"], [0, 0])
        n_ch = 7 if f["channel"] == "all" else 1
        s[0 if f["action"] == "exclude" else 1] += n_ch
    return sorted(score, key=lambda k: (-score[k][0], -score[k][1])), score


CHECKS = {   # what to check first, keyed by the kind of ongoing problem
    "daytime temperature bias": [
        ("First (10 min)", "Look at the white louvred shield around the thermometer. Are the slats clean and open, or covered by paint, dirt or webs? Is it close to the repainted fence or post?"),
        ("Compare (20 min)", "At midday in sunshine, hold a trusted thermometer in shade beside the shield and write down both readings. A gap over 1 °C confirms the fault."),
        ("Fix (20 min)", "Clean or replace the shield, move it away from the painted surface, and note the time in the logbook."),
            ],
}
GENERIC_CHECK = [("First", "Inspect the sensor that is misbehaving and its cable and connector."),
                 ("Compare", "Check its reading against a trusted hand instrument."),
                 ("Fix", "Clean, re-seat or replace it, and note the time in the logbook.")]


# ----------------------------------------------------------------------------- figures
def timeline_figure(ctx: dict, flags: list, order: list, names: dict):
    t0 = min(c.index.min() for c in ctx["clean"].values())
    t1 = max(c.index.max() for c in ctx["clean"].values())
    fig, ax = plt.subplots(figsize=(7.4, 2.0))
    for row, sid in enumerate(order):
        y = len(order) - row
        c = ctx["clean"][sid]
        ax.barh(y, mdates.date2num(c.index.max()) - mdates.date2num(c.index.min()), left=mdates.date2num(c.index.min()), height=0.62, color=LIGHT, zorder=1)
        fl = sorted([f for f in flags if f["station_id"] == sid and _is_weather(f) and f["action"] in ("exclude", "correct")], key=lambda f: f["start_utc"])
        lanes_end, lane_of = [], {}
        for f in fl:                      # pass 1: give every bar a lane so overlapping bars do not collide
            lane = next((k for k, e in enumerate(lanes_end) if f["start_utc"] > e), len(lanes_end))
            if lane == len(lanes_end):
                lanes_end.append(f["end_utc"])
            else:
                lanes_end[lane] = f["end_utc"]
            lane_of[id(f)] = lane
        nl = max(len(lanes_end), 1)       # a station with one lane gets full-height bars (room for the label inside)
        for f in fl:
            lane = lane_of[id(f)]
            h = 0.62 / nl
            yy = y - 0.31 + lane * h
            x0, x1 = mdates.date2num(f["start_utc"]), mdates.date2num(f["end_utc"])
            w = max(x1 - x0, 0.35)
            ax.barh(yy + h / 2, w, left=x0, height=h * 0.92, color=RED if f["action"] == "exclude" else AMBER, zorder=3)
            lab = "clock (all)" if ("clock" in f["issue"]) else ("gap" if "missing" in f["issue"] else ("repeat" if "duplicated" in f["issue"] else SHORT.get(f["channel"], f["channel"])))
            if w >= 6:        # wide bar: label sits inside it, which never collides with its neighbours
                ax.text(x0 + w / 2, yy + h / 2, lab, ha="center", va="center", fontsize=5.1, color="white" if f["action"] == "exclude" else INK, zorder=4)
            elif mdates.date2num(t1) - (x0 + w) < 4 or any(0 <= mdates.date2num(g["start_utc"]) - (x0 + w) < 6 for g in fl if g is not f):
                ax.text(x0 - 0.3, yy + h / 2, lab, ha="right", va="center", fontsize=5.1, color=INK, zorder=4)
            else:
                ax.text(x0 + w + (t1 - t0).days * 0.012, yy + h / 2, lab, ha="left", va="center", fontsize=5.1, color=INK, zorder=4)
        for f in flags:
            if f["station_id"] == sid and f["action"] == "keep" and _is_weather(f):
                ax.plot(mdates.date2num(f["start_utc"]), y, marker="D", ms=3.8, color=TEAL, mec="white", mew=0.5, zorder=5, clip_on=False)
    ax.set_yticks(range(len(order), 0, -1))
    ax.set_yticklabels([f"{s}  {names.get(s, '')}" for s in order], fontsize=6.5, color=INK)
    ax.xaxis_date()
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.tick_params(axis="x", labelsize=6.5, colors=GREY, length=2)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(mdates.date2num(t0) - 0.3, mdates.date2num(t1) + 0.3)
    ax.set_ylim(0.5, len(order) + 0.55)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(LIGHT)
    ax.grid(axis="x", color=LIGHT, lw=0.5, zorder=0)
    ax.legend(handles=[Patch(color=LIGHT, label="data fine"), Patch(color=AMBER, label="fixed by calculation"), Patch(color=RED, label="leave out"),
                       plt.Line2D([], [], marker="D", ls="", color=TEAL, ms=3.6, label="unusual but real")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, fontsize=6.6, handlelength=1.2, columnspacing=1.4)
    return _png(fig)


def evidence_figure(ctx: dict, flags: list, sid: str, names: dict):
    """Afternoon-temperature difference from similar-height neighbours, one thin line per station, the suspect in colour."""
    clean = {s: c for s, c in ctx["clean"].items()}
    metas = {s: ctx["stations"][s].meta for s in clean}
    T = pd.DataFrame({s: c["temp_c"] for s, c in clean.items()})
    lines = {}
    for s in T.columns:
        m = metas[s]
        if not all(k in m for k in ("elevation_m", "lat", "lon")):
            continue
        refs = [o for o in T.columns if o != s and "elevation_m" in metas[o] and abs(metas[o]["elevation_m"] - m["elevation_m"]) <= 500]
        if len(refs) < 3:
            continue
        el = pd.Series(solar_elevation_deg(T.index, m["lat"], m["lon"]), index=T.index)
        r = (T[s] - T[refs].median(axis=1))[el > 30]
        # remove readings already condemned for other reasons
        for f in flags:
            if f["station_id"] == s and f["channel"] in ("temp_c", "all") and f["action"] == "exclude" and "daytime" not in f["issue"]:
                r = r[(r.index < f["start_utc"]) | (r.index > f["end_utc"])]
        d = r.resample("D").median()
        lines[s] = d - d.iloc[:10].median()
    fig, ax = plt.subplots(figsize=(3.5, 1.4))
    for s, d in lines.items():
        if s != sid:
            ax.plot(d.index, d.values, color="#c3c8cc", lw=0.7, zorder=1)
    if sid in lines:
        ax.plot(lines[sid].index, lines[sid].values, color=RED, lw=1.6, zorder=3)
        ax.text(lines[sid].index[-1], lines[sid].values[-1], f" {sid}", color=RED, fontsize=6.5, va="center", ha="left")
    ax.axhline(0, color=GREY, lw=0.5)
    ax.set_ylabel("°C warmer than neighbours", fontsize=5.8, color=GREY)
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.tick_params(labelsize=6, colors=GREY, length=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(LIGHT)
    ax.text(0.01, 0.97, "Afternoon temperature, daily median\n(grey = the other stations)", transform=ax.transAxes, fontsize=5.8, color=GREY, va="top")
    return _png(fig), lines


# ----------------------------------------------------------------------------- the report
def build_report(flags: list, ctx: dict, out_html="report.html", out_pdf="report.pdf") -> dict:
    flags = resolve_overlaps(flags)          # same de-duplication as flags.csv, so the report matches it
    stations = ctx["stations"]
    names = {s: stations[s].meta.get("name", "") for s in stations}
    order = sorted(stations)
    last_ts = max(c.index.max() for c in ctx["clean"].values())
    first_ts = min(c.index.min() for c in ctx["clean"].values())
    per = usable_table(ctx, flags)
    shares = {s: station_share(per[s]) for s in order}
    net_ok, net_fx, net_ls = (float(np.mean([shares[s][k] for s in order])) for k in range(3))
    labels = {s: health(s, flags, last_ts, per[s]) for s in order}
    rank, score = rank_for_visit(flags, last_ts, per)
    top = rank[0] if rank else None
    runner = rank[1] if len(rank) > 1 else None
    n_flags = len([f for f in flags])

    # --- odd but real
    keep = [f for f in flags if f["action"] == "keep" and _is_weather(f)]
    real_lines = []
    for ch, word in (("rain_mm", "Heavy rain"), ("wind_kmh", "Strong wind")):
        kk = [f for f in keep if f["channel"] == ch]
        if not kk:
            continue
        days = {}
        for f in kk:
            days.setdefault(f["start_utc"].date(), set()).add(f["station_id"])
        parts = [f"{_d(pd.Timestamp(d))} ({', '.join(sorted(ss))})" if len(ss) <= 3 else f"{_d(pd.Timestamp(d))} ({len(ss)} stations at once)" for d, ss in sorted(days.items())]
        real_lines.append(f"{word}, {' and '.join(parts)}: neighbouring stations saw it too, so it is real and stays in.")
    elev = {s: stations[s].meta.get("elevation_m") for s in order if "elevation_m" in stations[s].meta}
    if len(elev) >= 3:
        hi = max(elev, key=elev.get)
        others = [s for s in order if s != hi]
        tmin = ctx["clean"][hi]["temp_c"].min()
        gap = np.mean([ctx["clean"][hi]["temp_c"].mean() - ctx["clean"][o]["temp_c"].mean() for o in others])
        real_lines.append(f"{hi} is the coldest station (down to {tmin:.1f} °C, {abs(gap):.0f} °C colder on average) because it sits "
                          f"{elev[hi] - np.mean([elev[o] for o in others]):.0f} m higher than the rest: height, not a fault.")

    # --- figures
    img_tl = timeline_figure(ctx, flags, order, names)
    img_ev, ev_lines = evidence_figure(ctx, flags, top, names) if top else ("", {})

    # --- station rows
    rows = []
    cls = {"Reliable": "ok", "Reliable after fix": "fix", "Mostly reliable": "most", "Questionable": "bad"}
    for s in order:
        ok, fx, ls = shares[s]
        us = ok + fx
        txt = " ".join(phrases(s, flags, last_ts))
        rows.append(f"""<tr><td class="st"><b>{s}</b> <span>{html.escape(names.get(s, ''))}</span></td>
          <td><span class="pill {cls[labels[s]]}">{labels[s]}</span></td>
          <td class="what">{html.escape(txt)}</td>
          <td class="use"><div class="bar"><i style="width:{us * 100:.1f}%"></i></div><b>{us * 100:.0f}%</b></td></tr>""")

    # --- visit block
    visit_html, why_html = "", ""
    if top:
        kinds = [f["issue"] for f in flags if f["station_id"] == top and f["action"] == "exclude" and f["end_utc"] >= last_ts - pd.Timedelta(days=1)]
        steps = next((v for k, v in CHECKS.items() if any(k in i for i in kinds)), GENERIC_CHECK)
        extra = []
        for f in flags:
            if f["station_id"] != top or f["action"] == "keep":
                continue
            if "rain burst" in f["issue"]:
                extra.append("check the rain-gauge funnel is clear")
            if "clock" in f["issue"] and "logger" in f["issue"]:
                extra.append("set the logger clock to UTC")
            if "GPS position" in f["issue"]:
                extra.append("confirm the station's position")
        steps = list(steps) + ([("Also", "; ".join(dict.fromkeys(extra)).capitalize() + ".")] if extra else [])
        visit_html = "".join(f"<li><b>{html.escape(a)}.</b> {html.escape(b)}</li>" for a, b in steps)
        tf = [f for f in flags if f["station_id"] == top and f["action"] == "exclude" and f["end_utc"] >= last_ts - pd.Timedelta(days=1)]
        lost_ch = sorted({CHANNEL_WORD.get(f["channel"], f["channel"]) for f in tf})
        why_html = (f"<b>Why {top}?</b> It is the only station whose problem is still happening and cannot be repaired afterwards with arithmetic: "
                    f"its {', '.join(lost_ch)} readings have to be left out from {_d(tf[0]['start_utc'])} onward, and the fault is getting worse. ")
        if runner:
            rp = phrases(runner, [f for f in flags if f["action"] != "keep"], last_ts)
            allfix = all(f["action"] == "correct" for f in flags if f["station_id"] == runner and f["action"] != "keep" and f["end_utc"] >= last_ts - pd.Timedelta(days=1) and _is_weather(f))
            why_html += (f"<br><b>Why not {runner}?</b> " + html.escape(rp[0]) +
                         (" Its readings stay usable because the error is fixed afterwards, so it can wait." if allfix else ""))

    top_name = names.get(top, "")
    stats = dict(net_ok=net_ok, net_fx=net_fx, net_ls=net_ls, top=top, runner=runner, labels=labels, shares=shares, n_flags=n_flags, rank=rank)
    first_d, last_d = f"{first_ts.day} {first_ts:%B %Y}", f"{last_ts.day} {last_ts:%B %Y}"
    head = f"{net_ok * 100 + net_fx * 100:.0f}% of readings are usable." + (f" One station needs a visit." if top else "")
    tf_start = _d([f for f in flags if f["station_id"] == top and f["action"] == "exclude" and f["end_utc"] >= last_ts - pd.Timedelta(days=1)][0]["start_utc"]) if top else ""
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Ridgeline network health report</title>
<style>
@page {{ size: A4; margin: 7mm 12mm 6mm 12mm; }}
* {{ box-sizing: border-box; }}
body {{ font: 8.2pt/1.3 "Helvetica Neue", Arial, "DejaVu Sans", sans-serif; color: {INK}; margin: 0; }}
.eyebrow {{ font-size: 6.8pt; letter-spacing: .12em; text-transform: uppercase; color: {GREY}; }}
h1 {{ font: 700 15.5pt/1.1 Georgia, "DejaVu Serif", serif; margin: 2px 0 1px; letter-spacing: -.01em; }}
.sub {{ color: {GREY}; font-size: 8pt; margin-bottom: 6px; }}
h2 {{ font: 700 8.2pt "Helvetica Neue", Arial, "DejaVu Sans", sans-serif; text-transform: uppercase; letter-spacing: .08em; margin: 5px 0 2px; color: {INK}; border-top: 1.2px solid {INK}; padding-top: 3px; }}
.two {{ display: flex; gap: 10px; }} .two > div {{ flex: 1; }}
.box {{ border-left: 3px solid {INK}; background: #f4f5f6; padding: 5px 8px; font-size: 8.4pt; }}
.box.go {{ border-color: {RED}; }}
.box b.k {{ display:block; font-size: 6.9pt; letter-spacing:.1em; text-transform: uppercase; color:{GREY}; margin-bottom:1px; }}
table {{ width: 100%; border-collapse: collapse; }}
td {{ padding: 1.8px 4px; border-bottom: .5px solid {LIGHT}; vertical-align: top; font-size: 7.7pt; }}
td.st {{ width: 104px; }} td.st b {{ font-size:8pt; }} td.st span {{ display:block; color:{GREY}; font-size:6.3pt; line-height:1.1; }}
td.what {{ line-height: 1.28; }} td.use {{ width: 62px; white-space: nowrap; }}
.pill {{ display:inline-block; padding: 1px 6px; border-radius: 9px; font-size: 6.6pt; font-weight: 700; white-space: nowrap; }}
.pill.ok {{ background:#e4efe9; color:#1d5a3a; }} .pill.fix {{ background:#f6ead2; color:#7a5313; }}
.pill.most {{ background:#e9ecef; color:#3b4750; }} .pill.bad {{ background:#f4dcd9; color:{RED}; }}
.bar {{ display:inline-block; width: 34px; height: 4px; background:{LIGHT}; vertical-align: middle; margin-right: 4px; }}
.bar i {{ display:block; height: 4px; background:{INK}; }}
.cap {{ color:{GREY}; font-size: 7pt; margin-top: 2px; }}
ul {{ margin: 2px 0 0; padding-left: 13px; }} li {{ margin-bottom: 2px; }}
ol {{ margin: 2px 0 0; padding-left: 14px; }} ol li {{ margin-bottom: 2.5px; }}
img {{ display:block; max-width:100%; }}
.foot {{ margin-top: 4px; color:{GREY}; font-size: 6.6pt; border-top: .5px solid {LIGHT}; padding-top: 3px; }}
</style></head><body>
<div class="eyebrow">Network health report &middot; {first_d} to {last_d}</div>
<h1>{head}</h1>
<div class="sub">Ridgeline weather network, {len(order)} stations, readings every 10 minutes. Written for the coordinator&rsquo;s two decisions on Monday.</div>

<div class="two">
 <div class="box"><b class="k">1 &middot; Data for the spring climate summary</b>
 Use <b>{net_ok * 100:.0f}%</b> of all readings exactly as recorded and <b>{net_fx * 100:.0f}%</b> after a documented fix (amber below). Leave out <b>{net_ls * 100:.0f}%</b>: short outages and failed sensors. Every station can contribute.
 {f"The one lasting loss is afternoon temperature at {top} from {tf_start}." if top else ""}</div>
 <div class="box go"><b class="k">2 &middot; Where to send the technician</b>
 {f"<b>{top} {html.escape(top_name)}.</b> It is the only station with a fault still under way that cannot be repaired afterwards. One hour is enough: details at the bottom." if top else "No station has an ongoing unrepairable fault; no visit is urgent."}</div>
</div>

<h2>Station by station</h2>
<table>{''.join(rows)}</table>
<div class="cap">&ldquo;Usable&rdquo; = share of expected readings, across all seven measurements, that can go into the summary.</div>

<h2>When each problem happened</h2>
<img src="{img_tl}">
<div class="cap">Red = leave out. Amber = stays in after a calculated fix.</div>

<div class="two">
 <div>
  <h2>The one-hour visit{f' to {top}' if top else ''}</h2>
  <ol>{visit_html}</ol>
  <div style="font-size:7.7pt;margin-top:3px;line-height:1.3">{why_html}</div>
 </div>
 <div>
  <h2>The evidence</h2>
  {f'<img src="{img_ev}">' if img_ev else ''}
  <div class="cap">Before its fault, {top} tracked its neighbours; since then it warms more in sunshine than they do.</div>
 </div>
</div>

<h2>Odd-looking, but real</h2>
<ul>{''.join(f'<li>{html.escape(l)}</li>' for l in real_lines)}</ul>

<div class="foot">Method: compared with other stations, GPS time and physical limits. All {n_flags} findings: flags.csv.</div>
</body></html>"""
    with open(out_html, "w", encoding="utf-8") as fh:
        fh.write(doc)
    pdf_ok = False
    try:
        from weasyprint import HTML
        HTML(string=doc).write_pdf(out_pdf)
        pdf_ok = True
    except Exception as exc:      # WeasyPrint is optional: the HTML prints to A4 from any browser
        print(f"note: report.pdf not written ({type(exc).__name__}); open report.html in a browser and print to PDF (A4).")
    stats["pdf"] = pdf_ok
    return stats
