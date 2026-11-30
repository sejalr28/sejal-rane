
from __future__ import annotations
import pandas as pd

COLUMNS = ["station_id", "channel", "start_utc", "end_utc", "issue", "action", "note"]
VALID_ACTIONS = {"exclude", "correct", "keep"}
TS_OUT = "%Y-%m-%d %H:%M"


def make_flag(station, channel, start, end, issue, action, note, n_rows=0, **info):
    """Build one flag record. `n_rows` and `info` (numbers for the report) are internal, not written to flags.csv."""
    if action not in VALID_ACTIONS:
        raise ValueError(f"invalid action {action!r}")
    return dict(station_id=station, channel=channel, start_utc=pd.Timestamp(start),
                end_utc=pd.Timestamp(end), issue=issue, action=action,
                note=" ".join(str(note).split()), n_rows=int(n_rows), info=info)


def group_mask(index: pd.DatetimeIndex, mask, max_gap: pd.Timedelta):
    """Turn a boolean mask into [(start, end, count)] intervals.

    Consecutive flagged timestamps closer than `max_gap` form ONE interval, so a
    continuous problem yields one flag, not hundreds.
    """
    mask = pd.Series(mask, index=index).fillna(False).astype(bool)
    hits = index[mask.values]
    if len(hits) == 0:
        return []
    out, start, prev, n = [], hits[0], hits[0], 1
    for t in hits[1:]:
        if t - prev > max_gap:
            out.append((start, prev, n))
            start, n = t, 0
        prev = t
        n += 1
    out.append((start, prev, n))
    return out


def resolve_overlaps(flags: list[dict], slack=pd.Timedelta(minutes=30)) -> list[dict]:
    """Drop an `exclude` flag that sits entirely inside a larger `exclude` flag
    on the same station and channel (or inside an `all` flag): it describes the
    same stretch of data, so one row is enough."""
    keep = []
    rank = {id(f): i for i, f in enumerate(flags)}
    for f in flags:
        dominated = False
        for g in flags:
            if g is f or g["station_id"] != f["station_id"]:
                continue
            if f["action"] != "exclude" or g["action"] != "exclude":
                continue
            if g["channel"] not in (f["channel"], "all"):
                continue
            inside = g["start_utc"] - slack <= f["start_utc"] and f["end_utc"] <= g["end_utc"] + slack
            # larger wins; on an exact tie the flag created first wins
            bigger = ((g["end_utc"] - g["start_utc"], g["n_rows"], -rank[id(g)])
                      > (f["end_utc"] - f["start_utc"], f["n_rows"], -rank[id(f)]))
            if inside and bigger:
                dominated = True
                break
        if not dominated:
            keep.append(f)
    return keep


def flags_to_frame(flags: list[dict]) -> pd.DataFrame:
    flags = resolve_overlaps(flags)
    df = pd.DataFrame(flags, columns=COLUMNS + ["n_rows"])
    if df.empty:
        return pd.DataFrame(columns=COLUMNS)
    df = df.sort_values(["station_id", "start_utc", "channel"]).reset_index(drop=True)
    for c in ("start_utc", "end_utc"):
        df[c] = df[c].dt.strftime(TS_OUT)
    return df[COLUMNS]


def export_flags(flags: list[dict], path: str = "flags.csv") -> pd.DataFrame:
    df = flags_to_frame(flags)
    bad = set(df["action"]) - VALID_ACTIONS if len(df) else set()
    if bad:
        raise ValueError(f"invalid actions in output: {bad}")
    df.to_csv(path, index=False)
    return df
