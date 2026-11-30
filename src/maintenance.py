"""Parse the volunteer maintenance log.

Notes are SUPPORTING evidence only: they are attached to a flag when a data
anomaly already exists near the date of a note. They never create a flag.
"""
from __future__ import annotations
import os
import re
import pandas as pd

LINE = re.compile(r"^\s*(\d{4}-\d{2}-\d{2})\s+(S\d+|\w+)\s+(.*\S)\s*$")


def parse_maintenance_log(folder: str) -> pd.DataFrame:
    path = os.path.join(folder, "maintenance_log.md")
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                m = LINE.match(line)
                if m:
                    rows.append(dict(date=pd.Timestamp(m.group(1)), station_id=m.group(2), text=m.group(3)))
    return pd.DataFrame(rows, columns=["date", "station_id", "text"])


# Words that make a log entry relevant to a kind of flag. A note is only quoted when it is both
# close in time AND about the right thing, so an unrelated note never decorates a flag.
TOPICS = {
    "clock": ("battery", "reboot", "clock", "restart", "power"),
    "pressure": ("pressure", "barometer", "board", "swap"),
    "wind": ("anemometer", "wind", "cups"),
    "rain": ("rain", "funnel", "gauge"),
    "temp": ("paint", "shield", "screen", "radiation", "thermometer", "temperature"),
    "humidity": ("humidity", "hygrometer", "rh"),
    "data": ("sim", "modem", "upload", "data", "website", "twice", "signal", "offline"),
}


def notes_near(log: pd.DataFrame, station: str, when, days: float = 1.5, topic: str | None = None) -> str:
    """Return a short quote of a log entry within `days` of `when` that matches `topic` (or '')."""
    if log is None or log.empty:
        return ""
    w = pd.Timestamp(when)
    sub = log[(log.station_id == station) & ((log.date - w.normalize()).abs() <= pd.Timedelta(days=days))]
    if topic and not sub.empty:
        kw = TOPICS[topic]
        sub = sub[sub.text.str.lower().apply(lambda t: any(k in t for k in kw))]
    if sub.empty:
        return ""
    r = sub.iloc[0]
    txt = r.text if len(r.text) <= 70 else r.text[:67] + "..."
    return f' Volunteer log {r.date:%Y-%m-%d}: "{txt}"'
