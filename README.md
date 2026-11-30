Sejal Suraj Rane  
sejalrane58@gmail.com  
Video: https://drive.google.com/file/d/1PrgOYxQLtlDaHOd9PPzHFWPIOML98zJP/view?usp=sharing
Run: `python main.py <path-to-data-pack-folder>`  

# Ridgeline weather-network data-quality checker

Aeron Systems AI Research Engineer Intern assignment.

## What this is
Eight volunteer weather stations logged temperature, humidity, pressure, wind, rain and sunlight every 10 minutes for six weeks, plus raw GPS sentences and a maintenance notebook. The checker decides which data is reliable and writes `flags.csv`; `report.pdf` explains the result to the network coordinator; `DECISIONS.md` explains my judgement calls.

No machine learning is used. The problem is data validation and engineering judgement, so the checks are physical limits, cross-station comparison and simple robust statistics, each of which can be explained in one sentence.

## Run it
```
pip install -r requirements.txt
python main.py <pack folder>             # writes flags.csv in the current directory
python main.py <pack folder> --report    # also writes report.html (and report.pdf if weasyprint is installed)
python -m pytest -q                      # tests (pip install pytest)
```
The pack folder is expected to contain `data/*.csv`, `gps/*.nmea`, `stations.csv` and `maintenance_log.md`. Stations are discovered from the files, not from a fixed list, so any number of stations with any ids works. Missing `stations.csv` or GPS files are tolerated (the checks that need them are skipped with a warning). The data pack is private and is not in this repository.

## Output: `flags.csv`
One row per real problem, columns `station_id, channel, start_utc, end_utc, issue, action, note`.
- `exclude`: do not use these readings. `correct`: usable after the stated fix, and the note says how the number was derived. `keep`: looks odd but is real.
- A continuous problem is one row, not one row per reading. Original readings are never altered; the file only recommends.

## What each check does (modules in `src/`)
| Check | Module | Idea |
|---|---|---|
| Loading, schema, bad text | `loader.py`, `validation.py` | Discover stations, tolerate malformed rows, report non-numeric cells and absent channels |
| Timestamps | `validation.py` | Unparseable stamps; clock jumps backwards define clock segments |
| Clock vs GPS | `gps_analysis.py`, `validation.py` | GPS time minus logger time per segment; a stable offset is corrected, an unstable one is excluded |
| Duplicates | `validation.py` | Exact repeats: keep first copy, exclude extras. Same stamp with different values: exclude all |
| Gaps, irregular intervals, missing values | `validation.py` | Gap > 1.5 x interval; empty cells grouped into runs |
| Hard physical limits | `validation.py` | Fixed limits (e.g. humidity > 100%, pressure far from standard atmosphere for the elevation, sunlight at night using solar geometry) |
| Spikes | `anomaly_detection.py` | Isolated (<= 3 readings) departure from the local median, with a physical floor per channel |
| Stuck sensors | `anomaly_detection.py` | Run length derived from each channel's measured repeat rate so a false alarm has < 1% expected chance; minimum 2 h; calm wind, night and saturation excluded |
| Humidity saturation | `anomaly_detection.py` | Long runs at ~100%: failed sensor if impossible values or neighbours disagree, otherwise `keep` (real fog) |
| Level shifts | `anomaly_detection.py` | Station vs peers: pressure (sea-level reduced, offset corrected), wind (scale ratio; corrected only if it matches a unit change), humidity/night temperature (excluded) |
| Sunlight-dependent temperature drift | `anomaly_detection.py` | Slope of temperature difference vs sunshine over sliding windows, relative to the station's own early slope |
| Rain | `anomaly_detection.py` | Very heavy hour that no neighbour confirms: exclude. Heavy rain several stations saw: keep |
| GPS quality and position | `gps_analysis.py` | Checksums, no-fix rate, median fix vs install sheet |
| Maintenance log | `maintenance.py` | Quoted in a note only when close in time and about the same topic. Never creates a flag |
| Grouping, de-duplication, export | `flag_generator.py` | Intervals, overlap resolution, schema check |

Hard physical limits (impossible values) are kept separate from statistical thresholds (unusual values), because an unusual value can be real weather.

## Assumptions
- Timestamps are UTC and mark the end of each logging interval.
- Station elevations in `stations.csv` are right (used to reduce pressure to sea level and to pick temperature peers within 500 m).
- A station's first ~10 days are healthy; they define its normal behaviour for drift tests.
- With no absolute reference (temperature), the earlier regime is assumed to be the correct one.

## Known limitations
- A clock error is only detected if GPS data exists or the clock jumped backwards. A constant offset with no GPS is missed.
- The sunlight-drift test is conservative: for one station it flags from a later date than when the drift probably began.
- Temperature and humidity steps need at least three peer stations within 500 m elevation; a lone mountain station is not tested for them.
- Thresholds were chosen on this pack and checked on synthetic packs; they have not been tuned on other real data.
- The report wording is generated from issue types; unusual issue types fall back to generic sentences.

## What is incomplete
See the end of `DECISIONS.md` for what I am least sure about. Not done: automatic correction of drift (excluded instead), rain under-catch before a clogged funnel was cleaned (cannot be quantified from the data).

## Repository layout
`main.py`, `src/` (loader, validation, anomaly_detection, gps_analysis, flag_generator, maintenance, solar, pipeline, report_generator), `tests/test_checker.py`, `flags.csv`, `report.pdf`, `report.html`, `DECISIONS.md`, `ai_logs/`.
