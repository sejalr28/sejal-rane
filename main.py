"""Ridgeline weather-network data-quality checker.

Usage:  python main.py <path-to-data-pack-folder>
Writes flags.csv into the directory you run it from.
"""
import argparse
import logging
import sys

from src.flag_generator import export_flags
from src.pipeline import run_checks


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Check a weather-station data pack and write flags.csv")
    ap.add_argument("pack", help="folder containing data/*.csv, gps/*.nmea, stations.csv, maintenance_log.md")
    ap.add_argument("-o", "--output", default="flags.csv", help="output CSV (default: flags.csv in the current directory)")
    ap.add_argument("--report", action="store_true", help="also write report.html (and report.pdf if WeasyPrint is installed)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s: %(message)s")
    try:
        flags, ctx = run_checks(args.pack)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    df = export_flags(flags, args.output)
    print(f"{len(df)} flags written to {args.output}")
    print(df.action.value_counts().to_string())
    if args.report:
        from src.report_generator import build_report
        build_report(flags, ctx)
        print("report.html written" + (" and report.pdf" if __import__("os").path.exists("report.pdf") else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
