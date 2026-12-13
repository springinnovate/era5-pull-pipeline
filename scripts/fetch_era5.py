"""Download ERA5 daily statistics or publish a global temperature and precipitation archive.

Select inclusive UTC dates with --start-date and --end-date. Use --archive to
publish all seven daily fields from hourly samples on the global 0.25-degree
grid. Download-only mode retrieves temperature means and precipitation totals.
"""

from __future__ import annotations

import argparse
from calendar import monthrange
from collections.abc import Iterator, Sequence
from datetime import date, timedelta
import json
from pathlib import Path
import sqlite3
import tempfile


DATASET: str = "derived-era5-single-levels-daily-statistics"
PRODUCTS: tuple[tuple[str, str], ...] = (
    ("2m_temperature", "daily_mean"),
    ("total_precipitation", "daily_sum"),
)


def iter_month_ranges(start: date, end: date) -> Iterator[tuple[date, date]]:
    """Yield the inclusive part of each calendar month in an ordered date range.

    Args:
        start: First selected UTC date, no later than end.
        end: Last selected UTC date.

    Yields:
        First and last selected dates within one calendar month.
    """
    first = start
    while first <= end:
        last = min(end, date(first.year, first.month, monthrange(first.year, first.month)[1]))
        yield first, last
        if last == end:
            break
        first = last + timedelta(days=1)


def main(argv: Sequence[str] | None = None) -> int:
    """Download or preview monthly requests for daily ERA5 temperature and precipitation.

    With --archive, resume by published variable and day. Use --hourly-archive
    with --work-dir to prefer existing hours, then NCAR, then CDS. Without
    --archive, skip completed downloads. Dry runs list possible CDS requests
    without reading local archives, loading credentials or contacting providers.

    Args:
        argv: Command-line arguments, or None to use process arguments.

    Returns:
        Zero after all selected requests have completed or been previewed.

    Raises:
        SystemExit: Arguments are invalid or the optional cdsapi is unavailable.
        Exception: Provider and filesystem failures propagate without reporting the
            affected download as completed.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", type=date.fromisoformat, required=True, metavar="YYYY-MM-DD")
    parser.add_argument(
        "--end-date", type=date.fromisoformat, metavar="YYYY-MM-DD",
        help="Last requested UTC date, inclusive (default: start date).",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        help="Retain downloaded responses here, including when publishing an archive.",
    )
    parser.add_argument(
        "--archive", type=Path,
        help="Publish seven daily weather variables to a separate, resumable COG archive.",
    )
    parser.add_argument(
        "--hourly-archive", type=Path,
        help="Read available hours from this NCAR archive before downloading missing data.",
    )
    parser.add_argument(
        "--work-dir", type=Path,
        help="Private staging directory for temporary NCAR hours when using --hourly-archive.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print requests without downloading, loading credentials, or writing files.",
    )
    args = parser.parse_args(argv)
    if (args.hourly_archive is None) != (args.work_dir is None) or (
        args.hourly_archive is not None and args.archive is None
    ):
        parser.error("Use --hourly-archive and --work-dir together with --archive.")
    start: date = args.start_date
    end: date = args.end_date or start
    if end < start:
        parser.error("--end-date must be on or after --start-date.")
    selection = str(start) if start == end else f"{start}_to_{end}"
    if args.archive is not None:
        from era5_pull_pipeline.catalog import archive_session

        if end == date.max:
            parser.error("Daily observations require the following UTC midnight.")
        output_dir = args.output_dir or args.archive / "staging" / "cds"
        if not args.dry_run:
            if args.hourly_archive is not None:
                from era5_pull_pipeline.daily_pipeline import fill_weather_month

                hourly = args.hourly_archive.resolve(strict=True)
                if any(path.resolve().is_relative_to(hourly) for path in (args.archive, output_dir, args.work_dir)):
                    parser.error("Keep the output and staging directories outside the hourly archive.")
            with archive_session(args.archive, resolution="cds_daily") as db:
                for first, last in iter_month_ranges(start, end):
                    if args.hourly_archive is not None:
                        fill_weather_month(db, first, last, hourly, args.archive, args.work_dir)
                    _fetch_days(first, last, output_dir, False, args.archive, db, args.output_dir is None)
            return 0
    else:
        output_dir = args.output_dir or Path(f"era5_daily_{selection}")
    _fetch_days(start, end, output_dir, args.dry_run, args.archive)
    return 0


def _fetch_days(
    start: date, end: date, output_dir: Path, dry_run: bool, archive: Path | None,
    db: sqlite3.Connection | None = None, temporary_downloads: bool = False,
) -> None:
    """Retrieve one month and field at a time and resume unfinished COG publication.

    Args:
        start: First included UTC day.
        end: Last included UTC day.
        output_dir: Directory for completed and in-progress CDS responses.
        dry_run: Print selections without contacting the provider.
        archive: Destination for daily COGs, or None for downloads only.
        db: Archive writer session during publication.
        temporary_downloads: Discard staged responses only after durable publication.

    Raises:
        SystemExit: The optional CDS client is missing.
        Exception: Download, decoding or archive publication fails.
    """
    products = PRODUCTS
    if archive is not None:
        from era5_pull_pipeline.cds_daily import DAILY_FIELDS, missing_daily_dates, publish_cds_days

        products = tuple(DAILY_FIELDS)
    client = None

    for first, last in iter_month_ranges(start, end):
        dates = str(first) if first == last else f"{first}_to_{last}"
        for variable, statistic in products:
            request: dict[str, str | list[str]] = {
                "product_type": "reanalysis",
                "variable": [variable],
                "year": str(first.year),
                "month": [f"{first.month:02d}"],
                "day": [f"{day:02d}" for day in range(first.day, last.day + 1)],
                "daily_statistic": statistic,
                "time_zone": "utc+00:00",
                "frequency": "1_hourly",
            }
            target = output_dir / f"era5_global_{dates}_{variable}_{statistic}.zip"
            if dry_run:
                print(json.dumps({"dataset": DATASET, "request": request, "output": str(target)}))
                continue
            if db is not None:
                product = DAILY_FIELDS[variable, statistic]
                missing = missing_daily_dates(db, product, first, last)
                if not missing:
                    continue
            if target.is_file():
                print(f"Skipped existing: {target}", flush=True)
            else:
                if client is None:
                    try:
                        import cdsapi
                    except ModuleNotFoundError as exc:
                        if exc.name != "cdsapi":
                            raise
                        raise SystemExit(
                            'Install the client first: python -m pip install "cdsapi>=0.7.7"'
                        ) from exc
                    client = cdsapi.Client(progress=False, quiet=True) if archive else cdsapi.Client()
                output_dir.mkdir(parents=True, exist_ok=True)
                print(f"Downloading {variable}: {statistic} for {dates} (UTC)", flush=True)
                with tempfile.NamedTemporaryFile(
                    dir=output_dir, prefix=f"{target.name}.", suffix=".part", delete=False,
                ) as temporary:
                    temporary_path = Path(temporary.name)
                try:
                    client.retrieve(DATASET, request).download(str(temporary_path))
                    temporary_path.replace(target)
                finally:
                    temporary_path.unlink(missing_ok=True)
                print(f"Saved: {target}", flush=True)
            if db is not None and archive is not None:
                publish_cds_days(db, archive, target, DATASET, request, product, first, last, missing)
                print(f"Published {len(missing)} days of {product.name} for {dates}", flush=True)
                if temporary_downloads:
                    target.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
