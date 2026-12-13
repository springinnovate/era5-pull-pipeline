"""Publish complete Copernicus daily statistics on the original ERA5 grid."""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory
from typing import Any, Iterator
from zipfile import ZipFile, is_zipfile

import numpy as np
from numpy.typing import NDArray
import xarray as xr

from era5_pull_pipeline.catalog import prepare_observation, publish_observation
from era5_pull_pipeline.conversion import (
    GLOBAL_LATITUDES, GLOBAL_LONGITUDES, write_observation_cog,
)


@dataclass(frozen=True)
class DailyField:
    """Describe a CDS field, its daily statistic and the stored unit conversion.

    Attributes:
        name: Published variable identifier.
        title: Human-readable observation description.
        key: NetCDF data variable.
        source_units: Required units before conversion.
        units: Published units after multiplying by scale and adding offset.
        step: Catalog time operation for each complete UTC day.
        scale: Multiplier applied to decoded values.
        offset: Amount added in output units.
    """

    name: str
    title: str
    key: str
    source_units: str
    units: str
    step: str
    scale: float = 1.0
    offset: float = 0.0


DAILY_FIELDS: dict[tuple[str, str], DailyField] = {
    ("2m_temperature", f"daily_{stat}"): DailyField(
        f"2m_temperature_{stat}", f"Daily {stat} 2 m temperature",
        "t2m", "K", "°C", step, offset=-273.15,
    )
    for stat, step in (("mean", "avg"), ("minimum", "min"), ("maximum", "max"))
}
DAILY_FIELDS.update({
    ("mean_total_precipitation_rate", f"daily_{stat}"): DailyField(
        f"precipitation_rate_{stat}", f"Daily {stat} hourly precipitation rate",
        "mtpr", "kg m**-2 s**-1", "mm/h", step, scale=3600.0,
    )
    for stat, step in (("mean", "avg"), ("minimum", "min"), ("maximum", "max"))
})
DAILY_FIELDS["total_precipitation", "daily_sum"] = DailyField(
    "total_precipitation", "Daily total precipitation", "tp", "m", "mm", "accum", scale=1000.0,
)


def missing_daily_dates(
    db: sqlite3.Connection, product: DailyField, first: date, last: date,
) -> set[date]:
    """Return requested calendar days still missing from the published archive.

    Args:
        db: Daily archive writer connection.
        product: One output statistic, independent of others from the same source.
        first: First requested UTC date.
        last: Last requested UTC date, inclusive.

    Returns:
        Dates without a published observation for this variable.
    """
    start = int(datetime.combine(first, time.min, UTC).timestamp())
    stop = int(datetime.combine(last + timedelta(days=1), time.min, UTC).timestamp())
    published = {row[0] for row in db.execute(
        "SELECT valid_time FROM observations WHERE variable=? AND valid_time>? AND valid_time<=?",
        (product.name, start, stop),
    )}
    return {first + timedelta(days=i) for i in range((last - first).days + 1)
            if start + (i + 1) * 86400 not in published}


@contextmanager
def _netcdf_file(download: Path) -> Iterator[Path]:
    """Open a direct NetCDF response or unpack one ZIP member to private storage.

    Args:
        download: Completed CDS response regardless of filename suffix.

    Yields:
        A local NetCDF path valid inside this context.

    Raises:
        ValueError: A ZIP lacks exactly one NetCDF for this single-field request.
        OSError: Reading or extracting the response fails.
    """
    if not is_zipfile(download):
        yield download
        return
    with ZipFile(download) as bundle, TemporaryDirectory(dir=download.parent) as scratch:
        members = [entry for entry in bundle.infolist() if entry.filename.endswith(".nc")]
        if len(members) != 1:
            raise ValueError("Expected one daily NetCDF file in the CDS response.")
        path = Path(scratch) / "daily.nc"
        with bundle.open(members[0]) as source, path.open("wb") as target:
            shutil.copyfileobj(source, target)
        yield path


def publish_cds_days(
    db: sqlite3.Connection, archive: Path, download: Path, dataset: str,
    request: dict[str, str | list[str]], product: DailyField,
    first: date, last: date, missing: set[date],
) -> None:
    """Publish the missing days of one monthly CDS response as validated global COGs.

    Args:
        db: Single-writer daily archive session.
        archive: Publication root.
        download: Complete NetCDF or ZIP returned by CDS.
        dataset: Provider dataset identifier for provenance.
        request: Original CDS selection, excluding credentials.
        product: Requested variable and statistic.
        first: First requested day of this response.
        last: Last requested day, inclusive.
        missing: Requested dates still needing publication.

    Raises:
        ValueError: The external field, grid, dates or units do not match the request.
        Exception: Decoding or durable observation publication fails.
    """
    dates = [first + timedelta(days=i) for i in range((last - first).days + 1)]
    with _netcdf_file(download) as path, xr.open_dataset(path, engine="h5netcdf") as data:
        # CDS writes ERA5 parameter 235055 (mtpr) as avg_tprate in daily NetCDF files.
        key = "avg_tprate" if product.key == "mtpr" and "avg_tprate" in data else product.key
        if (key not in data or data[key].dims != ("valid_time", "latitude", "longitude")
                or data[key].attrs.get("units") != product.source_units
                or not np.array_equal(data.latitude.values, GLOBAL_LATITUDES)
                or not np.array_equal(data.longitude.values, GLOBAL_LONGITUDES)
                or not np.array_equal(data.valid_time.values, np.asarray(dates, dtype="datetime64[ns]"))):
            raise ValueError(f"Unexpected ERA5 field, units, grid or UTC dates in {download.name}")
        # Read each compressed time chunk once. A request covers at most one month.
        samples = data[key].values
        history = data.attrs.get("history")
    grid = {"latitude_first": 90.0, "longitude_first": 0.0, "resolution": [0.25, 0.25]}
    (source,) = request["variable"]
    for day, sample in zip(dates, samples, strict=True):
        if day not in missing:
            continue
        values = sample.astype(np.float64) * product.scale + product.offset
        publish_weather_grid(db, archive, day, source, product, values, grid, {
            "dataset": dataset, "request": request, "source_units": product.source_units,
            "scale": product.scale, "offset": product.offset, "history": history,
        })


def publish_weather_grid(
    db: sqlite3.Connection, archive: Path, day: date, source: str, product: DailyField,
    values: NDArray[np.float64], grid: dict[str, Any], derivation: dict[str, Any],
) -> None:
    """Publish one daily weather grid with the same units and time labels for every source.

    Args:
        db: Active writer for this daily weather archive.
        archive: Destination directory.
        day: UTC date covered by the samples.
        source: Input variable name recorded with the observation.
        product: Output field definition and daily statistic.
        values: Grid already converted to the output units.
        grid: Native resolution and first sample coordinates.
        derivation: Source identities and operations used to calculate the grid.

    Raises:
        Exception: Staging, COG validation or durable publication fails.
    """
    start = int(datetime.combine(day, time.min, UTC).timestamp())
    attributes = {
        "name": product.title, "units": product.units, "source_variable": source,
        "step_type": product.step, "step_units": "s",
    }
    field = {
        "variable": product.name, "source_variable": source, "source_file_id": None,
        "valid_time": start + 86400, "reference_time": None,
        "interval_start": start, "interval_end": start + 86400,
        "start_step": None, "end_step": None, "step_units": "s", "step_type": product.step,
        "derivation": {**derivation, "day": day.isoformat()},
    }
    identifier, staged = prepare_observation(db, archive, field, attributes)
    report = write_observation_cog(values, field, attributes, grid, staged)
    publish_observation(db, archive, identifier, report)
