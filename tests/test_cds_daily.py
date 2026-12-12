"""Verify daily CDS requests through NetCDF, catalog recovery and COG publication."""

from contextlib import closing
from datetime import UTC, datetime
import json
from pathlib import Path
import runpy
import sqlite3
import sys
from types import SimpleNamespace
from unittest.mock import DEFAULT, Mock
from zipfile import ZipFile

import numpy as np
import pytest
import rasterio
import xarray as xr

from era5_pull_pipeline import cds_daily
from era5_pull_pipeline.catalog import archive_session
from era5_pull_pipeline.conversion import GLOBAL_LATITUDES, GLOBAL_LONGITUDES

main = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "fetch_era5.py"))["main"]


def _write_response(path: Path, key: str, units: str, value: float, *, zip_file: bool) -> None:
    """Create two compressed global daily grids with a known longitude seam and mask.

    Args:
        path: Response destination.
        key: NetCDF field name.
        units: Provider measurement units.
        value: First day's reference value.
        zip_file: Enclose the NetCDF in a ZIP when true.
    """
    pixels = np.full((2, 721, 1440), value, dtype=np.float32)
    pixels[1] *= 2
    pixels[:, 0, 720] = np.nan
    pixels[:, 1, 720] = 0
    data = xr.Dataset(
        {key: (("valid_time", "latitude", "longitude"), pixels, {"units": units})},
        coords={
            "valid_time": np.array(["2024-02-28", "2024-02-29"], dtype="datetime64[ns]"),
            "latitude": GLOBAL_LATITUDES, "longitude": GLOBAL_LONGITUDES,
        },
    )
    nc = path.with_suffix(".nc") if zip_file else path
    data.to_netcdf(nc, engine="h5netcdf", encoding={key: {"zlib": True}})
    if zip_file:
        with ZipFile(path, "w") as bundle:
            bundle.write(nc, "daily.nc")
        nc.unlink()


@pytest.mark.parametrize("rate_key", ["mtpr", "avg_tprate"])
def test_publish_and_resume_daily_weather(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rate_key: str,
) -> None:
    """Check both CDS response formats and resume a failed second day without a new transfer.

    Args:
        tmp_path: New archive and private staging area.
        monkeypatch: Supply a local CDS response and interrupt the first publication batch.
        rate_key: ERA5 short name or the NetCDF name returned by CDS for parameter 235055.
    """
    variables = {
        "2m_temperature": ("t2m", "K", 275.0),
        "mean_total_precipitation_rate": (rate_key, "kg m**-2 s**-1", 0.001),
        "total_precipitation": ("tp", "m", 0.024),
    }
    calls = []

    def retrieve(dataset: str, request: dict[str, str | list[str]]) -> Mock:
        """Serve a single requested field and retain its request for verification.

        Args:
            dataset: Requested CDS dataset ID.
            request: One monthly request.

        Returns:
            Result whose download writes local NetCDF bytes.
        """
        assert dataset == "derived-era5-single-levels-daily-statistics"
        assert request["frequency"] == "1_hourly" and request["time_zone"] == "utc+00:00"
        assert request["day"] == ["28", "29"]
        variable, = request["variable"]
        calls.append((variable, request["daily_statistic"]))
        key, units, value = variables[variable]
        result = Mock()
        result.download.side_effect = lambda name: _write_response(
            Path(name), key, units, value, zip_file=key == "tp",
        )
        return result

    factory = Mock(return_value=SimpleNamespace(retrieve=retrieve))
    monkeypatch.setitem(sys.modules, "cdsapi", SimpleNamespace(Client=factory))
    archive = tmp_path / "weather"
    args = ["--archive", str(archive), "--start-date", "2024-02-28", "--end-date", "2024-02-29"]
    write = cds_daily.write_observation_cog
    with monkeypatch.context() as interrupt:
        interrupt.setattr(cds_daily, "write_observation_cog", Mock(side_effect=[DEFAULT, OSError("interrupted")], wraps=write))
        with pytest.raises(OSError, match="interrupted"):
            main(args)
    assert len(list((archive / "staging" / "cds").glob("*.zip"))) == 1
    with closing(sqlite3.connect(archive / "catalog.sqlite")) as db:
        assert db.execute("SELECT count(*) FROM observations").fetchone()[0] == 1
    assert main(args) == 0
    assert len(calls) == 7 and set(calls) == set(cds_daily.DAILY_FIELDS)
    assert not list((archive / "staging" / "cds").glob("*.zip"))
    monkeypatch.setitem(sys.modules, "cdsapi", None)
    assert main(args) == 0
    assert "time_labels: calendar_day" in (archive / "dataset.yaml").read_text(encoding="utf-8")
    with closing(sqlite3.connect(archive / "catalog.sqlite")) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("SELECT * FROM observations").fetchall()
        assert len(rows) == 14
        summary = {r["variable"]: r["temporal_type"] for r in db.execute("SELECT * FROM observation_summary")}
        assert len(summary) == 7
        for row in rows:
            name = row["variable"]
            day = datetime.fromtimestamp(row["interval_start"], UTC)
            assert day.day in (28, 29) and day.hour == 0
            assert row["valid_time"] == row["interval_end"] == row["interval_start"] + 86400
            statistic = name.split("_")[-1] if name != "total_precipitation" else "accumulation"
            assert row["temporal_type"] == summary[name] == statistic
            factor = day.day - 27
            if name.startswith("2m_"):
                expected, unit = 275.0 * factor - 273.15, "°C"
            elif name == "total_precipitation":
                expected, unit = 24.0 * factor, "mm"
            else:
                expected, unit = 3.6 * factor, "mm/h"
            with rasterio.open(archive / row["path"]) as src:
                assert src.units[0] == row["units"] == unit
                assert src.tags()["temporal_type"] == statistic
                assert src.xy(0, 0) == (-180.0, 90.0)
                pixels = src.read(1)
                assert np.isnan(pixels[0, 0])
                assert pixels[1, 0] == (0 if unit != "°C" else -273.15)
                assert pixels[0, 720] == pytest.approx(expected)
            provenance, = db.execute(
                "SELECT provenance_json FROM derived_observations WHERE variable=? AND valid_time=?",
                (name, row["valid_time"]),
            ).fetchone()
            assert json.loads(provenance)["day"] == day.date().isoformat()
    with pytest.raises(ValueError, match="separate"):
        with archive_session(archive, resolution="daily"):
            pytest.fail("NCAR daily observations cannot share this archive.")


def test_reject_incomplete_days(tmp_path: Path) -> None:
    """Reject a response whose labels do not match the requested days.

    Args:
        tmp_path: Working directory for the incomplete response and empty archive.
    """
    path = tmp_path / "daily.nc"
    _write_response(path, "t2m", "K", 270, zip_file=False)
    with archive_session(tmp_path / "archive", resolution="cds_daily") as db:
        first = datetime(2024, 2, 27).date()
        last = datetime(2024, 2, 29).date()
        product = cds_daily.DAILY_FIELDS["2m_temperature", "daily_minimum"]
        with pytest.raises(ValueError, match="UTC dates"):
            cds_daily.publish_cds_days(
                db, tmp_path / "archive", path, "dataset", {"variable": ["2m_temperature"]},
                product, first, last, cds_daily.missing_daily_dates(db, product, first, last),
            )
        assert db.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 0
