"""Check source preference and calculations across the daily weather publisher."""

from contextlib import closing
from datetime import UTC, date, datetime
import json
from pathlib import Path
import runpy
import sqlite3
import sys
from unittest.mock import Mock

import h5netcdf
import numpy as np
import pytest
import rasterio
import xarray as xr

from era5_pull_pipeline import catalog, cds_daily, conversion, daily_pipeline, pipeline
from test_ncar_pipeline import NcarFiles, files

main = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "fetch_era5.py"))["main"]


def test_local_hours_then_ncar_with_midnight_and_restart(
    tmp_path: Path, files: NcarFiles, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use all local temperatures and obtain just the missing half day of rain.

    Args:
        tmp_path: Separate hourly, daily and scratch locations.
        files: Real small NCAR NetCDFs served locally.
        monkeypatch: Deny CDS when the two hourly sources cover every hour.
    """
    hourly, archive, work = tmp_path / "hourly", tmp_path / "weather", tmp_path / "work"
    day = date(2000, 1, 31)
    files.add_file("2t", "2000-01-31T00", "2000-01-31T11", value=270)
    files.add_file("2t", "2000-01-31T12", "2000-01-31T23", value=280)
    rain = files.add_file("mtpr", "2000-01-31T00", "2000-01-31T00", value=0)
    with h5netcdf.File(files.payloads[rain.key, rain.etag], "a") as nc:
        nc["MTPR"][0, 1, 0, 0] = nc["MTPR"].attrs["_FillValue"]
    pipeline.pull_range(day, day, ("2t", "mtpr"), hourly)
    files.inventory_calls.clear()
    files.downloaded.clear()
    files.add_file("mtpr", "2000-01-31T12", "2000-01-31T12", value=0.002)
    monkeypatch.setitem(sys.modules, "cdsapi", None)
    args = ["--start-date", str(day), "--archive", str(archive),
            "--hourly-archive", str(hourly), "--work-dir", str(work)]
    assert main(args) == 0
    assert len(files.downloaded) == 1
    assert all(call[2] == ("mtpr",) for call in files.inventory_calls)
    assert not list(work.glob("daily-hourly-*"))
    with closing(sqlite3.connect(hourly / "catalog.sqlite")) as db:
        assert db.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 36
    files.inventory_calls.clear()
    assert main(args) == 0
    assert not files.inventory_calls
    start = int(datetime(2000, 1, 31, tzinfo=UTC).timestamp())
    expected = {
        "2m_temperature_minimum": -3.15, "2m_temperature_maximum": 6.85, "2m_temperature_mean": 1.85,
        "precipitation_rate_minimum": 0, "precipitation_rate_maximum": 7.2, "precipitation_rate_mean": 3.6,
        "total_precipitation": 86.4,
    }
    with closing(sqlite3.connect(archive / "catalog.sqlite")) as db:
        rows = db.execute(
            "SELECT variable,path,interval_start,interval_end,units,provenance_json "
            "FROM observations JOIN derived_observations USING(variable,valid_time)"
        ).fetchall()
        assert len(rows) == 7
        for name, path, first, end, units, provenance in rows:
            assert (first, end) == (start, start + 86400)
            assert units == ("°C" if name.startswith("2m") else "mm" if name == "total_precipitation" else "mm/h")
            with rasterio.open(archive / path) as src:
                pixels = src.read(1)
                if not name.startswith("2m"):
                    assert np.isnan(pixels[0, 0])
                    pixels = pixels.ravel()[1:]
                np.testing.assert_allclose(pixels, expected[name])
            source = json.loads(provenance)
            assert len(source["local_hours"]) == (24 if name.startswith("2m") else 12)
            assert len(source["observations"]) == 24
            assert source["observations"][-1]["valid_time"] == end - (3600 if name.startswith("2m") else 0)


def test_unavailable_hours_leave_cds_gaps(
    tmp_path: Path, files: NcarFiles, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep incomplete precipitation days out of the daily cube until CDS fills them.

    Args:
        tmp_path: Private test archives.
        files: NCAR temperature without the following precipitation interval.
        monkeypatch: Serve the four daily rain fields on the small NCAR test grid.
    """
    hourly, archive, work = tmp_path / "hourly", tmp_path / "weather", tmp_path / "work"
    day = date(2000, 1, 31)
    files.add_file("2t", "2000-01-31T00", "2000-01-31T23", value=280)
    pipeline.pull_range(day, day, ("2t",), hourly)
    with catalog.archive_session(archive, resolution="cds_daily") as db:
        assert daily_pipeline.fill_weather_month(db, day, day, hourly, archive, work) == 3
        assert {r[0] for r in db.execute("SELECT variable FROM observations")} == {
            "2m_temperature_mean", "2m_temperature_minimum", "2m_temperature_maximum",
        }
        with pytest.raises(ValueError, match="separate"):
            daily_pipeline.fill_weather_month(db, day, day, hourly, archive, hourly / "staging")

    def retrieve(dataset: str, request: dict[str, str | list[str]]) -> Mock:
        """Return a direct NetCDF response only for missing daily rain fields.

        Args:
            dataset: Daily statistics collection identifier.
            request: Selection passed to CDS.

        Returns:
            Mock result that writes the requested field on download.
        """
        assert dataset == "derived-era5-single-levels-daily-statistics"
        assert request["variable"] in (["total_precipitation"], ["mean_total_precipitation_rate"])
        key, units = ("tp", "m") if request["variable"] == ["total_precipitation"] else ("avg_tprate", "kg m**-2 s**-1")
        data = xr.Dataset(
            {key: (("valid_time", "latitude", "longitude"), np.zeros((1, 3, 4)), {"units": units})},
            coords={"valid_time": np.array([str(day)], dtype="datetime64[ns]"),
                    "latitude": conversion.GLOBAL_LATITUDES, "longitude": conversion.GLOBAL_LONGITUDES},
        )
        result = Mock()
        result.download.side_effect = lambda path: data.to_netcdf(path, engine="h5netcdf")
        return result

    monkeypatch.setattr(cds_daily, "GLOBAL_LATITUDES", conversion.GLOBAL_LATITUDES)
    monkeypatch.setattr(cds_daily, "GLOBAL_LONGITUDES", conversion.GLOBAL_LONGITUDES)
    client = Mock()
    client.retrieve.side_effect = retrieve
    monkeypatch.setitem(sys.modules, "cdsapi", Mock(Client=Mock(return_value=client)))
    assert main(["--start-date", str(day), "--archive", str(archive),
                 "--hourly-archive", str(hourly), "--work-dir", str(work)]) == 0
    assert client.retrieve.call_count == 4
    with closing(sqlite3.connect(archive / "catalog.sqlite")) as db:
        assert db.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 7
