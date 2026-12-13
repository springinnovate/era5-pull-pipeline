# ERA5 pull pipeline

A Python command-line pipeline that downloads full global ERA5 rasters from [NCAR's public archive](https://registry.opendata.aws/nsf-ncar-era5/) and writes one tiled, losslessly compressed Cloud Optimized GeoTIFF (COG) per variable and observation timestamp. Each invocation fills a requested date range and set of variables, publishes the observations, and exits. Repeated runs skip stored observations and resume unfinished downloads. No account or access token is required.

## Installation

Use Python 3.11 or newer. From the repository directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

The examples below use `python` from the environment where the package is installed. On Windows, `.\.venv\Scripts\python.exe` selects the environment explicitly; on macOS or Linux, use `.venv/bin/python`. The installed `era5-pull` command is equivalent to `python -m era5_pull_pipeline`.

## Daily archives

Use a separate archive for daily products. To condense existing hourly COGs without changing the source archive:

```powershell
python -m era5_pull_pipeline aggregate-daily --start-date 2000-01-01 --end-date 2000-01-31 --variables 2t 2d 10u 10v sp ssrd strd mtpr --source-archive archive-hourly --archive archive-daily
```

For future downloads that publish daily products:

```powershell
python -m era5_pull_pipeline pull-daily --start-date 2000-02-01 --end-date 2000-02-29 --variables 2t 2d 10u 10v sp ssrd strd mtpr --archive archive-daily --work-dir daily-work
```

Both commands take inclusive UTC dates and NCAR short variable names. `--start-date` is required; `--end-date` defaults to today in UTC. There is no fixed download date. The output `--archive` is required, and hourly and daily observations must not share an archive. Repeat a command to skip published days; add `--refresh` to replace selected days while preserving other observations. Keep the original hourly archive until the daily output has been verified, then refresh the consuming application's catalog before calculating.

| Variables | Daily product | Units |
| --- | --- | --- |
| `2t`, `2d` | Mean temperature or dewpoint | K |
| `10u`, `10v` | Mean wind component, not mean wind speed | m s⁻¹ |
| `sp` | Mean surface pressure | Pa |
| `ssrd`, `strd`, `ssr`, `str` | Total radiation energy | J m⁻² |
| `mtpr` | Total precipitation (`total_precipitation`) | mm |

Only complete 24-hour variable-days are published. Means use instantaneous observations at 00:00 through 23:00 UTC. Precipitation and radiation use the 24 hourly intervals ending at 01:00 through the following 00:00 UTC. The following midnight belongs to the preceding day's total, including across month and year boundaries. Precipitation rates are multiplied by 3,600 seconds before summation; radiation values already represent hourly energy and are summed directly. See the [ECMWF conversion table](https://confluence.ecmwf.int/spaces/CKB/pages/197702790/Conversion%2Btable%2Bfor%2Baccumulated%2Bvariables%2Btotal%2Bprecipitation%2Bfluxes).

Missing hours leave the day unpublished and are reported for retry. A missing pixel in any contributing hour produces a missing daily pixel; missing values are not replaced with zero or ignored. Reductions and daily COGs use float64. Grid coordinates and sample centers are unchanged. Daily precipitation is an accumulation: sum these totals directly rather than integrating them as precipitation rates.

The public `observations` columns are unchanged. Each daily row has a full-day interval, `temporal_type` of `mean` or `accumulation`, and `valid_time` at the **following midnight**. For example, the January 31 product is timestamped February 1 and stored under `2000/02/`. Daily archives have a distinct dataset identity and title. Because a daily product can combine multiple provider files and forecast initializations, its single-source provenance and forecast-reference columns are NULL. `derived_observations.provenance_json` records the reduction and all contributing hourly observations and provider identities; it is committed together with the daily observation.

`pull-daily` uses the existing hourly downloader and COG conversion in private temporary storage, then applies the same daily reduction as `aggregate-daily`. Choose `--work-dir` outside the daily archive and outside directories scanned by a catalog consumer. This workflow writes temporary hourly COGs and needs space for one month of a variable plus its NetCDF sources. It stops at the first incomplete monthly variable selection and reports remaining pending days, retaining unfinished work for the same command to resume. Owned temporary data are removed only after the corresponding daily products have been published. It does not change an existing hourly archive.

The daily pull accepts the same `--download-workers`, `--processing-workers`, `--upload-workers`, `--max-source-gb` and `--max-decoded-gb` limits as the hourly pull. Those limits govern hourly preparation; daily reduction reads one hour at a time. Only the hourly observations needed by the requested daily products are staged, including the following midnight for interval totals. NCAR still supplies whole source files, and a boundary source can be downloaded again for the next month's selection. Temporary hourly conversion adds I/O; it does not expose hourly products in the daily output catalog.

## Download an hourly date range

This example retrieves three UTC days of temperature, solar radiation, and precipitation across a year boundary:

```powershell
python -m era5_pull_pipeline pull --start-date 1999-12-31 --end-date 2000-01-02 --variables 2t ssrd mtpr --archive downloads/manual-cog
```

It publishes 216 GeoTIFFs under `1999/12/` and `2000/01/`: one for each of three variables at each selected hour. Every weather field covers the full 721 × 1440 global grid at 0.25° resolution. The pipeline performs no geographic selection, temporal aggregation, or derived ET0 calculation.

Repeat the same command to check resume behavior. Once the selection is complete, it prints `completed=0, skipped=216` and makes no NCAR calls. Counts are **variable-hours**: three variables × three days × 24 hours = 216. The summary also reports unavailable hours, uncompleted hours in an interrupted month, and remaining pending hours.

To add wind for those dates, run the same command with `--variables 10u 10v`. Existing observation files remain unchanged. Extend the dates to fill additional months or interior gaps.

| Option | Meaning |
| --- | --- |
| `--start-date` | First requested UTC date, inclusive; required. |
| `--end-date` | Last requested UTC date, inclusive; defaults to today in UTC. |
| `--variables` | One or more NCAR short variable names; required. |
| `--archive` | Directory containing dataset.yaml, the catalog, staging, and GeoTIFFs; defaults to `archive`. |
| `--download-workers` | Maximum simultaneous file transfers; defaults to 2. |
| `--processing-workers` | Maximum simultaneous native-chunk decoding/encoding jobs; defaults to 4. |
| `--staging-dir` | Local directory for new downloads and COG conversion. Remembered for subsequent commands; without a configured directory, staging stays in the archive. |
| `--upload-workers` | Maximum simultaneous COG batch uploads from local staging; defaults to 2. |
| `--max-decoded-gb` | Maximum reserved decoded chunk arrays in decimal GB; defaults to 2. Encoding buffers and process overhead need additional memory. |
| `--max-source-gb` | Maximum reserved NetCDF source bytes in decimal GB; defaults to 16. Conversion requires additional space. |
| `--refresh` | Retrieve current sources and replace selected stored fields. |

NCAR packages analysis fields as one variable per month, and radiation and precipitation in roughly half-month files. Selecting a single day still downloads whole source files; only selected hours become GeoTIFFs. A forecast file can supply hours on both sides of a month boundary and is downloaded once, then retained until both selected months are published.

Transfers show bytes, speed, elapsed time, and estimated remaining transfer time. Month messages identify availability lookup, overlapping download/processing, independent native decoding chunks, and publication. There is no overall backfill completion estimate.

## Backfill from 1950

To download the selected variables from 1950 through the latest data available from NCAR:

```powershell
python -m era5_pull_pipeline pull --start-date 1950-01-01 --variables 2t 2d 10u 10v sp ssrd strd mtpr --archive archive
```

NCAR updates monthly and typically trails real time by about 3–4 months. Availability is checked separately for each variable. Unavailable hours remain absent from coverage and are checked again on subsequent runs, so the same command extends the archive as NCAR adds data. An explicit `--end-date` limits the requested interval.

The workflow processes one month at a time and prefetches future source files while the current month is processing. Lookahead advances month by month until the source budget fills or an unavailable month is reached. At most `--download-workers` transfers are active across current and prefetched months. Each new file reserves its full size before transfer, including partial and retained sources. Prefetch uses only spare `--max-source-gb` capacity; files that do not fit wait until current-month sources are released. If the required current month cannot fit, the command reports the required size before starting its new transfers. Increase `--max-source-gb` or select fewer variables.

Completed or reused sources are divided at their native NetCDF temporal chunk boundaries. Separate processes decode and encode those chunks concurrently, including multiple chunks from the same source. A job reads its native chunks once, keeps its decoded arrays in memory, and writes validated hourly COGs. There is no full-month decoding barrier or decoded scratch file in `pull`. Decoding, encoding, downloads, local-to-archive uploads, and future-month availability lookup can overlap. A dedicated publication thread owns the archive writer lock and SQLite connection. It combines completed chunks into transaction batches and uses up to eight file workers to install their COGs after the ready journal commits. Every file worker finishes before coverage is recorded or a publication error is returned.

`--processing-workers` bounds active decoding/encoding jobs, and `--max-decoded-gb` bounds their combined decoded-array reservations. Those reservations are released when encoding finishes. A separate limit of twice the processing worker count bounds native COG batches from job submission through durable publication, including queued and active uploads, and the catalog request queue holds at most one request per processing worker. When uploads or publication fall behind, these limits pause new encoding while transfer slots continue to refill within the source budget. Common analysis chunks contain 27 hours (about 112 MB decoded at float32); forecast chunks contain 12 hours (about 50 MB). Each job additionally needs compression, validation, and library buffers and may stage one COG per selected hour in its native chunk. These limits bound work independently of the total requested date range. If one native chunk cannot fit, increase `--max-decoded-gb`; the completed source is retained for retry. A 2 GB decoded budget can accommodate sixteen of those analysis chunks, excluding the additional encoding/process memory.

The source budget limits staged NetCDF bytes, not the published archive or processing memory. Use `--processing-workers 1` to run one native chunk job at a time while retaining download overlap and bounded prefetch. Numerical libraries use one thread per process, so they do not create another pool of threads inside every worker. More workers can increase CPU use and storage contention; compare the publication rate when choosing a count. Retained source inputs are released after their selected monthly work is published, except files still supplying a later selected month.

## Local staging for a network archive

Choose a directory on a local SSD with enough free space for retained source files and bounded COG batches. This example uses 32 processing workers on a machine with 32 logical CPUs, with a 4 GB decoded-array budget and additional memory for encoding and transfer buffers:

```powershell
python -m era5_pull_pipeline pull --start-date 2000-01-01 --variables 2t 2d 10u 10v sp ssrd strd mtpr --archive "Z:/wwf-resilience-platform/era5-cog" --staging-dir "D:/era5-staging/era5-cog" --download-workers 8 --processing-workers 32 --upload-workers 32 --max-decoded-gb 4 --max-source-gb 32
```

New NetCDF downloads go to the local directory. Each process encodes one COG in memory, writes its completed bytes sequentially to staging, then reopens and validates the actual file. This adds one encoded COG buffer per active processing worker, released before the next observation. Upload workers copy finished files to archive-side staging and flush them before publication installs them and records coverage. Downloads and conversion continue during uploads until their resource limits fill. Uploads add a bounded copy buffer per worker; local COG storage is covered by the same limit of twice the processing worker count in native batches. Allow space beyond `--max-source-gb` for these outputs. Published files and the catalog remain in the archive.

The catalog remembers the absolute local directory, so later commands can omit `--staging-dir`. Existing retained downloads remain at their recorded archive paths and are reused there; new downloads use the local directory. Both locations count toward the same source budget. Each staging directory belongs to one running writer and must be outside the archive. Choose another directory only after its cataloged local work has finished. Keep the local directory available when resuming unfinished work.

## Variables and time semantics

Names come directly from NCAR's file inventory; examples include:

| Name | Variable |
| --- | --- |
| `2t` | 2 metre temperature |
| `2d` | 2 metre dewpoint temperature |
| `10u`, `10v` | 10 metre wind components |
| `sp` | Surface pressure |
| `ssrd`, `strd` | Downward surface solar and thermal radiation |
| `ssr`, `str` | Net surface solar and thermal radiation |
| `mtpr` | Mean total precipitation rate |

The pipeline retains source values, units, grid coordinates, UTC timestamps, decoded precision, and interval metadata. Analysis fields use their valid timestamps directly. Forecast valid time is initialization time plus lead hours.

Radiation accumulations describe the preceding hour and are stored without differencing. The source radiation unit `W m**-2 s` is energy per square metre, equivalent to J/m². `mtpr` describes the mean rate over the preceding hour in `kg m**-2 s**-1`; multiplying by 3,600 gives that hour's water-equivalent precipitation in mm. The archive retains the rate without performing that conversion.

Original source attributes, including upstream precision-processing metadata, remain in provenance. Lossless DEFLATE compression preserves NCAR's supplied decoded values; it does not reverse upstream processing. See the [ERA5 data documentation](https://confluence.ecmwf.int/spaces/CKB/pages/76414402/ERA5%2Bdata%2Bdocumentation).

## Stop, resume, and refresh

Press Ctrl+C to stop. No new processing jobs are scheduled; active workers finish before input files are released. Downloads stop between received chunks and retain partial bytes. Local COG uploads stop between copy blocks; partial uploads stay unpublished. An idle network read times out after 30 seconds. Run the same ordinary `pull` command to resume. SQLite supplies recorded paths and selections, completed downloads are reused directly, and partial downloads resume from their saved byte position. Transient transfer failures allow up to three attempts with backoff. Requests are pinned to the discovered source identity so bytes from different versions cannot be combined.

The pull command prepares a source's selected observations in one transaction. Completed chunks accumulate while publication is busy; the next publication combines the waiting chunks into one batch, with one transaction recording validated files as ready and another recording coverage after installation. An idle publisher starts immediately. Each constituent native chunk still counts against the staging limit until its batch is acknowledged. Files are flushed before the ready commit. A batch is acknowledged only after its coverage commit; an interrupted installation can recover a mix of staged and already installed files. Failed conversion or publication retains its source files, and a restart skips completed observations, rebuilds incomplete files, or finishes a validated publication. NetCDF inputs are removed only after all their selected hours are published and recorded in SQLite. Completed ordinary repeats require no source access. With local staging, startup finishes ready archive publications, then removes cataloged uncommitted local COGs and partial uploads so they can be rebuilt from retained NetCDF inputs. It does not redownload completed inputs.

Another application's active SQLite read transaction can temporarily block a catalog commit. SQLite waits up to 10 seconds for a lock; a busy commit then gets three additional attempts with 1-, 2-, and 4-second pauses, about 47 seconds total for a continuously blocked commit. Each retry is logged. The writer keeps the transaction open and retries only its commit. Downloads, conversion, and uploads can continue within their resource limits while publication waits. If the lock persists, the transaction rolls back and the command stops with its original error and recoverable progress. Finish or close the other application's read transaction, then rerun the same command. Other database errors propagate without these commit retries.

Use `--refresh` to check current source identities and replace selected stored hours:

```powershell
python -m era5_pull_pipeline pull --start-date 2000-01-01 --end-date 2000-01-01 --variables 2t --archive downloads/manual-cog --refresh
```

This replaces January 1 temperature while preserving the other hours and variables. Every selected hour in that month must be available before downloads start. Each source is checked for its selected hours before writing its observations. A failure can leave earlier observations refreshed; rerunning `--refresh` completes the selection. A newer source replaces any older pending source for the same selected hours after publication succeeds. Unrelated pending selections remain available.

An interrupted refresh reuses staged files when they match the current inventory. Rerunning `--refresh` selects the entire interval again, including months already refreshed. Adjust the start date to continue only the unfinished interval.

## Output contract

```text
archive/
  dataset.yaml
  catalog.sqlite
  1999/12/2_metre_temperature/
    2_metre_temperature_19991231T230000Z.tif
  2000/01/2_metre_temperature/
    2_metre_temperature_20000101T000000Z.tif
  2000/01/mean_total_precipitation_rate/
    mean_total_precipitation_rate_20000101T000000Z.tif
  staging/
    ncar/
    observations/
    decoded/
```

The filename is `<variable>_YYYYMMDDTHHMMSSZ.tif` under `YYYY/MM/<variable>/`. Its timestamp is the observation's valid UTC time. Each file contains one full-resolution band, DEFLATE lossless compression, 512 × 512 tiles, and nearest-neighbor internal display overviews. Calculations read the full-resolution band; overviews contain sampled values for display. Source precision is retained, including float64 when supplied. Floating-point missing cells use NaN NoData. An observation containing only missing cells still has a file and catalog row; an absent observation has neither.

Longitude columns are reordered without changing values from 0…359.75° to sample centers −180…179.75°. Latitude centers remain 90…−90°. The 721 × 1440 grid uses EPSG:4326 and `AREA_OR_POINT=Point`. Its GDAL geotransform is `[-180.125, 0.25, 0, 90.125, 0, -0.25]`. The half-cell outer bounds are −180.125…179.875° longitude and −90.125…90.125° latitude. These edges preserve the original sample centers, including both polar rows; no pixels are shifted, dropped, resampled, or reprojected.

The producer creates this root descriptor:

```yaml
id: era5-ncar
title: ERA5 hourly weather
source:
  format: temporal_cog
  catalog: catalog.sqlite
```

`source.format: temporal_cog` declares a temporal raster archive located through the SQLite `observations` view. Published paths and archive-side staging paths are relative to the archive root and use `/` separators. Local source and COG paths are relative to the separately configured local directory; its absolute location is an operational setting in the catalog. A completed archive can move without rewriting its observation paths. To resume unfinished work after moving an archive, preserve both its archive-side staging and its configured local directory.

Consumers query `observations`; they do not need to infer metadata from filenames or source parameter codes:

| Column | Meaning |
| --- | --- |
| `variable`, `name`, `units` | Stable descriptive variable identifier, human-readable name, and original source unit string. |
| `path`, `band` | Archive-relative GeoTIFF path and 1-based band number (1). |
| `valid_time` | Observation timestamp, integer Unix seconds in UTC. |
| `reference_time` | Forecast initialization time in the same encoding; NULL for instantaneous analysis. |
| `interval_start`, `interval_end` | UTC interval boundaries in Unix seconds. Instantaneous fields have both equal to `valid_time`. |
| `temporal_type` | `instant`, `mean`, or `accumulation`. Hourly means and accumulations represent the preceding interval `(interval_start, interval_end]`. |
| `dtype`, `nodata` | Decoded NumPy type name and NoData value; `nodata` is the text `NaN` for floating rasters or SQL NULL when absent. |
| `crs`, `transform`, `height`, `width` | CRS identifier, JSON array in GDAL six-value order, and raster dimensions. |
| `start_step`, `end_step`, `step_units` | Forecast leads from reference time; seconds (`s`), or NULL leads for analysis. |
| `source_file_id`, `source_variable`, `object_key`, `etag`, `last_modified` | Provenance linking the observation to the exact provider object. |
| `retrieved_at` | Latest successful retrieval time as an ISO UTC timestamp, retained after the NetCDF download is removed. |

The primary observation key is `(variable, valid_time)`. Source attributes, including upstream precision and packed-value encoding, are retained in `source_files.attributes_json`; variable metadata are in `variables.attributes_json`. The `observations` view joins the catalog's existing coverage, variable, and source records. It is the consumer interface, not a separate metadata database. TIFFs also carry units, variable names, UTC times, interval semantics, and source identifiers as metadata.

Example query and full-resolution read:

```python
from contextlib import closing
from pathlib import Path
import sqlite3
import rasterio

archive = Path("downloads/manual-cog")
with closing(sqlite3.connect(archive / "catalog.sqlite")) as db:
    row = db.execute(
        "SELECT path, band, units FROM observations "
        "WHERE variable = ? ORDER BY valid_time LIMIT 1",
        ("2_metre_temperature",),
    ).fetchone()
with rasterio.open(archive / row[0]) as raster:
    values = raster.read(row[1])
    print(values.shape, values.dtype, row[2], raster.transform)
```

One writer owns the archive. Consumers follow **update → refresh → calculate**: finish the producer update, refresh their observation listing, then calculate while source files remain unchanged. Each COG is finished, read back, and validated before publication. A durable SQLite journal bridges file installation and coverage recording so interrupted publication can finish on restart. Observations awaiting that commit are excluded from the public view. There are no historical raster copies or concurrent-reader snapshots.

## Compact catalog metadata

New archives publish an `observation_summary` relation for consumers that need variables, grids and time coverage without reading every observation. Publication maintains its counts and bounds together with the observation catalog. Summaries preserve distinct metadata groups so consumers can still detect inconsistent grids or variable descriptions. The public `observations` interface remains available for selecting and reading individual rasters.

For an existing hourly or daily archive, install the updated producer and build the summary once:

```powershell
python -m era5_pull_pipeline build-summary --archive archive
```

This command holds the archive's existing writer lock and validates its observation metadata without opening TIFFs. The first build reads the full index and may take several minutes for a large network archive. It reports observation, variable and metadata-group counts. Rerun it to rebuild after an interrupted attempt. Use this producer version for subsequent archive updates so publication keeps the summary current, then refresh the consuming application's catalog before calculating.

The summary is unavailable while a ready publication remains unfinished; consumers can use `observations` until recovery completes. An archive without an initialized summary also continues to support the ordinary observation interface. Summary field definitions and publication maintenance are in [the summary module](src/era5_pull_pipeline/observation_summary.py).

## Representative sample

[examples/era5-cog-sample.zip](examples/era5-cog-sample.zip) contains a ready-to-read `era5-cog-sample/` archive: the descriptor, SQLite catalog, and six real global rasters for temperature, accumulated solar radiation, and mean precipitation rate at **1999-12-31 23:00 UTC** and **2000-01-01 00:00 UTC**. It has no pending downloads and uses the same output contract as a full archive.

```powershell
python -m zipfile -e examples/era5-cog-sample.zip downloads
```

Use `downloads/era5-cog-sample/dataset.yaml` for integration, or set the Python inspection example's archive path to `downloads/era5-cog-sample`.

## Separate download and ingestion

To preview whole source files and their sizes without creating local state:

```powershell
python -m era5_pull_pipeline download-ncar --start-date 2000-01-01 --end-date 2000-01-31 --variables 2t ssrd mtpr --dry-run
```

For a local download followed by offline ingestion:

```powershell
python -m era5_pull_pipeline download-ncar --start-date 2000-01-01 --end-date 2000-01-31 --variables 2t --archive downloads/local-ncar
python -m era5_pull_pipeline ingest-ncar --archive downloads/local-ncar --year 2000 --month 1
```

`download-ncar` retains all selected files under `staging/ncar/` and records selected hours in SQLite. Both standalone commands honor a local staging directory previously configured by `pull`. It supports `--download-workers` but does not impose the bulk workflow's source budget; use `pull` for long backfills. `ingest-ncar` publishes pending selections for one month without network access, using the serial offline ingestion path and disk-backed decoded scratch arrays. Add `--refresh` to ingestion to replace their stored values.

## Standalone CDS daily downloads

[scripts/fetch_era5.py](scripts/fetch_era5.py) downloads global daily temperature means and precipitation totals from the [CDS daily-statistics service](https://cds.climate.copernicus.eu/datasets/derived-era5-single-levels-daily-statistics). Configure credentials through [cdsapi's normal setup](https://cds.climate.copernicus.eu/how-to-api) and accept the dataset terms before downloading. Install its optional client separately:

```powershell
python -m pip install "cdsapi>=0.7.7"
python scripts/fetch_era5.py --start-date 2026-10-01 --end-date 2026-10-31 --output-dir downloads/cds-daily --dry-run
```

Remove `--dry-run` to download. Dates are inclusive UTC days. Omitting `--end-date` selects just the start date. Requests are grouped by calendar month and use hourly inputs for the daily statistics. Filenames identify the selected dates, variable and statistic. Download-only mode defaults to `era5_daily_<selected dates>` under the current directory. Repeat a command to skip completed downloads and retry interrupted ones. A dry run prints requests without loading credentials, contacting CDS or writing files.

To publish a separate daily COG archive, install the project and the CDS client, then run:

```powershell
python scripts/fetch_era5.py --archive era5-daily --start-date 1979-01-01 --end-date 1979-01-31
```

The archive contains the daily minimum, mean and maximum of hourly 2 m temperature (°C) and precipitation rate (mm/h), plus daily total precipitation (mm). Each UTC day is labeled by the date it covers and indexed at the following midnight. Sum the precipitation totals for a period. Repeat the command to resume missing days or extend the dates. Use a separate directory from the NCAR archives.

CDS can return a NetCDF directly or inside a ZIP. Add `--output-dir` to retain the responses or reuse a previous download. Otherwise staged responses are removed after their days are published. Keep the archive unchanged while reading it.

To reuse an existing hourly archive, specify the hourly source and a private work directory.

```powershell
python scripts/fetch_era5.py --archive era5-daily --hourly-archive archive-hourly --work-dir daily-work --start-date 2000-01-01 --end-date 2000-01-31
```

The hourly archive stays read-only. Use separate, non-overlapping directories for the hourly data, daily output and private work files. The producer skips published grids, reads available hours locally, and requests missing hours from NCAR. Only daily fields still missing after that step require CDS. A dry run lists the possible CDS requests without querying either archive or provider.

Temperature uses the 24 samples from 00:00 through 23:00 UTC. Precipitation uses the 24 hourly rates ending at 01:00 through the following midnight. A missing cell in any hour stays missing in the daily result. Integrating rates locally can differ slightly from the separately encoded CDS daily total. The daily observation records how it was derived.

## Tests

Install the optional test dependencies and run:

```powershell
python -m pip install -e ".[test]"
python -m pytest -q --tb=short
```

Tests use local NetCDF fixtures, real SQLite/COG files, the included global sample, and a local HTTP server. They exercise exact pixel/NoData preservation, georeferencing, time semantics, byte-range resume, concurrency, month boundaries, selected refresh, publication recovery, local upload interruption and backpressure, source cleanup, relocation, and resource limits without contacting external services.
