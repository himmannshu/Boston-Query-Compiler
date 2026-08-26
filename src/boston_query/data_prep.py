"""Build data/processed/*.parquet from the raw source CSVs.

See data/schema_notes.md for the confirmed schemas this depends on.
"""

from pathlib import Path

import duckdb

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"
YEARS = (2022, 2023, 2024)


def build_service_requests_parquet() -> Path:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "service_requests.parquet"

    raw_paths = [RAW_DIR / f"311_{year}.csv" for year in YEARS]
    missing = [p for p in raw_paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing raw 311 CSVs: {missing}. Download them from "
            "https://data.boston.gov/dataset/311-service-requests first."
        )

    union_sql = " UNION ALL BY NAME ".join(
        f"SELECT * FROM read_csv_auto('{p.as_posix()}')" for p in raw_paths
    )

    con = duckdb.connect()
    con.execute(f"""
        COPY (
            SELECT
                case_enquiry_id,
                open_dt,
                closed_dt,
                case_status,
                on_time,
                subject,
                reason,
                type,
                neighborhood,
                location,
                latitude,
                longitude
            FROM ({union_sql})
        ) TO '{out_path.as_posix()}' (FORMAT PARQUET)
    """)
    con.close()
    return out_path


def build_vision_zero_parquet() -> Path:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "vision_zero_crashes.parquet"

    raw_path = RAW_DIR / "vision_zero_crashes.csv"
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Missing {raw_path}. Download it from "
            "https://data.boston.gov/dataset/vision-zero-crash-records first."
        )

    con = duckdb.connect()
    # dispatch_ts arrives as TIMESTAMPTZ; cast to plain TIMESTAMP (Boston local time) so it's
    # consistent with service_requests' open_dt/closed_dt and doesn't require pytz downstream.
    # 2022-2024 only, matching the service_requests window (see data/schema_notes.md).
    con.execute(f"""
        COPY (
            SELECT
                row_number() OVER (ORDER BY dispatch_ts) AS crash_id,
                CAST(dispatch_ts AS TIMESTAMP) AS dispatch_ts,
                mode_type,
                location_type,
                street,
                lat,
                long
            FROM read_csv_auto('{raw_path.as_posix()}')
            WHERE CAST(dispatch_ts AS DATE) BETWEEN '2022-01-01' AND '2024-12-31'
        ) TO '{out_path.as_posix()}' (FORMAT PARQUET)
    """)
    con.close()
    return out_path


def build_building_permits_parquet() -> Path:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "building_permits.parquet"

    raw_path = RAW_DIR / "building_permits.csv"
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Missing {raw_path}. Download it from "
            "https://data.boston.gov/dataset/approved-building-permits first."
        )

    con = duckdb.connect()
    # declared_valuation arrives as "$36,500.00" (VARCHAR); strip formatting and cast to DOUBLE.
    # issued_date arrives as TIMESTAMPTZ; cast to plain TIMESTAMP for the same reason as
    # vision_zero_crashes's dispatch_ts (avoids pytz downstream, comparable to open_dt/dispatch_ts).
    # `description` is dropped -- confirmed against real data to be a coarse ~44-value categorical
    # (effectively a duplicate of permittypedescr), not free text; `comments` is the real free-text
    # field (93% of 2022-2024 rows have >20 chars) and is what retrieval.py indexes for search.
    con.execute(f"""
        COPY (
            SELECT
                permitnumber,
                worktype,
                permittypedescr,
                comments,
                CAST(replace(replace(declared_valuation, '$', ''), ',', '') AS DOUBLE) AS declared_valuation,
                CAST(issued_date AS TIMESTAMP) AS issued_date,
                status,
                occupancytype,
                sq_feet,
                address,
                city,
                zip,
                y_latitude,
                x_longitude
            FROM read_csv_auto('{raw_path.as_posix()}')
            WHERE CAST(issued_date AS DATE) BETWEEN '2022-01-01' AND '2024-12-31'
        ) TO '{out_path.as_posix()}' (FORMAT PARQUET)
    """)
    con.close()
    return out_path


if __name__ == "__main__":
    path = build_service_requests_parquet()
    print(f"Wrote {path}")
    path = build_vision_zero_parquet()
    print(f"Wrote {path}")
    path = build_building_permits_parquet()
    print(f"Wrote {path}")
