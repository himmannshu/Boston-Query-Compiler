"""Build data/processed/service_requests.parquet from the raw yearly 311 CSVs.

See data/schema_notes.md for the confirmed schema this depends on.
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


if __name__ == "__main__":
    path = build_service_requests_parquet()
    print(f"Wrote {path}")
