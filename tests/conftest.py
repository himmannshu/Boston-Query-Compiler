from pathlib import Path

import duckdb
import pytest

from boston_query.sql_templates import TABLE

FIXTURE_CSV = Path(__file__).parent / "fixtures" / "mini_311.csv"


@pytest.fixture
def con():
    connection = duckdb.connect()
    connection.execute(
        f"CREATE VIEW {TABLE} AS SELECT * FROM read_csv_auto('{FIXTURE_CSV.as_posix()}')"
    )
    yield connection
    connection.close()
