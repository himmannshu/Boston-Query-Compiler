from pathlib import Path

import duckdb
import pytest

from boston_query.sql_templates import TABLE

FIXTURE_311 = Path(__file__).parent / "fixtures" / "mini_311.csv"
FIXTURE_VISION_ZERO = Path(__file__).parent / "fixtures" / "mini_vision_zero.csv"


@pytest.fixture
def con():
    connection = duckdb.connect()
    connection.execute(
        f"CREATE VIEW {TABLE['service_requests']} AS SELECT * FROM read_csv_auto('{FIXTURE_311.as_posix()}')"
    )
    connection.execute(
        f"CREATE VIEW {TABLE['vision_zero_crashes']} AS SELECT * FROM read_csv_auto('{FIXTURE_VISION_ZERO.as_posix()}')"
    )
    yield connection
    connection.close()
