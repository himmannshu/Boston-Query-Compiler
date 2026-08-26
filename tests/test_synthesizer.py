from datetime import datetime

from boston_query.executor import Evidence
from boston_query.synthesizer import numeric_fidelity_ok


def _evidence(rows, columns=("value",)):
    return Evidence(sql="", params={}, columns=list(columns), rows=rows)


def test_fidelity_ok_when_number_matches():
    ev = _evidence([(342,)])
    assert numeric_fidelity_ok("There were 342 noise complaints.", ev)


def test_fidelity_ok_with_comma_formatting():
    ev = _evidence([(12996,)])
    assert numeric_fidelity_ok("There were 12,996 pothole requests.", ev)


def test_fidelity_fails_on_invented_number():
    ev = _evidence([(342,)])
    assert not numeric_fidelity_ok("There were about 300 noise complaints.", ev)


def test_fidelity_ok_with_multiple_rows():
    ev = _evidence([("Dorchester", 121), ("Roxbury", 112)], columns=["neighborhood", "value"])
    assert numeric_fidelity_ok("Dorchester had 121 and Roxbury had 112.", ev)


def test_fidelity_ignores_non_numeric_text():
    ev = _evidence([(5,)])
    assert numeric_fidelity_ok("There were 5 cases.", ev)


def test_fidelity_allows_numbers_echoed_from_context():
    # "2023" isn't in the evidence, but it's in the question being restated -- not a computed claim.
    ev = _evidence([(5,)])
    assert numeric_fidelity_ok(
        "There were 5 cases in 2023.", ev, context="How many cases were filed in 2023?"
    )


def test_fidelity_still_fails_for_number_absent_from_both():
    ev = _evidence([(5,)])
    assert not numeric_fidelity_ok(
        "There were 500 cases in 2023.", ev, context="How many cases were filed in 2023?"
    )


def test_fidelity_allows_year_from_a_date_column():
    # Regression: dates weren't captured by the old int/float-only check, so any natural mention
    # of the year from a lookup/search result's date column incorrectly failed the guard.
    ev = _evidence([("ALT123", datetime(2024, 2, 6))], columns=["permitnumber", "issued_date"])
    assert numeric_fidelity_ok("This permit was issued in 2024.", ev)


def test_fidelity_allows_number_embedded_in_a_string_field():
    ev = _evidence([("42 Charles St",)], columns=["address"])
    assert numeric_fidelity_ok("The project is located at 42 Charles St.", ev)
