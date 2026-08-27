from boston_query.baseline_rag import _serialize_contextual, _serialize_naive

SR_ROW = {
    "case_enquiry_id": 101004113298,
    "open_dt": "2022-01-01 00:16:00",
    "closed_dt": "2022-01-10 08:42:23",
    "case_status": "Closed",
    "on_time": "ONTIME",
    "subject": "Inspectional Services",
    "reason": "Housing",
    "type": "Unsatisfactory Utilities",
    "neighborhood": "Beacon Hill",
    "location": "47 W Cedar St",
    "latitude": 42.35,
    "longitude": -71.06,
}

VZ_ROW = {
    "crash_id": 1,
    "dispatch_ts": "2022-01-01 12:49:04",
    "mode_type": "mv",
    "location_type": "Intersection",
    "street": None,
    "lat": 42.34,
    "long": -71.05,
}

BP_ROW = {
    "permitnumber": "A1007611",
    "worktype": "INTEXT",
    "permittypedescr": "Amendment to a Long Form",
    "comments": "Amend plans to alter interior.",
    "declared_valuation": 8000.0,
    "issued_date": "2023-04-19 06:08:59",
    "status": "Closed",
    "occupancytype": "1-3FAM",
    "sq_feet": 0.0,
    "address": "1 Main St",
    "city": "East Boston",
    "zip": "02128",
    "y_latitude": 42.37,
    "x_longitude": -71.04,
}


def test_serialize_naive_includes_all_fields():
    text = _serialize_naive("service_requests", SR_ROW)
    for key in SR_ROW:
        assert key in text
    assert "101004113298" in text


def test_serialize_naive_handles_none():
    text = _serialize_naive("vision_zero_crashes", VZ_ROW)
    assert "street: unknown" in text


def test_serialize_contextual_service_requests_mentions_key_facts():
    text = _serialize_contextual("service_requests", SR_ROW)
    assert "Housing" in text
    assert "Beacon Hill" in text
    assert "Closed" in text


def test_serialize_contextual_open_case_says_still_open():
    row = {**SR_ROW, "closed_dt": None}
    text = _serialize_contextual("service_requests", row)
    assert "still open" in text


def test_serialize_contextual_vision_zero():
    text = _serialize_contextual("vision_zero_crashes", VZ_ROW)
    assert "mv" in text
    assert "Intersection" in text


def test_serialize_contextual_building_permits_formats_valuation():
    text = _serialize_contextual("building_permits", BP_ROW)
    assert "$8,000" in text
    assert "East Boston" in text


def test_serialize_naive_vs_contextual_are_different():
    # The whole point of the naive/contextual distinction -- they must not collapse to the same text.
    assert _serialize_naive("building_permits", BP_ROW) != _serialize_contextual("building_permits", BP_ROW)
