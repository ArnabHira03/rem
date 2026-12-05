import uuid

import pytest

from rem.ids import canonical_job_id, canonical_memory_id

LOWER = "0f8fad5b-d9cb-469f-a165-70867728950e"


def test_lowercase_memory_id_is_accepted():
    assert canonical_memory_id(LOWER) == LOWER


def test_uppercase_memory_id_is_lowercased():
    assert canonical_memory_id(LOWER.upper()) == LOWER


@pytest.mark.parametrize("value", [
    "{" + LOWER + "}", "urn:uuid:" + LOWER, LOWER.replace("-", ""), "", " " + LOWER, LOWER + " ",
    LOWER + "\n", " ", LOWER[:-1] + "g", LOWER + "/confirm?", LOWER + "/confirm#", "x/../../jobs/retry?",
    LOWER[:35] + "%", LOWER.replace("-", "_"),
    uuid.UUID(LOWER), None, 1, 1.0, b"0f8fad5b-d9cb-469f-a165-70867728950e", [LOWER],
])
def test_bad_memory_ids_are_rejected(value):
    with pytest.raises(ValueError, match="not a memory id"):
        canonical_memory_id(value)


@pytest.mark.parametrize("value, expected", [(1, 1), (42, 42), ("1", 1), ("42", 42), ("1000", 1000)])
def test_valid_job_ids(value, expected):
    result = canonical_job_id(value)
    assert result == expected and type(result) is int


@pytest.mark.parametrize("value", [
    "007", "0", 0, -1, "-1", True, False, None, "+1", " 1", "1 ", "1\n", "", "1/", "1?", "1#", "1/../retry",
    "1.0", 1.0, "١", "a",
])
def test_bad_job_ids_are_rejected(value):
    with pytest.raises(ValueError):
        canonical_job_id(value)
