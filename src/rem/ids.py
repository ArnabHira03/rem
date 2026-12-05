import re

_MEMORY_ID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_JOB_ID = re.compile(r"[1-9][0-9]*")


def canonical_memory_id(value) -> str:
    if not isinstance(value, str) or len(value) != 36 or not _MEMORY_ID.fullmatch(value):
        raise ValueError(f"not a memory id: {value!r}")
    return value.lower()


def canonical_job_id(value) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
        return value
    if isinstance(value, str) and _JOB_ID.fullmatch(value):
        return int(value)
    raise ValueError(f"not a job id: {value!r}")
