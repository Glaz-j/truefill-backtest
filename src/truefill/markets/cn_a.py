from __future__ import annotations

from typing import Any

from ..symbols import normalize_instrument


def _normalized_name(name: Any) -> str:
    return (
        str(name or "")
        .upper()
        .replace(" ", "")
        .replace("\u3000", "")
        .replace("\uff0a", "*")
    )


def is_st_name(name: Any) -> bool:
    text = _normalized_name(name)
    return "ST" in text or "\u9000" in text or "DELIST" in text


def is_star_st_or_delisting(name: Any) -> bool:
    text = _normalized_name(name)
    return "*ST" in text or "\u9000" in text or "DELIST" in text


def limit_threshold(instrument: str, is_st: bool = False) -> float:
    """Return a conservative limit-detection threshold for China A-shares."""

    instrument = normalize_instrument(instrument)
    code = instrument[2:] if len(instrument) == 8 else instrument
    if bool(is_st):
        return 0.048
    if instrument.startswith("BJ") or code.startswith(("4", "8")):
        return 0.295
    if instrument.startswith("SH688") or code.startswith(("300", "301")):
        return 0.195
    return 0.095
