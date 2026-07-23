from __future__ import annotations

from typing import Any


def normalize_instrument(value: Any) -> str:
    """Normalize common A-share codes while preserving generic identifiers."""

    text = str(value).strip().upper()
    if not text:
        return text
    compact = text.replace(" ", "")
    if "." in compact:
        code, suffix = compact.rsplit(".", 1)
        if suffix in {"SH", "SZ", "BJ"} and code.isdigit():
            return f"{suffix}{code.zfill(6)}"
    if len(compact) == 8 and compact[:2] in {"SH", "SZ", "BJ"}:
        return compact
    return compact


def is_cn_a_equity(instrument: str) -> bool:
    instrument = normalize_instrument(instrument)
    exchange = instrument[:2]
    code = instrument[2:]
    equity_prefixes = {
        "SH": ("600", "601", "603", "605", "688", "689"),
        "SZ": ("000", "001", "002", "003", "300", "301"),
        "BJ": ("4", "8", "9"),
    }
    return code.startswith(equity_prefixes.get(exchange, ()))
