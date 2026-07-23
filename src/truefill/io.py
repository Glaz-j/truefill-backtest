from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .market import read_table


def load_scores(
    path: str | Path,
    score_column: str = "score",
    date_column: str = "date",
    instrument_column: str = "instrument",
) -> pd.Series:
    path = Path(path)
    if path.suffix.lower() in {".pkl", ".pickle"}:
        obj = pd.read_pickle(path)
    else:
        obj = read_table(path)
    if isinstance(obj, pd.Series):
        score = obj
    elif isinstance(obj, pd.DataFrame) and isinstance(obj.index, pd.MultiIndex):
        score = obj[score_column] if score_column in obj else obj.iloc[:, 0]
    elif isinstance(obj, pd.DataFrame):
        required = {date_column, instrument_column, score_column}
        missing = sorted(required - set(obj.columns))
        if missing:
            raise ValueError(f"score data is missing required columns: {missing}")
        index = pd.MultiIndex.from_arrays(
            [
                pd.to_datetime(obj[date_column], errors="raise").dt.normalize(),
                obj[instrument_column].astype(str),
            ],
            names=["datetime", "instrument"],
        )
        score = pd.Series(obj[score_column].to_numpy(), index=index, name=score_column)
    else:
        raise TypeError(f"unsupported score payload: {type(obj).__name__}")
    if not isinstance(score.index, pd.MultiIndex) or score.index.nlevels != 2:
        raise ValueError("scores require a two-level (datetime, instrument) index")
    score.index = score.index.set_names(["datetime", "instrument"])
    return pd.to_numeric(score, errors="coerce").dropna().astype("float64").sort_index()


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if np.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    Path(path).write_text(
        json.dumps(json_safe(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
