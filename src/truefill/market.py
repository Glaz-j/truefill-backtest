from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .markets.cn_a import is_st_name, is_star_st_or_delisting
from .models import DailyBar, SecurityStatus
from .symbols import normalize_instrument


def _as_bool(value: object, default: bool) -> bool:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return bool(default)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "1", "yes", "y"}:
            return True
        if text in {"false", "0", "no", "n", ""}:
            return False
    return bool(value)


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if suffix in {".csv", ".txt"}:
        return pd.read_csv(path)
    if suffix in {".pkl", ".pickle"}:
        obj = pd.read_pickle(path)
        if not isinstance(obj, pd.DataFrame):
            raise TypeError(f"{path} must contain a pandas DataFrame")
        return obj
    raise ValueError(f"unsupported table format for {path}; use parquet, csv, or pickle")


class SecurityStatusStore:
    def __init__(self, frame: pd.DataFrame | None = None) -> None:
        self.by_key: dict[tuple[pd.Timestamp, str], SecurityStatus] = {}
        self.static: dict[str, SecurityStatus] = {}
        self.covered_dates: set[pd.Timestamp] = set()
        if frame is None or frame.empty:
            return
        data = frame.copy()
        if "instrument" not in data:
            raise ValueError("status data requires an instrument column")
        data["instrument"] = data["instrument"].map(normalize_instrument)
        if "date" not in data:
            data["date"] = pd.NaT
        data["date"] = pd.to_datetime(data["date"], errors="coerce").dt.normalize()
        for row in data.to_dict("records"):
            instrument = str(row["instrument"])
            raw_name = row.get("name")
            name = "" if raw_name is None or pd.isna(raw_name) else str(raw_name)
            status = SecurityStatus(
                name=name,
                is_st=_as_bool(row.get("is_st"), is_st_name(name)),
                is_star_st_or_delisting=_as_bool(
                    row.get("is_star_st_or_delisting"),
                    is_star_st_or_delisting(name),
                ),
                is_point_in_time=pd.notna(row["date"]),
            )
            if pd.notna(row["date"]):
                date = pd.Timestamp(row["date"]).normalize()
                self.by_key[(date, instrument)] = status
                self.covered_dates.add(date)
            else:
                self.static[instrument] = status

    def get(self, date: pd.Timestamp, instrument: str) -> SecurityStatus:
        key = (pd.Timestamp(date).normalize(), normalize_instrument(instrument))
        if key in self.by_key:
            return self.by_key[key]
        return self.static.get(key[1], SecurityStatus())

    def pair_coverage(self, pairs: Iterable[tuple[pd.Timestamp, str]]) -> float:
        normalized = {
            (pd.Timestamp(date).normalize(), normalize_instrument(instrument))
            for date, instrument in pairs
        }
        if not normalized:
            return np.nan
        return float(np.mean([key in self.by_key for key in normalized]))


@dataclass
class MarketDataPortal:
    calendar: pd.DatetimeIndex
    raw: dict[str, pd.DataFrame]
    qfq_open: pd.DataFrame
    statuses: SecurityStatusStore
    prev_close: pd.DataFrame | None = None

    @classmethod
    def from_frame(
        cls,
        bars: pd.DataFrame,
        statuses: pd.DataFrame | None = None,
    ) -> MarketDataPortal:
        required = {"date", "instrument", "open", "high", "low", "close", "amount"}
        missing = sorted(required - set(bars.columns))
        if missing:
            raise ValueError(f"bar data is missing required columns: {missing}")
        data = bars.copy()
        data["date"] = pd.to_datetime(data["date"], errors="raise").dt.normalize()
        data["instrument"] = data["instrument"].map(normalize_instrument)
        if data.duplicated(["date", "instrument"]).any():
            raise ValueError("bar data contains duplicate (date, instrument) rows")
        calendar = pd.DatetimeIndex(sorted(data["date"].unique())).normalize()
        instruments = sorted(data["instrument"].unique())
        raw: dict[str, pd.DataFrame] = {}
        for field in ("open", "high", "low", "close", "volume", "amount"):
            if field not in data:
                data[field] = np.nan
            raw[field] = (
                data.pivot(index="date", columns="instrument", values=field)
                .reindex(index=calendar, columns=instruments)
                .astype("float64")
            )
        qfq_open = (
            data.pivot(
                index="date",
                columns="instrument",
                values="qfq_open" if "qfq_open" in data else "open",
            )
            .reindex(index=calendar, columns=instruments)
            .astype("float64")
        )
        prev_close = None
        if "prev_close" in data:
            prev_close = (
                data.pivot(index="date", columns="instrument", values="prev_close")
                .reindex(index=calendar, columns=instruments)
                .astype("float64")
            )
        return cls(
            calendar=calendar,
            raw=raw,
            qfq_open=qfq_open,
            statuses=SecurityStatusStore(statuses),
            prev_close=prev_close,
        )

    @classmethod
    def from_path(
        cls,
        bars_path: str | Path,
        status_path: str | Path | None = None,
    ) -> MarketDataPortal:
        status_frame = read_table(status_path) if status_path else None
        return cls.from_frame(read_table(bars_path), status_frame)

    def next_trade_date(self, date: pd.Timestamp, offset: int = 1) -> pd.Timestamp | pd.NaT:
        date = pd.Timestamp(date).normalize()
        pos = int(self.calendar.searchsorted(date, side="left"))
        if pos >= len(self.calendar) or self.calendar[pos] != date:
            return pd.NaT
        target = pos + int(offset)
        if target < 0 or target >= len(self.calendar):
            return pd.NaT
        return pd.Timestamp(self.calendar[target]).normalize()

    def status(self, date: pd.Timestamp, instrument: str) -> SecurityStatus:
        return self.statuses.get(date, instrument)

    @staticmethod
    def _value(matrix: pd.DataFrame, date: pd.Timestamp, instrument: str) -> float:
        date = pd.Timestamp(date).normalize()
        instrument = normalize_instrument(instrument)
        if date not in matrix.index or instrument not in matrix.columns:
            return np.nan
        return float(matrix.at[date, instrument])

    def bar(self, date: pd.Timestamp, instrument: str) -> DailyBar:
        date = pd.Timestamp(date).normalize()
        instrument = normalize_instrument(instrument)
        previous = (
            self._value(self.prev_close, date, instrument)
            if self.prev_close is not None
            else np.nan
        )
        if not np.isfinite(previous):
            close = self.raw["close"]
            if instrument in close.columns:
                prior = pd.to_numeric(close.loc[close.index < date, instrument], errors="coerce")
                prior = prior.loc[np.isfinite(prior) & prior.gt(0)]
                if not prior.empty:
                    previous = float(prior.iloc[-1])
        return DailyBar(
            date=date,
            instrument=instrument,
            open=self._value(self.raw["open"], date, instrument),
            high=self._value(self.raw["high"], date, instrument),
            low=self._value(self.raw["low"], date, instrument),
            close=self._value(self.raw["close"], date, instrument),
            prev_close=previous,
            volume=self._value(self.raw["volume"], date, instrument),
            amount=self._value(self.raw["amount"], date, instrument),
            qfq_open=self._value(self.qfq_open, date, instrument),
        )

    def point_in_time_coverage(self, dates: Iterable[pd.Timestamp]) -> float:
        unique = pd.DatetimeIndex(pd.to_datetime(list(dates))).normalize().unique()
        if unique.empty:
            return np.nan
        return float(np.mean([date in self.statuses.covered_dates for date in unique]))

    def point_in_time_pair_coverage(self, pairs: Iterable[tuple[pd.Timestamp, str]]) -> float:
        return self.statuses.pair_coverage(pairs)
