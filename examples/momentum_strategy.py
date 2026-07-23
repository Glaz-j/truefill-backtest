from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def build_momentum_scores(
    bars: pd.DataFrame,
    start: str,
    end: str,
) -> pd.DataFrame:
    required = {"date", "instrument", "close"}
    missing = sorted(required - set(bars.columns))
    if missing:
        raise ValueError(f"bars are missing required columns: {missing}")
    frame = bars.loc[:, ["date", "instrument", "close"]].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise").dt.normalize()
    frame = frame.sort_values(["instrument", "date"])
    frame["score"] = frame.groupby("instrument", sort=False)["close"].pct_change(
        fill_method=None
    )
    mask = frame["date"].between(pd.Timestamp(start), pd.Timestamp(end))
    return (
        frame.loc[mask & frame["score"].notna(), ["date", "instrument", "score"]]
        .sort_values(["date", "instrument"])
        .reset_index(drop=True)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a simple one-day momentum score.")
    parser.add_argument("--bars", default="examples/data/bars.csv")
    parser.add_argument("--output", default="examples/data/momentum_scores.csv")
    parser.add_argument("--start", default="2025-01-02")
    parser.add_argument("--end", default="2025-01-06")
    args = parser.parse_args()

    scores = build_momentum_scores(pd.read_csv(args.bars), args.start, args.end)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output, index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
