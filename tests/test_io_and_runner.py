from pathlib import Path

import pandas as pd
import pytest

from truefill.io import load_scores
from truefill.market import MarketDataPortal
from truefill.runner import run_from_config

ROOT = Path(__file__).resolve().parents[1]


def test_long_score_loader_builds_expected_multiindex():
    scores = load_scores(ROOT / "examples/data/momentum_scores.csv")
    assert scores.index.names == ["datetime", "instrument"]
    assert scores.loc[(pd.Timestamp("2025-01-02"), "SH600001")] == pytest.approx(
        0.05263158
    )


def test_market_portal_rejects_duplicate_bar_keys():
    bars = pd.read_csv(ROOT / "examples/data/bars.csv")
    duplicate = pd.concat([bars, bars.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        MarketDataPortal.from_frame(duplicate)


def test_example_config_runs_all_three_layers(tmp_path):
    summary = run_from_config(
        ROOT / "configs/example_momentum.yaml",
        tmp_path,
    )
    assert summary["scenario"].tolist() == [
        "ideal_account",
        "tradable_zero_cost",
        "full_cost",
    ]
    assert summary["invariants_passed"].all()
    orders = pd.read_parquet(tmp_path / "orders.parquet")
    blocked = orders.loc[
        orders["scenario"].eq("full_cost")
        & orders["reason"].eq("one_word_limit_up")
    ]
    assert len(blocked) == 1
    assert (tmp_path / "manifest.json").exists()
