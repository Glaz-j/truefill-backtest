# TrueFill Backtest

[![CI](https://github.com/Glaz-j/truefill-backtest/actions/workflows/ci.yml/badge.svg)](https://github.com/Glaz-j/truefill-backtest/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)

**TrueFill turns daily model scores into a fixed-target, execution-aware
portfolio backtest.**

Most factor backtests rank securities on signal date `T`, assume the selected
names can be bought, and apply their future returns. TrueFill freezes the
target list before observing execution, attempts trades at the `T+1` open, and
keeps blocked or rejected orders as cash. It records where ideal returns are
lost instead of silently replacing untradeable targets.

[中文说明](README.zh-CN.md)

## Why TrueFill

An algorithm may rank a future winner correctly while the order is impossible
to fill. This is common around suspensions, price-limit boards, thin liquidity,
round-lot constraints, and finite cash. A realistic result needs to separate:

1. the signal's ideal target return;
2. the return left after tradability constraints;
3. the account return after slippage and fees.

TrueFill runs these layers with the same frozen target list and produces an
auditable loss waterfall.

## Guarantees

- A score formed on `T` can trade only at the `T+1` open.
- Candidate and portfolio filters run before execution evidence is observed.
- Blocked or rejected orders remain cash; no hindsight replacement is used.
- Sells run before buys, and available proceeds may fund same-day buys.
- Raw prices determine cash, shares, and round lots.
- Optional adjusted open prices preserve economic value across corporate
  actions.
- Every candidate scan, target list, order, position, fee, and reconciliation
  is persisted.
- Accounting, lot-size, target-count, and point-in-time coverage invariants
  fail closed.

The first built-in market profile models China A-share daily-open execution:
T+1 share settlement, board-specific price limits, one-word limit boards,
opened-limit liquidity proxies, commissions, transfer fees, and sell-side
stamp duty.

## Quick Start

```bash
git clone git@github.com:Glaz-j/truefill-backtest.git
cd truefill-backtest
python -m pip install -e ".[dev]"
truefill \
  --config configs/example_momentum.yaml \
  --out-dir outputs/example_momentum
```

The bundled example uses ordinary cross-sectional momentum scores. It includes
an intentionally unfillable top-ranked stock to demonstrate the difference
between ideal and executable results.

Regenerate the scores from daily closes:

```bash
python examples/momentum_strategy.py
```

Key outputs:

```text
outputs/example_momentum/
├── summary.csv
├── loss_waterfall.csv
├── daily.parquet
├── orders.parquet
├── positions.parquet
├── selections.parquet
├── candidate_scan.parquet
└── manifest.json
```

## Python API

```python
import pandas as pd

from truefill import MarketDataPortal, TrueFillEngine, load_config
from truefill.io import load_scores

bars = pd.read_csv("examples/data/bars.csv")
status = pd.read_csv("examples/data/status.csv")
scores = load_scores("examples/data/momentum_scores.csv")

market = MarketDataPortal.from_frame(bars, status)
config = load_config("configs/example_momentum.yaml")
result = TrueFillEngine(config, market).run(scores)

print(result.daily[["trade_date", "after_trade_equity", "net_ret"]])
print(result.orders[["instrument", "side", "status", "reason"]])
```

`execution_model` and `fee_model` may be injected into `TrueFillEngine` for
other markets or broker rules.

## Input Contract

Scores are a CSV/Parquet table with:

| Column | Meaning |
| --- | --- |
| `date` | signal date `T` |
| `instrument` | security identifier |
| `score` | larger values rank first |

Bars are a long CSV/Parquet table with:

| Column | Required | Meaning |
| --- | --- | --- |
| `date`, `instrument` | yes | unique market row key |
| `open`, `high`, `low`, `close` | yes | unadjusted daily prices |
| `amount` | yes | daily traded notional |
| `volume` | no | daily volume |
| `qfq_open` | no | adjusted open used for economic marking |
| `prev_close` | no | explicit previous close; otherwise inferred |

Point-in-time status is optional. It accepts `date`, `instrument`, `name`,
`is_st`, and `is_star_st_or_delisting`. When
`require_point_in_time_status: true`, missing coverage causes the run to fail.
See [the complete data contract](docs/data-contract.md).

## Selection Policies

TrueFill supports:

- fixed TopK selection;
- incumbent rank buffers;
- periodic rebalancing;
- optional retained-position resizing;
- reserve cash by amount or ratio;
- static point-in-time eligibility filters.

Selection policy is distinct from execution policy. A stock blocked after the
target list is frozen is not replaced by a lower-ranked candidate.

## Scope

TrueFill is a daily-bar execution proxy for signal research. Full-day OHLC and
amount may resolve whether a frozen open order was plausibly fillable, but
they never influence target selection. This is stricter than ideal TopK
arithmetic and still less detailed than tick-level queue simulation.

The current release is long-only, open-auction, equal-slot, and A-share-first.
It does not yet model intraday orders, futures, short selling, borrow, or a
full exchange order book. Those boundaries are explicit rather than hidden.

## Development

```bash
python -m pip install -e ".[dev]"
python -m ruff check .
python -m pytest
```

Read [the architecture](docs/architecture.md) before extending execution or
settlement behavior.

## License

MIT. This software is for research and engineering use and is not investment
advice.
