# TrueFill Backtest

TrueFill 是一个面向日频选股算法的固定目标、可执行回测引擎。

普通因子回测通常在信号日 `T` 对股票排序，然后直接使用入选股票的未来
收益。TrueFill 会先冻结目标列表，再于 `T+1` 开盘尝试交易；若订单因涨跌
停、停牌、流动性、现金或整手限制而失败，资金保持为现金，不会在观察执行
结果后用下一名股票替补。

## 核心目的

TrueFill 将同一个算法拆成三层结果：

1. 理想目标收益；
2. 加入可交易约束后的零成本收益；
3. 加入滑点和费用后的真实账户收益。

这样可以回答的不只是“模型收益是多少”，还包括“收益具体损失在哪里”。

## 核心约束

- `T` 日形成的分数只能在 `T+1` 开盘交易；
- 选股和组合过滤必须发生在观察执行结果之前；
- 失败订单保持现金，不进行事后替补；
- 先卖后买，可使用当日卖出所得资金；
- 未复权价格决定现金、股数和整手；
- 可选复权开盘价用于保持公司行动前后的经济价值连续；
- 保存候选扫描、目标列表、订单、持仓、费用和账户对账记录；
- 现金、整手、目标数量和时点状态覆盖不满足要求时直接失败。

首个内置市场实现面向中国A股，支持T+1股份可卖、不同板块涨跌停、一字
板、开板流动性代理、佣金、过户费和卖出印花税。

## 快速开始

```powershell
git clone git@github.com:Glaz-j/truefill-backtest.git
cd truefill-backtest
python -m pip install -e ".[dev]"
truefill `
  --config configs/example_momentum.yaml `
  --out-dir outputs/example_momentum
```

示例使用普通的截面动量分数，其中故意包含一只无法买入的最高分股票，用于
展示理想收益与可执行收益的差异。

分数可以直接从日线收盘价重新生成：

```powershell
python examples/momentum_strategy.py
```

## Python 接口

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
```

核心引擎不依赖 Qlib。默认读取标准 DataFrame、CSV 或 Parquet。其他研究
框架只需把行情和算法分数转换为数据契约中的长表即可。

## 输入格式

算法分数至少包含：

| 字段 | 含义 |
| --- | --- |
| `date` | 信号日 `T` |
| `instrument` | 证券代码 |
| `score` | 分数越大，排序越靠前 |

行情至少包含 `date`、`instrument`、`open`、`high`、`low`、`close` 和
`amount`。`qfq_open` 与 `prev_close` 为可选字段。时点证券状态可以提供
`name`、`is_st` 与 `is_star_st_or_delisting`。

详细定义见 [数据契约](docs/data-contract.md)。

## 当前边界

TrueFill 是日线级执行代理，不是逐笔撮合系统。完整日OHLC与成交额只用于
判断已经冻结的开盘订单是否可能成交，不能反过来改变选股目标。

当前版本面向多头、开盘交易、等资金槽位和A股日频策略。它暂未覆盖日内
订单、期货、融券、借券成本或完整交易所队列。项目会明确记录这些边界，
而不是把它们隐藏在理想化回测中。

## 开发

```powershell
python -m pip install -e ".[dev]"
python -m ruff check .
python -m pytest
```

项目采用 MIT 许可，仅用于研究与工程，不构成投资建议。
