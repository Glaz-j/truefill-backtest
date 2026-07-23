from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

from .config import load_config, scenario_config
from .engine import TrueFillEngine
from .io import json_safe, load_scores, sha256, write_json
from .market import MarketDataPortal
from .report import build_loss_waterfall, summarize_result


def _resolve_input(value: str, config_path: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = config_path.parent / path
    return path.resolve()


def _git_revision(root: Path) -> dict[str, Any]:
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=root,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
        return {"revision": revision, "dirty": dirty}
    except Exception:
        return {"revision": "", "dirty": None}


def run_from_config(
    config_path: str | Path,
    out_dir: str | Path,
    score_path: str | Path | None = None,
    scenario_names: set[str] | None = None,
) -> pd.DataFrame:
    config_path = Path(config_path).resolve()
    base = load_config(config_path)
    if score_path is not None:
        override_path = Path(score_path).expanduser().resolve()
        base = replace(base, signal=replace(base.signal, score_path=str(override_path)))
    resolved_score = (
        Path(base.signal.score_path).resolve()
        if Path(base.signal.score_path).is_absolute()
        else _resolve_input(base.signal.score_path, config_path)
    )
    bars_path = _resolve_input(base.data.bars_path, config_path)
    status_path = (
        _resolve_input(base.data.status_path, config_path)
        if str(base.data.status_path).strip()
        else None
    )
    scores = load_scores(resolved_score, base.signal.score_column)
    market = MarketDataPortal.from_path(bars_path, status_path)

    scenario_items = list(base.scenarios.items()) or [("truefill", {})]
    requested = scenario_names or set()
    if requested:
        missing = sorted(requested - {name for name, _ in scenario_items})
        if missing:
            raise ValueError(f"unknown scenarios: {missing}")
        scenario_items = [(name, override) for name, override in scenario_items if name in requested]

    output = Path(out_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    frames: dict[str, list[pd.DataFrame]] = {
        "daily": [],
        "orders": [],
        "positions": [],
        "selections": [],
        "candidate_scan": [],
        "monthly": [],
    }
    summaries: list[dict[str, Any]] = []
    audits: dict[str, Any] = {}
    for name, override in scenario_items:
        cfg = scenario_config(base, override)
        result = TrueFillEngine(cfg, market, scenario=name).run(scores)
        summary, monthly = summarize_result(result, cfg.account.initial_cash)
        summaries.append(summary)
        audits[name] = result.audit
        frames["daily"].append(result.daily)
        frames["orders"].append(result.orders)
        frames["positions"].append(result.positions)
        frames["selections"].append(result.selections)
        frames["candidate_scan"].append(result.candidate_scan)
        frames["monthly"].append(monthly)
        print(json.dumps(json_safe({"stage": "scenario_done", **summary})), flush=True)

    for name, parts in frames.items():
        nonempty = [part for part in parts if not part.empty]
        frame = pd.concat(nonempty, ignore_index=True) if nonempty else pd.DataFrame()
        frame.to_parquet(output / f"{name}.parquet", index=False)
        frame.to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig")
    summary_frame = pd.DataFrame(summaries)
    summary_frame.to_csv(output / "summary.csv", index=False, encoding="utf-8-sig")
    waterfall = build_loss_waterfall(summary_frame, [name for name, _ in scenario_items])
    waterfall.to_csv(output / "loss_waterfall.csv", index=False, encoding="utf-8-sig")
    manifest = {
        "system": "TrueFill",
        "version": base.version,
        "config_path": str(config_path),
        "config_sha256": sha256(config_path),
        "score_path": str(resolved_score),
        "score_sha256": sha256(resolved_score),
        "bars_path": str(bars_path),
        "bars_sha256": sha256(bars_path),
        "status_path": str(status_path) if status_path else "",
        "status_sha256": sha256(status_path) if status_path else "",
        "scenarios": [name for name, _ in scenario_items],
        "base_config": base.to_dict(),
        "scenario_audits": audits,
        "git": _git_revision(Path(__file__).resolve().parents[2]),
        "protocol": {
            "decision_clock": "signal on T, trade attempt at T+1 open",
            "target_freeze": "candidate filters and portfolio policy run before execution evidence",
            "replacement": "blocked or rejected orders remain cash; no hindsight replacement",
            "pricing": "raw prices determine cash and lots; qfq_open optionally preserves economic continuity",
            "settlement": "sells run before buys; settlement_days controls share sellability",
        },
    }
    write_json(output / "manifest.json", manifest)
    return summary_frame


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a fixed-target, execution-aware daily signal backtest."
    )
    parser.add_argument("--config", required=True, help="YAML configuration")
    parser.add_argument("--out-dir", required=True, help="Output directory")
    parser.add_argument("--score-path", default="", help="Optional score-file override")
    parser.add_argument("--scenarios", default="", help="Optional comma-separated scenario subset")
    args = parser.parse_args()
    scenarios = {value.strip() for value in args.scenarios.split(",") if value.strip()}
    run_from_config(
        args.config,
        args.out_dir,
        score_path=args.score_path or None,
        scenario_names=scenarios,
    )


if __name__ == "__main__":
    main()
