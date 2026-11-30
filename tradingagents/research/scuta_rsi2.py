"""Reproduce SCUTA's daily SPY RSI(2) study with next-open execution."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, time, timedelta
from itertools import pairwise
from pathlib import Path
from statistics import fmean, stdev
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

FIRST = date(1993, 1, 29)
DEVELOPMENT_END = date(2009, 12, 31)
STUDY_END = date(2026, 10, 14)
SNAPSHOT_END = date(2026, 11, 27)
EXPECTED_SESSIONS = 8516
NEW_YORK = ZoneInfo("America/New_York")
INITIAL_CASH = 10_000.0
TRADING_DAYS = 252
COSTS_BPS = (0, 3, 6, 10, 20)
WINDOWS = {
    "study_full": (FIRST, STUDY_END),
    "development": (FIRST, DEVELOPMENT_END),
    "study_holdout": (DEVELOPMENT_END + timedelta(days=1), STUDY_END),
    "holdout_2020_onward": (date(2020, 1, 1), STUDY_END),
    "after_study": (STUDY_END + timedelta(days=1), SNAPSHOT_END),
}


@dataclass(frozen=True)
class Bar:
    day: date
    open: float
    close: float


@dataclass(frozen=True)
class Signal:
    enter_long: bool = False
    exit_long: bool = False


@dataclass(frozen=True)
class Trade:
    entry_day: str
    exit_day: str
    entry_open: float
    exit_open: float
    sessions_held: int
    net_return: float


@dataclass
class Simulation:
    equity: list[float]
    trades: list[Trade]
    invested_sessions: int
    open_entry_day: str | None


def yahoo_url() -> str:
    # An exclusive upper bound at midnight UTC includes the full last exchange session.
    beginning = int(datetime.combine(FIRST, time.min, UTC).timestamp())
    end = int(datetime.combine(SNAPSHOT_END + timedelta(days=1), time.min, UTC).timestamp())
    return (
        "https://query1.finance.yahoo.com/v8/finance/chart/SPY"
        f"?period1={beginning}&period2={end}&interval=1d"
    )


def parse_yahoo(payload: bytes) -> list[Bar]:
    """Use adjusted closes and apply the same split/dividend factor to the opens."""
    try:
        chart = json.loads(payload)["chart"]
        if chart["error"] is not None:
            raise ValueError(f"Yahoo Finance returned {chart['error']}")
        result = chart["result"][0]
        if result["meta"]["symbol"] != "SPY" or result["meta"]["dataGranularity"] != "1d":
            raise ValueError("Expected daily SPY data")
        indicators = result["indicators"]
        quote = indicators["quote"][0]
        adjusted = indicators["adjclose"][0]["adjclose"]
        bars = []
        for stamp, raw_open, raw_close, adj_close in zip(
            result["timestamp"], quote["open"], quote["close"], adjusted, strict=True
        ):
            day = datetime.fromtimestamp(stamp, NEW_YORK).date()
            if not FIRST <= day <= SNAPSHOT_END:
                continue
            if any(
                price is None or not math.isfinite(price) or price <= 0
                for price in (raw_open, raw_close, adj_close)
            ):
                raise ValueError(f"Invalid price on {day}")
            bars.append(Bar(day, raw_open * (adj_close / raw_close), adj_close))
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("Yahoo response is missing the daily SPY adjusted price series") from exc
    if len(bars) != EXPECTED_SESSIONS or bars[0].day != FIRST or bars[-1].day != SNAPSHOT_END:
        raise ValueError(f"Expected {EXPECTED_SESSIONS} daily bars from {FIRST} to {SNAPSHOT_END}")
    if any(current.day <= previous.day for previous, current in pairwise(bars)):
        raise ValueError("SPY dates must be unique and chronological")
    return bars


def signals_from_closes(closes: Sequence[float]) -> list[Signal]:
    """Wilder RSI(2), initialized with the mean of the first two price changes."""
    signals = []
    average_gain = average_loss = 0.0
    for index, close in enumerate(closes):
        if index:
            delta = close - closes[index - 1]
            gain, loss = max(delta, 0.0), max(-delta, 0.0)
            if index == 1:
                average_gain, average_loss = gain, loss
            else:
                average_gain = (average_gain + gain) / 2
                average_loss = (average_loss + loss) / 2
        total = average_gain + average_loss
        rsi = 100 * average_gain / total if total else 50.0
        enter = index >= 199 and close > fmean(closes[index - 199 : index + 1]) and rsi < 10
        exit_long = index >= 4 and close > fmean(closes[index - 4 : index + 1])
        signals.append(Signal(enter, exit_long))
    return signals


def simulate(
    bars: Sequence[Bar],
    signals: Sequence[Signal],
    cost_bps: int,
    previous_signal: Signal = Signal(),
) -> Simulation:
    """Start in cash, process yesterday's signal at today's open, then mark at today's close."""
    cash = INITIAL_CASH
    shares = 0.0
    entry_index = None
    entry_cash = 0.0
    invested_sessions = 0
    equity = []
    trades = []
    cost = cost_bps / 10_000
    for index, (bar, signal) in enumerate(zip(bars, signals, strict=True)):
        if entry_index is None and previous_signal.enter_long:
            entry_index, entry_cash = index, cash
            shares = cash / (bar.open * (1 + cost))
            cash = 0.0
        elif entry_index is not None and previous_signal.exit_long:
            cash = shares * bar.open * (1 - cost)
            entry = bars[entry_index]
            trades.append(
                Trade(
                    entry.day.isoformat(),
                    bar.day.isoformat(),
                    entry.open,
                    bar.open,
                    index - entry_index,
                    cash / entry_cash - 1,
                )
            )
            entry_index, shares = None, 0.0
        invested_sessions += entry_index is not None
        equity.append(cash + shares * bar.close)
        previous_signal = signal
    open_entry_day = bars[entry_index].day.isoformat() if entry_index is not None else None
    return Simulation(equity, trades, invested_sessions, open_entry_day)


def daily_returns(equity: Sequence[float]) -> list[float]:
    return [current / previous - 1 for previous, current in pairwise([INITIAL_CASH, *equity])]


def max_drawdown(equity: Sequence[float]) -> float:
    peak = INITIAL_CASH
    drawdown = 0.0
    for value in equity:
        peak = max(peak, value)
        drawdown = min(drawdown, value / peak - 1)
    return drawdown


def equity_metrics(equity: Sequence[float], bars: Sequence[Bar]) -> dict:
    returns = daily_returns(equity)
    std = stdev(returns) if len(returns) > 1 else 0.0
    years = (bars[-1].day - bars[0].day).days / 365.2425
    gross = equity[-1] / INITIAL_CASH
    return {
        "ending_equity": equity[-1],
        "total_return": gross - 1,
        "cagr": gross ** (1 / years) - 1 if years else None,
        "daily_sharpe_rf0": fmean(returns) / std * math.sqrt(TRADING_DAYS) if std else None,
        "daily_close_max_drawdown": max_drawdown(equity),
    }


def trade_metrics(simulation: Simulation) -> dict:
    returns = [trade.net_return for trade in simulation.trades]
    winners = [value for value in returns if value > 0]
    losses = [value for value in returns if value < 0]
    realized_equity = []
    cash = INITIAL_CASH
    for net_return in returns:
        cash *= 1 + net_return
        realized_equity.append(cash)
    return {
        "closed_trades": len(returns),
        "win_rate": len(winners) / len(returns) if returns else None,
        "profit_factor": sum(winners) / -sum(losses) if losses else None,
        "mean_trade_return": fmean(returns) if returns else None,
        "worst_trade_return": min(returns) if returns else None,
        "mean_sessions_held": (
            fmean(trade.sessions_held for trade in simulation.trades) if returns else None
        ),
        "realized_only_max_drawdown": max_drawdown(realized_equity),
        "exposure": simulation.invested_sessions / len(simulation.equity),
        "open_entry_day": simulation.open_entry_day,
    }


def bootstrap_annualized_excess(excess: Sequence[float]) -> list[float]:
    """Sample paired daily excess returns in circular 20-session blocks."""
    rng = random.Random(20261130)
    block_size = 20
    blocks, remainder = divmod(len(excess), block_size)
    wrapped = [*excess, *excess[:block_size]]
    sums = [sum(wrapped[start : start + block_size]) for start in range(len(excess))]
    partial_sums = [sum(wrapped[start : start + remainder]) for start in range(len(excess))]
    draws = []
    for _ in range(5000):
        value = sum(sums[rng.randrange(len(excess))] for _ in range(blocks))
        value += partial_sums[rng.randrange(len(excess))]
        draws.append(value / len(excess) * TRADING_DAYS)
    draws.sort()
    return [draws[125], draws[4874]]


def run_study(bars: Sequence[Bar], include_trades: bool) -> dict:
    signals = signals_from_closes([bar.close for bar in bars])
    results = {}
    for name, (start, end) in WINDOWS.items():
        first = bisect_left(bars, start, key=lambda bar: bar.day)
        last = bisect_right(bars, end, lo=first, key=lambda bar: bar.day)
        window = bars[first:last]
        window_signals = signals[first:last]
        previous_signal = signals[first - 1] if first else Signal()
        buy_hold = [INITIAL_CASH * bar.close / window[0].close for bar in window]
        benchmark_returns = daily_returns(buy_hold)
        scenarios = {}
        for cost in COSTS_BPS:
            simulation = simulate(window, window_signals, cost, previous_signal)
            trades = trade_metrics(simulation)
            scenario = {**equity_metrics(simulation.equity, window), **trades}
            if include_trades:
                scenario["trades"] = [asdict(trade) for trade in simulation.trades]
            if name == "study_holdout" and cost in (3, 6):
                exposure = trades["exposure"]
                excess = [
                    strategy_return - exposure * spy_return
                    for strategy_return, spy_return in zip(
                        daily_returns(simulation.equity), benchmark_returns, strict=True
                    )
                ]
                scenario["exposure_matched_annualized_excess"] = fmean(excess) * TRADING_DAYS
                scenario["exposure_matched_excess_ci95"] = bootstrap_annualized_excess(excess)
            scenarios[str(cost)] = scenario
        results[name] = {
            "first_session": window[0].day.isoformat(),
            "last_session": window[-1].day.isoformat(),
            "sessions": len(window),
            "buy_and_hold": equity_metrics(buy_hold, window),
            "cost_bps_per_side": scenarios,
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yahoo-json", type=Path, help="Use a previously downloaded chart snapshot")
    parser.add_argument("--out", type=Path, help="Write JSON results to a file instead of stdout")
    parser.add_argument("--include-trades", action="store_true", help="Include all closed trades")
    args = parser.parse_args()
    url = yahoo_url()
    try:
        if args.yahoo_json:
            payload = args.yahoo_json.read_bytes()
        else:
            request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urlopen(request, timeout=25) as response:
                payload = response.read()
        bars = parse_yahoo(payload)
        result = {
            "source": url,
            "snapshot_sha256": hashlib.sha256(payload).hexdigest(),
            "initial_cash_usd": INITIAL_CASH,
            "windows": run_study(bars, args.include_trades),
        }
        output = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.out:
            args.out.write_text(output, encoding="utf-8")
        else:
            print(output, end="")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"SCUTA RSI(2) backtest failed: {exc}\n")


if __name__ == "__main__":
    main()
