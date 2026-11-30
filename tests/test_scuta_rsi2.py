from datetime import date, timedelta

import pytest

from tradingagents.research.scuta_rsi2 import (
    INITIAL_CASH,
    Bar,
    Signal,
    max_drawdown,
    signals_from_closes,
    simulate,
    trade_metrics,
)


def test_close_signals_fill_at_next_open_and_pay_both_sides():
    bars = [
        Bar(date(2026, 1, 2), 90, 100),
        Bar(date(2026, 1, 5), 110, 80),
        Bar(date(2026, 1, 6), 120, 170),
    ]
    signals = [Signal(enter_long=True), Signal(exit_long=True), Signal()]
    run = simulate(bars, signals, 3)

    shares = INITIAL_CASH / (110 * 1.0003)
    assert run.equity == pytest.approx([INITIAL_CASH, shares * 80, shares * 120 * 0.9997])
    assert run.invested_sessions == 1
    (trade,) = run.trades
    assert (trade.entry_day, trade.exit_day, trade.sessions_held) == ("2026-01-05", "2026-01-06", 1)
    assert trade.net_return == pytest.approx((120 / 110) * (0.9997 / 1.0003) - 1)
    assert max_drawdown(run.equity) < -0.27
    assert trade_metrics(run)["realized_only_max_drawdown"] == 0.0


def test_window_can_fill_a_known_prior_close_signal_and_marks_open_trade():
    first = date(2026, 1, 5)
    bars = [Bar(first, 100, 90), Bar(first + timedelta(days=1), 110, 120)]
    run = simulate(bars, [Signal(), Signal(exit_long=True)], 3, Signal(enter_long=True))

    assert run.trades == []
    assert run.open_entry_day == "2026-01-05"
    assert run.invested_sessions == 2
    assert run.equity == pytest.approx([INITIAL_CASH * 0.9 / 1.0003, INITIAL_CASH * 1.2 / 1.0003])


def test_wilder_memory_requires_a_fourth_down_close_in_this_uptrend():
    rising = list(range(100, 300))
    closes = [*rising, 298, 297, 296, 295, 303]
    signals = signals_from_closes(closes)

    assert all(not signal.enter_long for signal in signals[:203])
    assert signals[203] == Signal(enter_long=True)
    assert signals[204] == Signal(exit_long=True)
    assert signals_from_closes(closes[:-1]) == signals[:-1]
    assert signals_from_closes([100.0] * 200)[-1] == Signal()
