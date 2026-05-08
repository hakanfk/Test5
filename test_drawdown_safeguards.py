"""
Comprehensive drawdown-safeguards test suite.

Verifies every code path that's supposed to limit losses, from
strategy-level inertia all the way through the risk manager's
shutdown + the live engine's flatten.  Pure logic — no network, no broker.

Run from the from_scratch/ directory:
    python test_drawdown_safeguards.py

Sections:
    A. Strategy-level safeguards (is_halted, inertia, vol targeting)
    B. Risk manager safeguards (DD, daily loss, size cap, slippage, scaling)
    C. Engine integration (flatten-on-shutdown via mock broker)
"""

import asyncio
import logging

import pandas as pd

# Silence the CRITICAL shutdown banners — they're correct behavior, just noisy.
logging.basicConfig(level=logging.ERROR)

from core.alpha_base import AlphaStrategy
from risk.risk_manager import RiskManager, RiskLevel


# ============================================================
# Helpers
# ============================================================

class _DummyStrategy(AlphaStrategy):
    """Concrete AlphaStrategy that does nothing — for unit-testing the base class."""

    def compute_forecasts(self, date, eligibles):
        return {}

    def pre_compute(self, date_range):
        pass


def _make_synthetic_df(active_pattern):
    """One-instrument wide DataFrame with a custom active-flag pattern."""
    n = len(active_pattern)
    dates = pd.date_range('2024-01-01', periods=n, freq='D')
    return pd.DataFrame({
        'BTC open':      100.0,
        'BTC high':      100.0,
        'BTC low':       100.0,
        'BTC close':     100.0,
        'BTC volume':    [1.0 if a else 0.0 for a in active_pattern],
        'BTC active':    active_pattern,
        'BTC % ret':     0.0,
        'BTC log_ret':   0.0,
        'BTC % ret vol': 0.01,
    }, index=dates)


def _make_dummy_strategy(active_pattern, **kwargs):
    df = _make_synthetic_df(active_pattern)
    return _DummyStrategy(
        instruments=['BTC'],
        historical_df=df,
        simulation_start='2024-01-01',
        vol_target=0.20,
        **kwargs,
    )


# ============================================================
# A. Strategy-level safeguards
# ============================================================

def test_A1_is_halted_inactive_recent():
    """is_halted returns True when any of the last `lookback` bars is inactive."""
    s = _make_dummy_strategy([True, True, False, True, True])
    df = s.historical_df
    # Truthy check (pandas/numpy bools aren't Python `is True`).
    assert bool(s.is_halted('BTC', df.index[2], lookback=1))
    assert not bool(s.is_halted('BTC', df.index[3], lookback=1))
    # Lookback 3 at bar 3 includes bars 1, 2, 3 — bar 2 was inactive → halted.
    assert bool(s.is_halted('BTC', df.index[3], lookback=3))
    print("PASS  A1: is_halted catches inactive bars in lookback window")


def test_A2_inertia_deadband_keeps_current():
    s = _make_dummy_strategy([True] * 3,
                              portfolio_config={'position_inertia': 0.10})
    # |1.05 - 1.0| / |1.05| ≈ 4.8% < 10% → keep current.
    assert s.apply_position_inertia(1.0, 1.05) == 1.0
    print("PASS  A2: inertia keeps current when change below threshold")


def test_A3_inertia_snaps_to_target_above_threshold():
    s = _make_dummy_strategy([True] * 3,
                              portfolio_config={'position_inertia': 0.10})
    # |1.20 - 1.0| / |1.20| ≈ 17% > 10% → snap to target.
    assert s.apply_position_inertia(1.0, 1.20) == 1.20
    print("PASS  A3: inertia snaps to target when change above threshold")


def test_A4_inertia_zero_target_always_exits():
    s = _make_dummy_strategy([True] * 3,
                              portfolio_config={'position_inertia': 0.99})
    # target=0 short-circuits — exits regardless of inertia.
    assert s.apply_position_inertia(5.0, 0) == 0
    print("PASS  A4: target=0 always exits (no inertia retention)")


def test_A5_strat_scalar_levers_down_when_vol_high():
    s = _make_dummy_strategy([True] * 3)
    # Realized variance 0.04 → ann vol = sqrt(0.04 * 365) ≈ 3.82, way above target 0.20.
    scalar = s.get_strat_scalar(target_vol=0.20, ewmas=[0.04], ewstrats=[1.0])
    assert scalar < 1.0, f"expected scalar < 1, got {scalar}"
    print(f"PASS  A5: strat_scalar shrinks when realized vol > target ({scalar:.4f})")


def test_A6_strat_scalar_levers_up_when_vol_low():
    s = _make_dummy_strategy([True] * 3)
    # Realized variance 0.0001 → ann vol ≈ 0.19, just under target 0.20.
    scalar = s.get_strat_scalar(target_vol=0.20, ewmas=[0.0001], ewstrats=[1.0])
    assert scalar > 1.0, f"expected scalar > 1, got {scalar}"
    print(f"PASS  A6: strat_scalar grows when realized vol < target ({scalar:.4f})")


# ============================================================
# B. Risk manager safeguards
# ============================================================

def test_B1_max_drawdown_shutdown():
    rm = RiskManager({'max_drawdown': 0.10, 'daily_loss_limit': 0.99})
    rm.update_equity(10000)
    rm.update_equity(9000)  # 10% DD → SHUTDOWN
    assert rm.is_shutdown
    assert rm.risk_level == RiskLevel.SHUTDOWN
    print("PASS  B1: max_drawdown breach → SHUTDOWN")


def test_B2_daily_loss_limit_shutdown():
    """daily_start_equity is wired manually — auto-reset only fires on a new day."""
    rm = RiskManager({'max_drawdown': 0.99, 'daily_loss_limit': 0.05})
    rm.update_equity(10000)
    rm.daily_start_equity = 10000.0  # force the anchor
    rm.update_equity(9400)  # 6% intra-day loss > 5% limit
    assert rm.is_shutdown, f"got level={rm.risk_level}"
    print("PASS  B2: daily_loss_limit breach → SHUTDOWN")


def test_B3_position_size_cap_scales():
    rm = RiskManager({'max_drawdown': 0.99, 'position_size_limit': 0.10})
    rm.update_equity(10000)
    _, _, modified = rm.evaluate_signal(
        signal={'BTC': 5000.0},   # 50% of equity at price 1
        current_positions={},
        market_data={'BTC': {'price': 1.0}},
    )
    # Should be scaled to ≤ 10% of equity = $1000.
    assert abs(modified['BTC'] - 1000.0) < 0.5, f"got {modified['BTC']}"
    print("PASS  B3: position_size_limit caps over-sized signals")


def test_B4_slippage_zeroes_instrument():
    rm = RiskManager({'max_drawdown': 0.99, 'max_slippage_bps': 25})
    rm.update_equity(10000)
    approved, _, _ = rm.evaluate_signal(
        signal={'BTC': 0.1},
        current_positions={},
        market_data={'BTC': {'bid': 40000, 'ask': 40400, 'price': 40200}},
    )
    # 100 bps spread > 25 bps cap → BTC zeroed → empty signal → reject.
    assert approved is False
    print("PASS  B4: slippage > limit zeroes the instrument")


def test_B5_warning_scales_signals():
    rm = RiskManager({'max_drawdown': 0.20})
    rm.update_equity(10000)
    rm.update_equity(8800)   # 12% DD → WARNING (60-80% of limit)
    assert rm.risk_level == RiskLevel.WARNING
    _, _, modified = rm.evaluate_signal(signal={'BTC': 1.0}, current_positions={})
    assert abs(modified['BTC'] - 0.75) < 1e-9
    print("PASS  B5: WARNING level scales signal × 0.75")


def test_B6_critical_scales_signals():
    rm = RiskManager({'max_drawdown': 0.20})
    rm.update_equity(10000)
    rm.update_equity(8300)   # 17% DD → CRITICAL (80-100% of limit)
    assert rm.risk_level == RiskLevel.CRITICAL
    _, _, modified = rm.evaluate_signal(signal={'BTC': 1.0}, current_positions={})
    assert abs(modified['BTC'] - 0.5) < 1e-9
    print("PASS  B6: CRITICAL level scales signal × 0.50")


def test_B7_shutdown_rejects_all_signals():
    rm = RiskManager({'max_drawdown': 0.10})
    rm.update_equity(10000)
    rm.update_equity(8500)   # 15% DD → SHUTDOWN
    approved, reason, modified = rm.evaluate_signal(
        signal={'BTC': 0.5, 'ETH': -0.3},
        current_positions={},
    )
    assert approved is False
    assert modified is None
    assert 'shutdown' in reason.lower()
    print("PASS  B7: SHUTDOWN rejects all signals")


def test_B8_can_trade_and_reset():
    rm = RiskManager({'max_drawdown': 0.10})
    rm.update_equity(10000)
    assert rm.can_trade()
    rm.update_equity(8500)
    assert not rm.can_trade()
    rm.reset_shutdown()
    assert rm.can_trade()
    assert rm.risk_level == RiskLevel.CAUTION
    print("PASS  B8: can_trade flips on shutdown; reset_shutdown clears it")


# ============================================================
# C. Engine integration (mocked broker)
# ============================================================

class _MockBroker:
    """Mocks just enough of Hyperliquid for engine-flow tests."""

    def __init__(self):
        self.placed_orders = []
        self.positions = {}

    async def place_order(self, symbol, size, order_type='market', price=None):
        self.placed_orders.append({
            'symbol': symbol, 'size': size, 'order_type': order_type,
        })
        self.positions[symbol] = self.positions.get(symbol, 0) + size
        return {'status': 'filled', 'symbol': symbol, 'size': size}


def _make_test_engine():
    from live_trading import LiveTradingEngine
    config = {
        'broker': {},
        'trading': {
            'instruments': ['BTC', 'ETH'],
            'bar_granularity': '1d',
            'vol_target': 0.20,
        },
        'strategies': {},
        'risk_management': {'max_drawdown': 0.10},
        'backtesting': {'initial_capital': 10000},
    }
    engine = LiveTradingEngine(config)
    engine.broker = _MockBroker()
    return engine


async def _flatten_emits_closing_orders():
    engine = _make_test_engine()
    engine.positions = {'BTC': 0.5, 'ETH': -2.0}
    await engine._flatten_all_positions()

    placed = {o['symbol']: o['size'] for o in engine.broker.placed_orders}
    assert placed == {'BTC': -0.5, 'ETH': 2.0}, f"got {placed}"
    print("PASS  C1: _flatten_all_positions emits opposite-sign closing orders")


async def _flatten_skips_zero_positions():
    engine = _make_test_engine()
    engine.positions = {'BTC': 0.0, 'ETH': 1.0}
    await engine._flatten_all_positions()
    placed_syms = {o['symbol'] for o in engine.broker.placed_orders}
    assert placed_syms == {'ETH'}, f"got {placed_syms}"
    print("PASS  C2: flatten skips zero-size positions")


def test_C1_engine_flatten_emits_closing_orders():
    asyncio.run(_flatten_emits_closing_orders())


def test_C2_engine_flatten_skips_zero_positions():
    asyncio.run(_flatten_skips_zero_positions())


# ============================================================
# Runner
# ============================================================

def main():
    print("--- A. Strategy-level safeguards ---")
    test_A1_is_halted_inactive_recent()
    test_A2_inertia_deadband_keeps_current()
    test_A3_inertia_snaps_to_target_above_threshold()
    test_A4_inertia_zero_target_always_exits()
    test_A5_strat_scalar_levers_down_when_vol_high()
    test_A6_strat_scalar_levers_up_when_vol_low()

    print("\n--- B. Risk manager safeguards ---")
    test_B1_max_drawdown_shutdown()
    test_B2_daily_loss_limit_shutdown()
    test_B3_position_size_cap_scales()
    test_B4_slippage_zeroes_instrument()
    test_B5_warning_scales_signals()
    test_B6_critical_scales_signals()
    test_B7_shutdown_rejects_all_signals()
    test_B8_can_trade_and_reset()

    print("\n--- C. Engine integration ---")
    test_C1_engine_flatten_emits_closing_orders()
    test_C2_engine_flatten_skips_zero_positions()

    print("\nAll drawdown-safeguard tests PASSED")


if __name__ == "__main__":
    main()
