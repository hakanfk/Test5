"""
Unit-style smoke test for RiskManager.  Runs in milliseconds, no network.

Exercises every level transition and every evaluate_signal branch to
confirm the class behaves as designed.  If this passes, the risk
manager itself is correct — any live-mode failure is wiring (live_trading.py
calls), not the manager itself.

Run from the from_scratch/ directory:
    python test_risk_manager.py
"""

import logging

# Silence the chatty "EMERGENCY SHUTDOWN" banners during the test —
# they're correct behavior but make output noisy.
logging.basicConfig(level=logging.ERROR)

from risk.risk_manager import RiskManager, RiskLevel


def test_level_transitions():
    """Equity falling progressively walks the risk_level up the ladder."""
    rm = RiskManager({
        'max_drawdown': 0.20,
        'daily_loss_limit': 0.05,
        'position_size_limit': 0.20,
        'max_slippage_bps': 50,
    })

    # NORMAL — peak set, no drawdown.
    rm.update_equity(10000)
    assert rm.risk_level == RiskLevel.NORMAL, f"got {rm.risk_level}"

    # CAUTION (~9% DD, 40-60% of 20% limit).
    rm.update_equity(9100)
    assert rm.risk_level == RiskLevel.CAUTION, f"got {rm.risk_level}"

    # WARNING (~13% DD, 60-80% of limit).
    rm.update_equity(8700)
    assert rm.risk_level == RiskLevel.WARNING, f"got {rm.risk_level}"

    # CRITICAL (~17% DD, 80-100% of limit).
    rm.update_equity(8300)
    assert rm.risk_level == RiskLevel.CRITICAL, f"got {rm.risk_level}"

    # SHUTDOWN (≥ 20% DD).
    rm.update_equity(8000)
    assert rm.risk_level == RiskLevel.SHUTDOWN, f"got {rm.risk_level}"
    assert rm.is_shutdown
    assert rm.shutdown_reason is not None
    print("PASS  level transitions: NORMAL → CAUTION → WARNING → CRITICAL → SHUTDOWN")


def test_evaluate_signal_in_shutdown():
    """In SHUTDOWN, evaluate_signal rejects everything."""
    rm = RiskManager({'max_drawdown': 0.20})
    rm.update_equity(10000)
    rm.update_equity(8000)  # 20% DD → SHUTDOWN
    assert rm.is_shutdown

    approved, reason, modified = rm.evaluate_signal(
        signal={'BTC': 0.5, 'ETH': -0.3},
        current_positions={},
    )
    assert approved is False
    assert modified is None
    assert 'shutdown' in reason.lower()
    print("PASS  shutdown rejects all signals")


def test_signal_scaling_warning():
    """WARNING level scales signals to 75%."""
    rm = RiskManager({'max_drawdown': 0.20})
    rm.update_equity(10000)
    rm.update_equity(8800)  # 12% DD → WARNING
    assert rm.risk_level == RiskLevel.WARNING

    approved, _, modified = rm.evaluate_signal(
        signal={'BTC': 1.0},
        current_positions={},
    )
    assert approved
    assert abs(modified['BTC'] - 0.75) < 1e-9, f"got {modified['BTC']}"
    print("PASS  WARNING scales signal × 0.75")


def test_signal_scaling_critical():
    """CRITICAL level scales signals to 50%."""
    rm = RiskManager({'max_drawdown': 0.20})
    rm.update_equity(10000)
    rm.update_equity(8300)  # 17% DD → CRITICAL
    assert rm.risk_level == RiskLevel.CRITICAL

    approved, _, modified = rm.evaluate_signal(
        signal={'BTC': 1.0},
        current_positions={},
    )
    assert approved
    assert abs(modified['BTC'] - 0.5) < 1e-9, f"got {modified['BTC']}"
    print("PASS  CRITICAL scales signal × 0.50")


def test_position_size_cap():
    """Per-instrument cap kicks in when notional exceeds the limit."""
    rm = RiskManager({
        'max_drawdown': 0.20,
        'position_size_limit': 0.10,   # 10% of equity per inst
    })
    rm.update_equity(10000)

    # Signal asks for $5000 of BTC at price $1 = 50% of equity.
    approved, _, modified = rm.evaluate_signal(
        signal={'BTC': 5000.0},
        current_positions={},
        market_data={'BTC': {'price': 1.0}},
    )
    assert approved
    # Should be scaled to ≤ 10% of equity = 1000.
    assert abs(modified['BTC'] - 1000.0) < 0.5, f"got {modified['BTC']}"
    print("PASS  per-instrument size cap scales 50% → 10%")


def test_slippage_rejection():
    """A wide spread zeros that instrument's signal."""
    rm = RiskManager({
        'max_drawdown': 0.20,
        'max_slippage_bps': 25,         # 25 bps cap
    })
    rm.update_equity(10000)

    # 100 bps spread on BTC — way over the 25 bps cap.
    approved, reason, _ = rm.evaluate_signal(
        signal={'BTC': 0.1},
        current_positions={},
        market_data={
            'BTC': {'bid': 40000.0, 'ask': 40400.0, 'price': 40200.0},
        },
    )
    # BTC zeroed → modified_signal becomes empty → not approved.
    assert approved is False, f"got approved={approved}, reason={reason}"
    print(f"PASS  wide spread rejected by slippage filter (reason: {reason!r})")


def test_get_position_scalar():
    """Position scalar reflects the current risk level."""
    rm = RiskManager({'max_drawdown': 0.20})
    rm.update_equity(10000)
    assert rm.get_position_scalar() == 1.0  # NORMAL

    rm.update_equity(9100)
    assert rm.get_position_scalar() == 0.9  # CAUTION

    rm.update_equity(8700)
    assert rm.get_position_scalar() == 0.75  # WARNING

    rm.update_equity(8300)
    assert rm.get_position_scalar() == 0.5  # CRITICAL

    rm.update_equity(8000)
    assert rm.get_position_scalar() == 0.0  # SHUTDOWN
    print("PASS  position_scalar maps to risk levels")


def test_can_trade_and_reset():
    """can_trade flips false on shutdown and back on reset."""
    rm = RiskManager({'max_drawdown': 0.20})
    rm.update_equity(10000)
    assert rm.can_trade() is True

    rm.update_equity(8000)
    assert rm.can_trade() is False

    rm.reset_shutdown()
    assert rm.can_trade() is True
    assert rm.risk_level == RiskLevel.CAUTION  # post-reset state
    print("PASS  can_trade reflects shutdown; reset_shutdown clears it")


if __name__ == "__main__":
    test_level_transitions()
    test_evaluate_signal_in_shutdown()
    test_signal_scaling_warning()
    test_signal_scaling_critical()
    test_position_size_cap()
    test_slippage_rejection()
    test_get_position_scalar()
    test_can_trade_and_reset()
    print("\nAll RiskManager tests PASSED")
