"""
Ping-Pong Test Strategy — for verifying the live execution path.

Emits a deterministic alternating signal (+1, -1, +1, -1, ...) on every
Nth call to compute_forecasts.  No alpha, no analysis — just guaranteed
flips that force the engine to trade in both directions.

Use case: confirm that live_trading.py + risk_manager + broker are all
wired correctly and orders actually flow through to the exchange.

DO NOT USE FOR REAL TRADING.  This will drain capital quickly through
fees and slippage.
"""

import logging
import pandas as pd
from typing import Dict, List

from core.alpha_base import AlphaStrategy

logger = logging.getLogger(__name__)


class TestPingPong(AlphaStrategy):
    """Alternating-direction test strategy.  Testing-only."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Flip the signal every N calls to compute_forecasts.
        self.flip_every = int(
            self.portfolio_config.get('flip_every_bars', 2)
        )
        self._call_count = 0
        # Start long.
        self._current_signal = 1.0
        logger.info(
            f"Initialized TestPingPong (flip every {self.flip_every} bars) "
            f"— testing only, NOT for real trading"
        )

    def pre_compute(self, date_range: pd.DatetimeIndex):
        """No indicators."""
        pass

    def compute_forecasts(self, date, eligibles: List[str]) -> Dict[str, float]:
        """Return the current signal for every eligible instrument; flip every N."""
        self._call_count += 1
        if self._call_count % self.flip_every == 0:
            self._current_signal *= -1
            logger.info(
                f"TestPingPong: flipping → signal={self._current_signal:+.1f} "
                f"(call #{self._call_count})"
            )
        return {inst: float(self._current_signal) for inst in eligibles}
