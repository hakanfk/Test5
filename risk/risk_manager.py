"""
Risk Manager — Circuit Breaker Layer.

Sits between strategy and broker.  Every trading signal passes through
evaluate_signal() before reaching the exchange.  Responsibilities:
  1. Drawdown enforcement (max equity loss from peak)
  2. Daily loss limits
  3. Position-size limits per instrument
  4. Slippage protection (reject if spread is too wide)
  5. Emergency shutdown when limits breach
"""

import logging
from typing import Dict, Optional, Tuple
from datetime import datetime, timedelta
from enum import Enum

import numpy as np

logger = logging.getLogger(__name__)

class RiskLevel(Enum):
    """Risk severity levels — drives position scaling and shutdown."""
    NORMAL = "normal"
    WARNING = "warning"
    CAUTION = "caution"
    CRITICAL = "critical"
    SHUTDOWN = "shutdown"

class RiskManager:
    """
    Independent risk-management layer that filters strategy signals
    before they reach the broker.

    Features:
      - Max drawdown enforcement
      - Daily loss limits
      - Position size limits
      - Slippage protection
      - Emergency circuit breaker
    """

    def __init__(self, config: Dict):
        """
        Args:
            config: dict of risk knobs.  All keys optional:
                - max_drawdown        : 0.20 default (20% from peak equity)
                - daily_loss_limit    : 0.05 default (5% loss in one day)
                - position_size_limit : 0.20 default (20% of equity per inst)
                - max_slippage_bps    : 50 default (0.5% bid-ask spread cap)
        """
        self.config = config
        #Drawdown Tracking
        self.peak_equity = 0.0
        self.current_equity = 0.0
        self.max_drawdown_limit = config.get('max_drawdown', 0.20)

        #Daily Loss Tracking
        self.daily_loss_limit = config.get('daily_loss_limit', 0.05)
        self.daily_start_equity = 0.0
        self.last_reset_date = datetime.now().date()

        #Position Limits
        self.position_size_limit = config.get('position_size_limit', 0.20)

        #Slippage Limits
        self.max_slippage_bps = config.get('max_slippage_bps', 50)

        #Ciruit Breaker State
        self.risk_level = RiskLevel.NORMAL
        self.is_shutdown = False
        self.shutdown_reason: Optional[str] = None

        # Statistics
        self.rejected_signals = 0
        self.total_signals = 0

        logger.info("Risk Manager initialized")
        logger.info(f"Max Drawdown: {self.max_drawdown_limit*100:.1f}%")
        logger.info(f"Daily Loss Limit: {self.daily_loss_limit*100:.1f}%")
        logger.info(f"Position Size Limit: {self.position_size_limit*100:.1f}%")

    
    def update_equity(self, current_equity: float):
        """
        Update equity tracking and refresh the risk level.
        Call this every bar with the current account equity.
        """
        self.current_equity = current_equity

        # Track running peak (for drawdown calc).
        if current_equity > self.peak_equity:
            self.peak_equity = current_equity

        # Reset daily tracking on a new calendar day.
        today = datetime.now().date()
        if today != self.last_reset_date:
            self.daily_start_equity = current_equity
            self.last_reset_date = today
            logger.info(f"Daily reset - Starting equity: ${current_equity:.2f}")

        # Recompute the level given new equity.
        self._update_risk_level()

    def _update_risk_level(self):
        """Set self.risk_level based on current drawdown and daily loss."""
        #Drawdown from Peak
        if self.peak_equity > 0:
            current_dd = (self.peak_equity - self.current_equity) / self.peak_equity
        else:
            current_dd = 0
        
        # Loss since start of today
        if self.daily_start_equity > 0:
            daily_loss = (self.daily_start_equity - self.current_equity) / self.daily_start_equity
        else:
            daily_loss = 0

        previous_level = self.risk_level

        # Threshold Ladder - Higher of the two risks determines the level
        if current_dd >= self.max_drawdown_limit or daily_loss >= self.daily_loss_limit:
            self.risk_level = RiskLevel.SHUTDOWN
            if not self.is_shutdown:
                self._trigger_shutdown(
                    f"Drawdown {current_dd*100:.1f}%, Daily Loss: {daily_loss*100:.1f}%"
                )
        
        elif current_dd >= self.max_drawdown_limit * 0.8 or daily_loss >= self.daily_loss_limit * 0.8:
            self.risk_level = RiskLevel.CRITICAL

        elif current_dd >= self.max_drawdown_limit * 0.6 or daily_loss >= self.daily_loss_limit * 0.6:
            self.risk_level = RiskLevel.WARNING

        elif current_dd >= self.max_drawdown_limit * 0.4 or daily_loss >= self.daily_loss_limit * 0.4:
            self.risk_level = RiskLevel.CAUTION
        
        else:
            self.risk_level = RiskLevel.NORMAL

        # Log Every Transaction
        if self.risk_level != previous_level:
            logger.warning(
                f"Risk level changed from {previous_level.value} to {self.risk_level.value} - "
                f"Drawdown: {current_dd*100:.1f}%, Daily Loss: {daily_loss*100:.1f}%"
            )
    def _trigger_shutdown(self, reason: str):
        """Trigger emergency shutdown — all trading halts."""
        self.is_shutdown = True
        self.shutdown_reason = reason

        logger.critical("=" * 60)
        logger.critical("EMERGENCY SHUTDOWN TRIGGERED")
        logger.critical(f"Reason: {reason}")
        logger.critical("All trading halted")
        logger.critical("=" * 60)

    def evaluate_signal(
            self,
            signal: Dict,
            current_positions: Dict[str, float],
            market_data: Optional[Dict] = None,
    ) -> Tuple[bool, Optional[str], Optional[Dict]]:
        """
        Evaluate a trading signal through every risk filter.

        Args:
            signal           : {instrument: size} the strategy wants to take
            current_positions: {instrument: size} we currently hold
            market_data      : optional {instrument: {price, bid, ask}} for
                            position-value and slippage checks

        Returns:
            (approved, reason, modified_signal):
            approved        : True if any portion of the signal passed
            reason          : human-readable explanation
            modified_signal : the (possibly scaled-down) dict to actually send,
                                or None when rejected outright
        """
        self.total_signals += 1
        # Collect every per-instrument decision so we can return a
        # specific, human-readable reason instead of a generic string.
        reasons: list[str] = []

        if self.is_shutdown:
            self.rejected_signals += 1
            return False, f"System shutdown: {self.shutdown_reason}", None

        # --- Risk-level scaling ----------------------------------------
        if self.risk_level == RiskLevel.CRITICAL:
            modified_signal = {k: v * 0.5 for k, v in signal.items()}
            msg = "CRITICAL risk: all signals scaled to 50%"
            logger.warning(msg)
            reasons.append(msg)
        elif self.risk_level == RiskLevel.WARNING:
            modified_signal = {k: v * 0.75 for k, v in signal.items()}
            msg = "WARNING risk: all signals scaled to 75%"
            logger.warning(msg)
            reasons.append(msg)
        else:
            modified_signal = signal.copy()

        # -- Per-Instrument position-size cap ---------
        for inst, size in modified_signal.items():
            position_value = (
                # We use get function to avoid KeyError if market_data is missing or incomplete.
                abs(size) * market_data.get(inst, {}).get('price', 1)
                if market_data else abs(size)
            )
            position_pct = (
                position_value / self.current_equity
                if self.current_equity > 0 else 0
            )
            if position_pct > self.position_size_limit:
                scale_factor = self.position_size_limit / position_pct
                modified_signal[inst] *= scale_factor
                msg = (
                    f"{inst}: position would be {position_pct*100:.1f}% of "
                    f"equity > limit {self.position_size_limit*100:.0f}%, "
                    f"scaled by {scale_factor*100:.0f}%"
                )
                logger.warning(msg)
                reasons.append(msg)

        # --- Slippage protection (if market data provided) ---
        if market_data:
            for inst, size in modified_signal.items():
                if inst in market_data and 'bid' in market_data[inst] and 'ask' in market_data[inst]:
                    bid = market_data[inst]['bid']
                    ask = market_data[inst]['ask']
                    mid = (bid + ask) / 2

                    if mid > 0:
                        spread_bps = ((ask - bid) / mid) * 10000

                        if spread_bps > self.max_slippage_bps:
                            msg = (
                                f"{inst}: spread {spread_bps:.1f} bps > "
                                f"limit {self.max_slippage_bps} bps, "
                                f"rejected"
                            )
                            logger.warning(msg)
                            reasons.append(msg)
                            modified_signal[inst] = 0  # Reject this instrument

        # Drop any zeroed-out instruments
        modified_signal = {k: v for k, v in modified_signal.items() if v != 0}

        # Final approval check
        if len(modified_signal) == 0:
            self.rejected_signals += 1
            if not reasons:
                # Strategy itself emitted all-zero signals — not a risk
                # rejection but worth surfacing distinctly.
                reasons.append("Signal was already empty / zero")
            return False, " | ".join(reasons), None

        if not reasons:
            return True, "Approved (no adjustments)", modified_signal
        return True, "Approved with: " + " | ".join(reasons), modified_signal
    
    def get_position_scalar(self) -> float:
        """
        Return a single multiplier in [0, 1] for the current risk level.

        Alternative use to evaluate_signal — useful when the caller wants
        to scale all positions uniformly rather than going through the
        full filter pipeline.
        """
        if self.is_shutdown:
            return 0.0

        if self.risk_level == RiskLevel.SHUTDOWN:
            return 0.0
        elif self.risk_level == RiskLevel.CRITICAL:
            return 0.5
        elif self.risk_level == RiskLevel.WARNING:
            return 0.75
        elif self.risk_level == RiskLevel.CAUTION:
            return 0.9
        else:
            return 1.0


    def get_statistics(self) -> Dict:
        """Snapshot of the risk manager's current state, JSON-serializable."""
        rejection_rate = (
            self.rejected_signals / self.total_signals
            if self.total_signals > 0 else 0
        )

        current_dd = (
            (self.peak_equity - self.current_equity) / self.peak_equity
            if self.peak_equity > 0 else 0
        )

        daily_loss = (
            (self.daily_start_equity - self.current_equity) / self.daily_start_equity
            if self.daily_start_equity > 0 else 0
        )

        return {
            'risk_level': self.risk_level.value,
            'is_shutdown': self.is_shutdown,
            'shutdown_reason': self.shutdown_reason,
            'current_drawdown': round(current_dd * 100, 2),
            'daily_loss': round(daily_loss * 100, 2),
            'total_signals': self.total_signals,
            'rejected_signals': self.rejected_signals,
            'rejection_rate': round(rejection_rate * 100, 2),
            'position_scalar': self.get_position_scalar(),
        }
    
    def reset_shutdown(self):
        """
        Manually clear shutdown state.  WARNING: only use after you've
        fixed whatever caused the shutdown — the system happily resumes
        trading from here.
        """
        logger.warning("Manually resetting shutdown state")
        self.is_shutdown = False
        self.shutdown_reason = None
        self.risk_level = RiskLevel.CAUTION
    
    def can_trade(self) -> bool:
        """One-line yes/no for outer loops that want to skip dead bars."""
        return not self.is_shutdown and self.risk_level != RiskLevel.SHUTDOWN