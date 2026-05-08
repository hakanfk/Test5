"""
Dual Momentum Strategy.

Combines two momentum filters in series:

  1. RELATIVE momentum  — rank instruments by N-bar lookback return,
                          pick the top-N performers cross-sectionally.
  2. ABSOLUTE momentum  — even among the top performers, only go long
                          if the lookback return is positive (no
                          long-and-falling positions).

From academic research — has held up reasonably well in equity and crypto.
The strategy never goes short; it just rotates capital toward whichever
assets are leading and parks the rest in cash.
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, List

from core.alpha_base import AlphaStrategy

logger = logging.getLogger(__name__)


class DualMomentum(AlphaStrategy):
    """
    Dual momentum (relative + absolute).

    Defaults:
      momentum_lookback = 60 bars  — how far back to measure return
      top_n_momentum    = 3 bars   — how many leaders to allocate to
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.lookback = self.portfolio_config.get('momentum_lookback', 60)
        self.top_n = self.portfolio_config.get('top_n_momentum', 3)

        logger.info(
            f"Initialized DualMomentum "
            f"(lookback={self.lookback}, top_n={self.top_n})"
        )

    def pre_compute(self, date_range: pd.DatetimeIndex):
        """
        Pre-compute lookback returns for each instrument.

        For instrument X at time t:
            momentum_t = close_t / close_{t - lookback} - 1
        """
        logger.info("Pre-computing momentum...")

        for inst in self.instruments:
            close_col = f'{inst} close'
            if close_col not in self.historical_df.columns:
                continue

            # Absolute momentum: lookback-period return.
            self.historical_df[f'{inst} momentum'] = (
                self.historical_df[close_col]
                / self.historical_df[close_col].shift(self.lookback)
                - 1
            )

        logger.info("Momentum computation complete")

    def compute_forecasts(self, date, eligibles: List[str]) -> Dict[str, float]:
        """
        Rank eligible instruments by lookback return; pick top-N with
        positive momentum; equal-weight long among them.
        """
        # Always seed every eligible to 0 so the simulation loop has the
        # column.  Non-zero entries are filled in by the steps below.
        forecasts: Dict[str, float] = {inst: 0.0 for inst in eligibles}

        # Step 1: collect non-NaN momentum readings for eligible instruments.
        momentums = {}
        for inst in eligibles:
            mom_col = f'{inst} momentum'
            if mom_col in self.historical_df.columns:
                mom = self.historical_df.loc[date, mom_col]
                if not pd.isna(mom):
                    momentums[inst] = mom

        if len(momentums) == 0:
            return forecasts  # warmup period — all zeros

        # Step 2: rank descending — best performers first (relative momentum).
        sorted_by_momentum = sorted(
            momentums.items(),
            key=lambda x: x[1],
            reverse=True,
        )

        # Step 3: take top-N AND require positive momentum (absolute filter).
        top_instruments = [
            inst for inst, mom in sorted_by_momentum[: self.top_n]
            if mom > 0
        ]

        # Step 4: equal-weight allocation among the qualifying leaders.
        for inst in eligibles:
            if inst in top_instruments:
                forecasts[inst] = 1.0 / len(top_instruments)
            else:
                forecasts[inst] = 0.0

        return forecasts
