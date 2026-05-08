"""
Crypto Momentum Strategy
Combines Test1's LBMOM strategy with crypto-specific features.
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, List

from core.alpha_base import AlphaStrategy
from utils.indicators import ema_series, adx_series

logger = logging.getLogger(__name__)

class CryptoMomentum(AlphaStrategy):
    """
    Crypto-adapted momentum strategy.

    Features:
    - Multiple EMA pairs for trend detection (from Test1's LBMOM)
    - ADX regime filter (from Test1)
    - Funding rate signals (crypto-specific, optional)
    - Position sizing based on volatility (handled by AlphaStrategy base)

    Signal generation:
    - Long  when fast EMA > slow EMA across multiple timeframes
    - Short when fast EMA < slow EMA
    - Filter: only trade when ADX > threshold (trending market)
    - Optional enhance: bias against high funding-rate direction
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Define EMA pairs (timeframes in minutes)
        
        #EMA pairs(fast, slow)
        self.pairs = [(10,20), (20, 50), (50, 200)]

        #ADX. threshold for trending regime
        self.adx_threshold = 25

        #Funding rate weight (optional)
        self.funding_weight = self.portfolio_config.get('funding_weight', 0.0)
        logger.info(f"Initialized CryptoMomentum with {len(self.pairs)} EMA pairs")

    def pre_compute(self, date_range: pd.DatetimeIndex):
        """
        Pre-compute indicators for every instrument: ADX + EMA-pair diffs.
        Runs once before the simulation loop.
        """
        logger.info("Pre-computing indicators for CryptoMomentum...")
        for inst in self.instruments:
            #Checking if required columns exist
            required_cols = [f'{inst} high', f'{inst} low', f'{inst} close']
            if not all(col in self.historical_df.columns for col in required_cols):
                logger.warning(f"Missing columns for {inst}. Skipping pre-computation.")
                continue

            #ADX - regime filter
            self.historical_df[f'{inst} adx'] = adx_series(
                high = self.historical_df[f'{inst} high'],
                low = self.historical_df[f'{inst} low'],
                close = self.historical_df[f'{inst} close'],
                n = 14,
            )

            #EMA pairs - trend signals
            for pair in self.pairs:
                fast, slow = pair
                fast_ema = ema_series(
                    self.historical_df[f'{inst} close'], n = fast
                )
                slow_ema = ema_series(
                    self.historical_df[f'{inst} close'], n = slow
                )
                self.historical_df[f'{inst} ema{pair}'] = fast_ema - slow_ema

        logger.info("Pre-computation complete.")
    
    def compute_forecasts(self, date, eligibles: List[str]) -> Dict[str, float]:
        """
        Compute momentum forecasts.

        For each eligible instrument:
        1. Vote across EMA pairs — +1 if bullish, -1 if bearish.
        2. Average votes → momentum signal in [-1, +1].
        3. Zero the signal unless ADX says we're trending.
        4. Optionally blend with funding-rate signal (if data + weight set).
        """
        forecasts = {}
        for inst in eligibles:
            #Skipping if indicators not pre-computed
            if f'{inst} adx' not in self.historical_df.columns:
                continue

            # --- Step 1+2: EMA pair voting ---
            votes = []
            for pair in self.pairs:
                ema_diff_col = f'{inst} ema{pair}'
                if ema_diff_col in self.historical_df.columns:
                    ema_diff = self.historical_df.loc[date, ema_diff_col]
                    if not pd.isna(ema_diff):
                        vote = 1 if ema_diff > 0 else -1
                        votes.append(vote)

            if len(votes) > 0:
                momentum_signal = np.sum(votes) / len(votes)  # Average vote
            else:
                momentum_signal = 0  # No valid EMA pairs

            # --- Step 3: ADX filter ---
            adx = self.historical_df.loc[date, f'{inst} adx']
            if pd.isna(adx) or adx < self.adx_threshold:
                momentum_signal = 0  # No signal in non-trending regime

            # --- Step 4: Optional funding rate adjustment ---
            # High positive funding → longs paying shorts → bias bearish
            # High negative funding → shorts paying longs → bias bullish
            if self.funding_weight > 0:
                funding_col = f'{inst} funding'
                if funding_col in self.historical_df.columns:
                    funding = self.historical_df.loc[date, funding_col]
                    if not pd.isna(funding):
                        #Normalizing funding rate
                        funding_signal = -np.sign(funding) * min(abs(funding) / 0.0001, 1.0)
                        momentum_signal = (
                            (1 - self.funding_weight) * momentum_signal +
                            self.funding_weight * funding_signal
                        )
            
            forecasts[inst] = momentum_signal
        return forecasts

