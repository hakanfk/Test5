"""
Alpha Strategy Base Class
Combines best practices from both test projects:
- Test2's elegant Alpha class pattern
- Test1's multi-asset and volatility targeting logic
- Enhanced with position inertia and EWMA volatility tracking
"""

import logging
import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from typing import Dict, List, Optional
from collections import defaultdict

from utils.timeframe import TimeFrame

logger = logging.getLogger(__name__)

# EWMA half-life expressed in DAYS (frequency-independent).
# At daily bars this maps to ~11-bar half-life (lambda ≈ 0.061),
# matching the original 0.06 constant.  At 5-min bars it maps to
# ~3168-bar half-life (lambda ≈ 0.000219) — same time horizon.
EWMA_HALFLIFE_DAYS = 11


def get_pnl_stats(
        date, prev, portfolio_df, instruments, idx, historical_data
):
    """
    Calculate PnL statistics for a given date.

    Adapted from Test2 for Test1's data structure.  Called once per bar
    from inside run_simulation — mutates portfolio_df in place.
    """
    day_pnl = 0.0
    nominal_ret = 0.0

    for inst in instruments:
        units = portfolio_df.at[idx - 1, f'{inst} units']
        if units != 0:
            price_delta = (
                historical_data.loc[date, f'{inst} close']
                - historical_data.loc[prev, f'{inst} close']
            )
            inst_pnl = units * price_delta
            day_pnl += inst_pnl

            if portfolio_df.at[idx - 1, f'{inst} w'] != 0:
                nominal_ret += (
                    portfolio_df.at[idx - 1, f'{inst} w']
                    * historical_data.loc[date, f'{inst} % ret']
                )

    leverage = portfolio_df.at[idx - 1, 'leverage'] if portfolio_df.at[idx - 1, 'leverage'] != 0 else 1
    capital_ret = nominal_ret * leverage

    portfolio_df.at[idx, 'pnl'] = day_pnl
    portfolio_df.at[idx, 'capital_ret'] = capital_ret
    portfolio_df.at[idx, 'nominal_ret'] = nominal_ret
    portfolio_df.at[idx, 'capital'] = portfolio_df.at[idx - 1, 'capital'] + day_pnl

    return day_pnl, capital_ret


class AlphaStrategy(ABC):
    """
    Abstract base class for all trading strategies.

    Combines:
    - Test2's clean alpha pattern
    - Test1's comprehensive risk management
    - EWMA volatility targeting
    - Position inertia to reduce overtrading
    """

    def __init__(
            self,
            instruments: List[str],
            historical_df: pd.DataFrame,
            simulation_start: str,
            vol_target: float = 0.20,
            portfolio_config: Optional[Dict] = None,
            timeframe: Optional[TimeFrame] = None,
    ):
        self.instruments = instruments
        self.historical_df = historical_df
        self.simulation_start = simulation_start
        self.vol_target = vol_target
        self.portfolio_config = portfolio_config or {}

        # Bar-frequency object.  Defaults to daily for backward compat —
        # all the constants (bars_per_year, pandas_freq) derive from this.
        self.tf = timeframe or TimeFrame("1d")

        # EWMA trackers for portfolio-level vol targeting.
        # ewmas  : exponentially weighted variance of capital returns
        # ewstrats: EWMA of the strategy scalar itself (smooths leverage changes)
        self.ewmas = [0.01]
        self.ewstrats = [1.0]
        self.strat_scalars = []

        # EWMA decay constant for the configured half-life-in-days.
        # Same time-horizon at any bar frequency.
        self._ewma_lambda = self.tf.half_life_lambda(
            self.tf.bars_for_days(EWMA_HALFLIFE_DAYS)
        )

        # Risk / execution knobs — all with sensible defaults.
        self.position_inertia = self.portfolio_config.get('position_inertia', 0.10)
        self.execution_cost = self.portfolio_config.get('execution_cost', 0.001)
        self.leverage_cap = self.portfolio_config.get('leverage_cap', 10.0)

        # Populated by run_simulation()
        self.portfolio_df = None

    @abstractmethod
    def compute_forecasts(self, date, eligibles: List[str]) -> Dict[str, float]:
        """
        Compute per-instrument trading forecasts for the current bar.

        Args:
            date      : current date (index of historical_df)
            eligibles : list of instruments that are currently tradeable
                        (is_halted() filters out the rest before calling us)

        Returns:
            {instrument: forecast}.  Forecasts are arbitrary-magnitude — they
            get normalized by return vol and total forecast magnitude inside
            run_simulation.
        """
        pass

    @abstractmethod
    def pre_compute(self, date_range: pd.DatetimeIndex):
        """
        Pre-compute indicators and signals for the entire date range, BEFORE
        the simulation loop runs.

        This is where strategies attach extra columns to self.historical_df
        (e.g. moving averages, z-scores).  Doing it once here is much faster
        than recomputing inside the loop.
        """
        pass

    def post_compute(self, date_range: pd.DatetimeIndex):
        """
        Optional post-processing hook called after pre_compute, before the
        simulation loop.  Default is a no-op; strategies override only if
        they need to.
        """
        pass

    def get_strat_scalar(
            self,
            target_vol: float,
            ewmas: List[float],
            ewstrats: List[float],
    ) -> float:
        """
        Calculate strategy leverage scalar using EWMA vol targeting.

        Args:
            target_vol : target annualized volatility
            ewmas      : list of EWMA variance estimates of capital returns
            ewstrats   : list of EWMA strategy scalars (history)

        Returns:
            Leverage scalar to apply this bar.  > 1 levers up, < 1 levers down.
        """
        if len(ewmas) == 0 or ewmas[-1] <= 0:
            return 1.0  # No vol info yet, or zero vol — use default leverage

        ann_realized_vol = np.sqrt(ewmas[-1] * self.tf.bars_per_year)

        if ann_realized_vol == 0:
            return 1.0  # Avoid division by zero; no vol means we can use full leverage

        return ewstrats[-1] * target_vol / ann_realized_vol

    def is_halted(self, inst: str, date, lookback: int = 3) -> bool:
        """
        Simple halt filter: if the instrument has zero volume for the past
        `lookback` bars, consider it halted.

        Args:
            inst     : instrument symbol, e.g. "BTC"
            date     : current date (index of historical_df)
            lookback : how many past bars to check for zero volume

        Returns:
            True if halted, False otherwise.
        """
        active_col = f'{inst} active'

        if active_col not in self.historical_df.columns:
            return False  # No volume data, assume not halted
        if pd.isna(self.historical_df.at[date, active_col]):
            return True
        recent_activity = self.historical_df.loc[:date].tail(lookback)[active_col]
        return (~recent_activity).any()

    def apply_position_inertia(
            self,
            current_position: float,
            target_position: float,
            threshold: Optional[float] = None,
    ) -> float:
        """
        Threshold-based position inertia (deadband).

        If the relative change `|target - current| / |target|` is below the
        threshold, keep the current position unchanged — this avoids churn
        from tiny signal fluctuations.  Otherwise snap to target.

        Args:
            current_position : currently-held size (signed units)
            target_position  : desired size from the signal logic
            threshold        : relative-change threshold.  None uses default.

        Returns:
            The position to actually hold this bar.
        """
        if threshold is None:
            threshold = self.position_inertia

        if target_position == 0:
            return 0  # No position desired, so no inertia — just exit

        change = abs(target_position - current_position)
        percent_change = change / abs(target_position) if target_position != 0 else 0
        if percent_change < threshold:
            return current_position  # Within inertia threshold, keep current
        else:
            return target_position  # Outside threshold, snap to target

    def run_simulation(self, debug: bool = False) -> pd.DataFrame:
        """
        Run the backtest simulation.

        For each bar in [simulation_start, last_date]:
        1. PnL-update from yesterday's positions (skipped on bar 0).
        2. Update EWMA vol and compute strat_scalar (leverage target).
        3. Ask the concrete strategy for raw forecasts.
        4. Normalize forecasts by per-asset vol, then by total forecast magnitude.
        5. Compute target positions in units, apply inertia and execution costs.
        6. If gross leverage exceeds the cap, scale everything down.
        7. Store weights, capital, leverage, costs.

        Args:
            debug: print a one-line status every 100 bars.

        Returns:
            portfolio_df: one row per bar with capital, positions, weights, PnL.
        """
        # --- Setup -----------------------------------
        date_range = pd.date_range(
            start=self.simulation_start,
            end=self.historical_df.index[-1],
            freq=self.tf.pandas_freq,
        )

        # Pre-compute indicators/signals for the whole date range.
        self.pre_compute(date_range)
        self.post_compute(date_range)

        portfolio_df = pd.DataFrame(index=date_range).reset_index()
        portfolio_df = portfolio_df.rename(columns={'index': 'date'})
        portfolio_df.at[0, 'capital'] = 10000.0
        portfolio_df.at[0, 'pnl'] = 0.0
        portfolio_df.at[0, 'capital_ret'] = 0.0
        portfolio_df.at[0, 'nominal_ret'] = 0.0

        prev_positions = defaultdict(float)  # {instrument: units} for comparing

        # --- Simulation loop ----------------------
        for i in portfolio_df.index:
            date = portfolio_df.at[i, 'date']

            if date not in self.historical_df.index:
                continue  # Skip dates not in historical data

            # Eligibles
            eligibles = [
                inst for inst in self.instruments
                if not self.is_halted(inst, date)
            ]
            non_eligibles = [
                inst for inst in self.instruments
                if inst not in eligibles
            ]

            # --- PnL + EWMA update ----------------------
            strat_scalar = 1.0  # Default leverage scalar for the first bar
            if i != 0:
                date_prev = portfolio_df.at[i - 1, 'date']

                pnl, capital_ret = get_pnl_stats(
                    date=date,
                    prev=date_prev,
                    portfolio_df=portfolio_df,
                    instruments=self.instruments,
                    idx=i,
                    historical_data=self.historical_df,
                )

                # Update EWMA vol and strategy scalar.
                # lambda is derived from a time-based half-life (see TimeFrame),
                # so this works the same way at any bar frequency.
                lam = self._ewma_lambda
                if capital_ret != 0:
                    self.ewmas.append(
                        lam * (capital_ret ** 2) + (1 - lam) * self.ewmas[-1]
                        # Variance is the square of returns, so we square capital_ret here.
                    )
                else:
                    self.ewmas.append(self.ewmas[-1])

                # New leverage scalar from EWMA vs target
                strat_scalar = self.get_strat_scalar(
                    target_vol=self.vol_target,
                    ewmas=self.ewmas,
                    ewstrats=self.ewstrats,
                )

                # EWMA of the scalar itself — prevents wild leverage swings
                if capital_ret != 0:
                    self.ewstrats.append(
                        lam * strat_scalar + (1 - lam) * self.ewstrats[-1]
                    )
                else:
                    self.ewstrats.append(self.ewstrats[-1])

            self.strat_scalars.append(strat_scalar)
            portfolio_df.at[i, 'strat_scalar'] = strat_scalar

            # --- Forecasts from the concrete strategy ----------------
            forecasts = self.compute_forecasts(date, eligibles)
            for inst in list(forecasts.keys()):
                vol = self.historical_df.loc[date, f'{inst} % ret vol']
                if vol > 0:
                    forecasts[inst] = forecasts[inst] / vol
                else:
                    forecasts[inst] = 0

            forecast_chips = np.sum(np.abs(list(forecasts.values())))

            # Wipe positions for anything we can't trade today.
            for inst in non_eligibles:
                portfolio_df.at[i, f'{inst} w'] = 0.0
                portfolio_df.at[i, f'{inst} units'] = 0.0

            # --- Target positions, inertia, execution costs ----------------
            costs = 0.0
            nominal_total = 0.0
            new_positions = defaultdict(float)

            for inst in eligibles:
                if inst not in forecasts:
                    continue  # No forecast for this eligible instrument, skip it

                forecast = forecasts[inst]
                scaled_forecast = (
                    forecast / forecast_chips if forecast_chips != 0 else 0
                )

                capital = portfolio_df.at[i, 'capital']
                inst_price = self.historical_df.loc[date, f'{inst} close']

                target_position = (
                    strat_scalar * scaled_forecast * capital / inst_price
                )

                current_position = prev_positions[inst]
                final_position = self.apply_position_inertia(
                    current_position=current_position,
                    target_position=target_position,
                )
                position_change = abs(final_position - current_position)
                costs += position_change * inst_price * self.execution_cost

                portfolio_df.at[i, f'{inst} units'] = final_position
                new_positions[inst] = final_position
                nominal_total += abs(final_position * inst_price)

            # --- Leverage cap check ----------------
            if nominal_total > 0 and capital > 0:
                current_leverage = nominal_total / capital

                if current_leverage > self.leverage_cap:
                    leverage_scalar = self.leverage_cap / current_leverage

                    for inst in eligibles:
                        old_position = portfolio_df.at[i, f'{inst} units']
                        new_position = old_position * leverage_scalar
                        portfolio_df.at[i, f'{inst} units'] = new_position
                        new_positions[inst] = new_position

                    nominal_total = 0
                    for inst in eligibles:
                        units = portfolio_df.at[i, f'{inst} units']
                        price = self.historical_df.loc[date, f'{inst} close']
                        nominal_total += abs(units * price)

            # --- Weights -----------------
            for inst in eligibles:
                units = portfolio_df.at[i, f'{inst} units']
                price = self.historical_df.loc[date, f'{inst} close']
                position_value = abs(units * price)
                weight = position_value / nominal_total if nominal_total > 0 else 0
                portfolio_df.at[i, f'{inst} w'] = weight

            # --- Deduct execution costs and store metrics ---
            portfolio_df.at[i, 'capital'] = max(
                0, portfolio_df.at[i, 'capital'] - costs
            )
            portfolio_df.at[i, 'nominal'] = nominal_total
            portfolio_df.at[i, 'leverage'] = (
                nominal_total / portfolio_df.at[i, 'capital']
                if portfolio_df.at[i, 'capital'] > 0 else 0
            )
            portfolio_df.at[i, 'costs'] = costs

            prev_positions = new_positions.copy()
            if debug and i % 100 == 0:
                logger.debug(
                    f"Date: {date}, "
                    f"Capital: {portfolio_df.at[i, 'capital']:.2f}, "
                    f"Leverage: {portfolio_df.at[i, 'leverage']:.2f}"
                )

        # --- Post-loop analysis ------------------
        portfolio_df['cum_ret'] = (1 + portfolio_df['capital_ret']).cumprod()
        portfolio_df['cum_max'] = portfolio_df['cum_ret'].cummax()
        portfolio_df['drawdown'] = (
            portfolio_df['cum_ret'] / portfolio_df['cum_max'] - 1
        )
        portfolio_df.set_index('date', inplace=True)
        self.portfolio_df = portfolio_df
        return portfolio_df
    
    def get_performance_metrics(self) -> Dict[str, float]:
        """
        Compute summary performance metrics from the completed backtest.
        Must be called after run_simulation().
        """
        if self.portfolio_df is None:
            raise ValueError("Run simulation first")

        df = self.portfolio_df

        # Sharpe ratio (annualized).
        returns = df['capital_ret'].dropna()
        sharpe = (
            returns.mean() / returns.std() * np.sqrt(self.tf.bars_per_year)
            if returns.std() > 0 else 0
        )

        # Sortino ratio — same idea but only penalize downside vol.
        downside_returns = returns[returns < 0]
        sortino = (
            returns.mean() / downside_returns.std() * np.sqrt(self.tf.bars_per_year)
            if len(downside_returns) > 0 and downside_returns.std() > 0 else 0
        )

        # Max drawdown (already computed as a column by run_simulation).
        max_dd = df['drawdown'].min()

        # Calmar — annual return divided by max drawdown.
        ann_return = (df['cum_ret'].iloc[-1] ** (self.tf.bars_per_year / len(df))) - 1
        calmar = ann_return / abs(max_dd) if max_dd != 0 else 0

        # Realized annualized vol of the strategy's capital returns.
        volatility = returns.std() * np.sqrt(self.tf.bars_per_year)

        return {
            'sharpe_ratio': round(sharpe, 3),
            'sortino_ratio': round(sortino, 3),
            'calmar_ratio': round(calmar, 3),
            'max_drawdown': round(max_dd * 100, 2),
            'annual_return': round(ann_return * 100, 2),
            'annual_volatility': round(volatility * 100, 2),
            'total_return': round((df['cum_ret'].iloc[-1] - 1) * 100, 2),
        }