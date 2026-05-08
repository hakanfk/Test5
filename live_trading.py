"""
Live Trading Engine
Event-driven architecture for real-time trading.

Replaces the backtest loop with continuous real-time event processing:
  - Periodic market data refresh
  - Async signal generation across enabled strategies
  - Risk manager integration on every order
  - Real order execution through the broker
"""

import asyncio
import json
import logging
import time
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from brokers.hyperliquid import Hyperliquid
from risk.risk_manager import RiskManager
from utils.csv_logger import CsvLogger
from utils.data_utils import extend_dataframe
from utils.metrics import metrics
from utils.secrets import resolve_credentials
from utils.timeframe import TimeFrame


# How many points / rows to keep in the rolling buffers that feed the dashboard.
STATE_FILE = Path("state/live_state.json")
EQUITY_HISTORY_LEN = 1440           # 24h of minute-bars
RECENT_TRADES_LEN = 100

logger = logging.getLogger(__name__)

class LiveTradingEngine:
    """
    Event-driven live trading engine.

    Architecture:
      1. Connect to Hyperliquid (live mode)
      2. Periodically fetch market data
      3. Generate signals from enabled strategies
      4. Pass signals through the risk manager
      5. Execute approved orders
      6. Monitor equity and positions
    """

    def __init__(self, config: Dict, config_path: str | None = None):
        """Initialize the live trading engine with config.

        Args:
            config:      parsed config dict (single source of truth at start).
            config_path: optional path to the config file on disk.  If
                         provided, the engine watches it and hot-reloads
                         changes at the top of each iteration.  CLI
                         overrides (e.g. --profit-target) survive reloads
                         via self._cli_overrides.
        """
        self.config = config
        self.config_path = config_path
        self._config_mtime: float | None = None
        self._cli_overrides: Dict = {}
        self.broker : Optional[Hyperliquid] = None
        self.risk_manager : Optional[RiskManager] = None
        self.strategies : Dict[str, "AlphaStrategy"] = {}

        # Bar-frequency object — drives sleep duration, warmup granularity,
        # and is passed into every strategy.
        granularity = config['trading'].get('bar_granularity', '1d')
        self.timeframe = TimeFrame(granularity)
        logger.info(f"Live engine running on {self.timeframe!r}")

        # State tracking - populated after initialize()
        self.is_running = False
        self.positions : Dict[str, float] = {}
        self.current_equity = config['backtesting']['initial_capital']

        # Market data cache - refreshed every loop iteration
        self.market_data_cache : Dict[str, Dict] = {}
        self.ohlcv_history : Dict[str, pd.DataFrame] = {}

        # Performance counters
        self.trades_executed = 0
        self.signals_generated = 0

        # Subscribed instruments — populated in initialize() if ws_enabled.
        self._ws_subscriptions: List[str] = []

        # Rolling buffers for the dashboard.
        self._equity_history: deque = deque(maxlen=EQUITY_HISTORY_LEN)
        self._recent_trades: deque = deque(maxlen=RECENT_TRADES_LEN)
        self._recent_decisions: deque = deque(maxlen=RECENT_TRADES_LEN)
        self._iteration = 0

        # Profit-target / take-profit support.  None disables the feature.
        # When set (e.g. 0.10 for +10%), the loop flattens and exits as
        # soon as equity ≥ daily_start * (1 + target).
        self._daily_profit_target = self.config.get(
            'risk_management', {}
        ).get('daily_profit_target', None)
        self._daily_start_equity: float | None = None

        # Append-only CSV logger.  Creates logs/<timestamp>/{trades,equity,
        # decisions}.csv plus session.log on first instantiation.
        self.csv_logger = CsvLogger(logs_root="logs")

        logger.info("Live Trading Engine Initialized")

    async def initialize(self):
        """Connect broker, build risk manager, pull starting state"""
        logger.info("Initializing live trading components...")

        # Build broker in live mode
        broker_config = self.config['broker']
        api_key, secret_key = resolve_credentials(broker_config)
        self.broker = Hyperliquid(
            api_key = api_key,
            secret_key = secret_key,
            testnet = broker_config.get('testnet', True),
            mode = 'live',
            ws_enabled = broker_config.get('ws_enabled', False),
        )
        await self.broker.init_client()

        # Risk manager
        self.risk_manager = RiskManager(self.config['risk_management'])

        # Pull starting equity
        try:
            self.current_equity = await self.broker.get_balance()
            self.risk_manager.update_equity(self.current_equity)
            logger.info(f"Starting equity: {self.current_equity:.2f}")
        except Exception as e:
            logger.error(f"Error fetching account balance: {e}")
            self.current_equity = self.config['backtesting']['initial_capital']

        # Pull starting positions
        try:
            self.positions = await self.broker.get_positions()
            logger.info(f"Starting positions: {self.positions}")

        except Exception as e:
            logger.error(f"Error fetching positions: {e}")
            self.positions = {}

        # Subscribe to WebSocket L2 book updates for every instrument
        # (only if ws_enabled).
        if self.broker._ws_enabled:
            for inst in self.config['trading']['instruments']:
                try:
                    self.broker.subscribe_l2(inst, self._on_l2_update)
                    self._ws_subscriptions.append(inst)
                    logger.info(f"Subscribed L2 stream for {inst}")
                except Exception as e:
                    logger.warning(
                        f"Could not subscribe to L2 for {inst}: {e} "
                        f"(falling back to HTTP polling)"
                    )
        else:
            logger.info("WebSocket subscriptions disabled — HTTP polling only")
    
    async def fetch_historical_warmup(self, lookback_days: int = 60):
        """Fetch lookback_days of OHLCV per instrument for strategy warmup."""
        logger.info(f"Fetching {lookback_days} days of historical data for strategy warmup...")

        instruments = self.config['trading']['instruments']
        end = datetime.now()
        start = end - timedelta(days=lookback_days)

        for inst in instruments:
            try:
                df = await self.broker.get_market_data(
                    symbol = inst,
                    start = start,
                    end = end,
                    granularity = self.timeframe.granularity,
                )

                if len(df) > 0:
                    self.ohlcv_history[inst] = df
                    logger.info(f"Fetched {len(df)} rows of historical data for {inst}")
                else:
                    logger.warning(f"No historical data returned for {inst}")
            except Exception as e:
                logger.error(f"Error fetching historical data for {inst}: {e}")

        # Combine + add indicator columns - same shape as backtest
        combined_df = self._combine_ohlcv_histories()
        extended_df = extend_dataframe(instruments, combined_df)

        return extended_df
    
    def _combine_ohlcv_histories(self) -> pd.DataFrame:
        """Combining per-instrument OHLCV DataFrames into one wide DataFrame."""
        if len(self.ohlcv_history) == 0:
            logger.warning("No OHLCV history to combine")
            return pd.DataFrame()
        
        # Use the first instrumentst's index as the reference timeline
        first_inst = list(self.ohlcv_history.keys())[0]
        df = pd.DataFrame(index=self.ohlcv_history[first_inst].index)

        for inst, inst_df in self.ohlcv_history.items():
            for col in inst_df.columns:
                df[f'{inst} {col}'] = inst_df[col]
        
        return df
    
    async def _initialize_strategies(self, historical_df : pd.DataFrame):
        """Build all enabled strategies with the warmup DataFrame."""
        logger.info("Initializing strategies...")

        # Lazy imports
        from strategies.crypto_momentum import CryptoMomentum
        from strategies.bollinger import bollingerMeanReversion
        from strategies.dual_momentum import DualMomentum
        from strategies.test_pingpong import TestPingPong

        instruments = self.config['trading']['instruments']
        vol_target = self.config['trading']['vol_target']
        start_date = (datetime.now() - timedelta(days=60)).strftime("%Y-%m-%d")

        strategies_config = self.config['strategies']
        trading_config = self.config['trading']

        if strategies_config.get('crypto_momentum', {}).get('enabled'):
            self.strategies['crypto_momentum'] = CryptoMomentum(
                instruments = instruments,
                historical_df = historical_df,
                simulation_start=start_date,
                vol_target=vol_target,
                portfolio_config={
                    **trading_config,
                    **strategies_config['crypto_momentum'],
                },
                timeframe=self.timeframe,
            )

        if strategies_config.get('bollinger_reversion', {}).get('enabled'):
            self.strategies['bollinger_reversion'] = bollingerMeanReversion(
                instruments=instruments,
                historical_df=historical_df,
                simulation_start=start_date,
                vol_target=vol_target,
                portfolio_config={
                    **trading_config,
                    **strategies_config['bollinger_reversion'],
                },
                timeframe=self.timeframe,
            )

        if strategies_config.get('dual_momentum', {}).get('enabled'):
            self.strategies['dual_momentum'] = DualMomentum(
                instruments=instruments,
                historical_df=historical_df,
                simulation_start=start_date,
                vol_target=vol_target,
                portfolio_config={
                    **trading_config,
                    **strategies_config['dual_momentum'],
                },
                timeframe=self.timeframe,
            )

        if strategies_config.get('test_pingpong', {}).get('enabled'):
            self.strategies['test_pingpong'] = TestPingPong(
                instruments=instruments,
                historical_df=historical_df,
                simulation_start=start_date,
                vol_target=vol_target,
                portfolio_config={
                    **trading_config,
                    **strategies_config['test_pingpong'],
                },
                timeframe=self.timeframe,
            )

        # Run pre_compute on every strategy so per-strategy indicator
        # columns (bb_zscore, ema crossovers, etc.) are populated on the
        # warmup DataFrame BEFORE the live loop starts calling
        # compute_forecasts.  Backtest does this in main.py; live mode
        # used to skip it, which silently produced 0 signals forever.
        date_range = historical_df.index
        for name, strategy in self.strategies.items():
            try:
                strategy.pre_compute(date_range)
                logger.info(f"pre_compute completed for {name}")
            except Exception as e:
                logger.error(f"pre_compute FAILED for {name}: {e}",
                             exc_info=True)

        logger.info(f"Initialized {len(self.strategies)} strategies ")

    async def _refresh_strategy_data(self):
        """
        Refresh each strategy's historical_df with the latest live bars and
        re-run pre_compute so indicator columns include the new prices.

        Without this, strategies see the world frozen at startup time —
        the rolling window never advances and the same signal gets emitted
        every minute.  Called once per loop iteration before signal gen.
        """
        instruments = self.config['trading']['instruments']
        end = datetime.now()
        # Pull the last ~2h of bars; covers re-fetching the current open
        # bar plus enough overlap to handle any clock drift / API gaps.
        start = end - timedelta(hours=2)

        for inst in instruments:
            try:
                df_new = await self.broker.get_market_data(
                    symbol=inst,
                    start=start,
                    end=end,
                    granularity=self.timeframe.granularity,
                )
                if df_new is None or len(df_new) == 0:
                    continue
                existing = self.ohlcv_history.get(inst)
                if existing is None or len(existing) == 0:
                    self.ohlcv_history[inst] = df_new
                else:
                    combined = pd.concat([existing, df_new])
                    combined = combined[~combined.index.duplicated(keep="last")]
                    self.ohlcv_history[inst] = combined.sort_index()
            except Exception as e:
                logger.warning(f"Refresh of {inst} bars failed: {e}")

        # Rebuild the wide DataFrame, run extend_dataframe (which adds
        # returns / vol columns), then push into every strategy and
        # re-run pre_compute for the strategy-specific indicators.
        try:
            combined_df = self._combine_ohlcv_histories()
            extended_df = extend_dataframe(instruments, combined_df)
            for name, strategy in self.strategies.items():
                strategy.historical_df = extended_df
                strategy.pre_compute(extended_df.index)
        except Exception as e:
            logger.error(f"Strategy data refresh failed: {e}", exc_info=True)

    async def _update_market_data(self):
        """
        Hybrid market-data refresh:

          - WS pushes bid/ask into self.market_data_cache asynchronously
            (when ws_enabled).  No work needed here.
          - HTTP polls L2 only for instruments whose WS data is missing or
            older than `ws_max_staleness_seconds` — safety net against WS
            stalls or disconnects.
          - Funding rate is always HTTP (changes every 8h; not worth a WS
            channel).

        Effect: WS gives sub-second freshness when healthy, HTTP fills any
        gaps without your event loop ever blocking on a missing quote.
        """
        instruments = self.config['trading']['instruments']
        max_age = self.config['broker'].get('ws_max_staleness_seconds', 30)
        now = datetime.now()

        for inst in instruments:
            cache = self.market_data_cache.setdefault(inst, {})
            last_ws = cache.get('timestamp')
            is_stale = (
                last_ws is None
                or (now - last_ws).total_seconds() > max_age
            )

            # Only poll L2 over HTTP if WS data is missing or stale.
            if is_stale:
                try:
                    l2 = await self.broker.get_l2_snapshot(inst, depth=5)
                    if l2['bids'] and l2['asks']:
                        bid = l2['bids'][0][0]
                        ask = l2['asks'][0][0]
                        mid = (bid + ask) / 2
                        cache['bid'] = bid
                        cache['ask'] = ask
                        cache['mid'] = mid
                        cache['price'] = mid     # alias the risk manager reads
                        cache['spread'] = ask - bid
                        cache['timestamp'] = now
                        cache['source'] = 'http'
                        # Mirror into the broker's cache so place_order
                        # can compute realized slippage.
                        self.broker.market_data_cache[inst] = {
                            'mid': mid, 'price': mid
                        }
                except Exception as e:
                    logger.error(f"L2 HTTP fallback failed for {inst}: {e}")

            # Funding rate — always HTTP, slow-moving by nature.
            try:
                funding = await self.broker.get_funding_rate(inst)
                cache['funding'] = funding
            except Exception as e:
                logger.error(f"Error updating funding for {inst}: {e}")

    def _on_l2_update(self, msg):
        """
        WebSocket callback — runs in the SDK's WS thread, NOT the asyncio
        loop.  Keep this fast: no awaits, no blocking I/O, no heavy compute.
        """
        try:
            if msg.get('channel') != 'l2Book':
                return
            data = msg.get('data') or {}
            coin = data.get('coin')
            levels = data.get('levels') or []
            if not coin or len(levels) < 2:
                return
            bids = levels[0]
            asks = levels[1]
            if not bids or not asks:
                return

            # HL levels are dicts {'px': '...', 'sz': '...', 'n': int}.
            bid = float(bids[0]['px'])
            ask = float(asks[0]['px'])

            cache = self.market_data_cache.setdefault(coin, {})
            mid = (bid + ask) / 2
            cache['bid'] = bid
            cache['ask'] = ask
            cache['mid'] = mid
            cache['price'] = mid          # alias the risk manager reads
            cache['spread'] = ask - bid
            cache['timestamp'] = datetime.now()
            cache['source'] = 'ws'
            # Mirror into the broker's cache so place_order can compute
            # realized slippage against this expected mid.
            self.broker.market_data_cache[coin] = {'mid': mid, 'price': mid}
        except Exception as e:
            logger.error(f"L2 WS callback error: {e}")

    async def _update_account_state(self):
        """Refresh positions + equity from the exchange, push to risk manager."""
        try:
            self.positions = await self.broker.get_positions()
            self.current_equity = await self.broker.get_balance()
            self.risk_manager.update_equity(self.current_equity)

            # Capture daily start equity on the first successful refresh.
            # (Used by the profit-target check in run_event_loop.)
            if self._daily_start_equity is None and self.current_equity > 0:
                self._daily_start_equity = self.current_equity
                logger.info(
                    f"Daily anchor set: ${self._daily_start_equity:.2f}"
                )

        except Exception as e:
            logger.error(f"Error updating account state: {e}")

    def _profit_target_hit(self) -> bool:
        """True iff daily gain ≥ configured target."""
        if (self._daily_profit_target is None
                or self._daily_start_equity is None
                or self._daily_start_equity <= 0):
            return False
        gain = self.current_equity / self._daily_start_equity - 1
        return gain >= self._daily_profit_target

    async def _generate_signals(self) -> Dict[str, Dict[str, float]]:
        """
        Run compute_forecasts on every strategy for the latest bar.

        Returns:
            {strategy_name: {instrument: signal}}
        """
        all_signals = {}

        for name, strategy in self.strategies.items():
            try:
               # Use the most recent bar of historical_df as "now".
               latest_date = strategy.historical_df.index[-1]
               eligibles = strategy.instruments

               forecasts = strategy.compute_forecasts(latest_date, eligibles)

               if forecasts:
                   all_signals[name] = forecasts
                   self.signals_generated += 1
            except Exception as e:
                logger.error(f"Error generating signals for {name}: {e}")

        return all_signals

    def _reload_config_if_changed(self) -> None:
        """If config.json has been modified since the last read, re-load
        it and propagate the new values into running components.

        Hot-reloadable knobs:
          - trading.*               (vol_target, forecast_threshold, etc.)
          - risk_management.*       (max_drawdown, daily_loss_limit, ...)
          - strategies.*.bb_period, bb_std, adx_threshold, weight, ...
            (strategy params take effect on next pre_compute call,
             which runs every iteration via _refresh_strategy_data)
          - broker.min_trade_notional_usd, ws_max_staleness_seconds

        NOT hot-reloadable (require restart):
          - testnet flag, api/secret keys, instruments list, ws_enabled,
          - which strategies are enabled (add/remove requires re-init)

        Best-effort: errors are logged, not raised, so a corrupted save
        from the dashboard never kills the trading loop.
        """
        if not self.config_path:
            return  # engine launched with config dict only, no file to watch
        try:
            import os
            mtime = os.path.getmtime(self.config_path)
        except OSError:
            return
        if mtime == self._config_mtime:
            return  # unchanged

        try:
            with open(self.config_path) as f:
                new_config = json.load(f)
        except Exception as e:
            logger.warning(f"Could not reload config: {e}")
            return

        # Re-apply any CLI overrides (e.g. --profit-target) so they
        # don't get clobbered by a dashboard save.
        for section, kvs in self._cli_overrides.items():
            new_config.setdefault(section, {}).update(kvs)

        self.config = new_config
        self._config_mtime = mtime

        # Propagate to risk manager (mutate instance attrs in place).
        rk = new_config.get("risk_management", {})
        if self.risk_manager is not None:
            for attr in ("max_drawdown", "daily_loss_limit",
                         "position_size_limit", "max_slippage_bps"):
                if attr in rk:
                    setattr(self.risk_manager, attr, float(rk[attr]))

        # Propagate to strategies.  bb_period / bb_std / etc. are read
        # by pre_compute() each iteration via _refresh_strategy_data,
        # so updating instance attrs is enough.
        strategies_config = new_config.get("strategies", {})
        for name, strat in self.strategies.items():
            sc = strategies_config.get(name, {})
            for attr in ("bb_period", "bb_std",
                         "adx_threshold", "funding_weight",
                         "lookback", "top_n", "flip_every_bars"):
                if attr in sc:
                    setattr(strat, attr, sc[attr])

        # Profit target — re-apply (CLI override already merged above).
        self._daily_profit_target = (
            new_config.get("risk_management", {}).get("daily_profit_target")
        )

        logger.info("Config hot-reloaded from disk")

    def _emit_signal_traces(self) -> None:
        """Print a per-instrument lifecycle log block for the current
        iteration, using whatever stages populated ``self._iter_trace``.

        Output looks like:

            === Signal trace BTC iter=42 ===
              Z-score:        -1.453   (BollingerReversion)
              Forecast:       +0.453   (combined across strategies)
              Vol-target:     0.453 × $157.20 × 0.30 / 0.620 = $34.43
              Target units:   $34.43 / $81 250 = 0.000424 BTC
              Risk-mgr:       approved | reason: <reason string>
              After risk:     0.000175 BTC (~$14.20, 9% of equity)
              Execute:        current=+0.000050 → change=+0.000125 (~$10.16)
              Outcome:        EXECUTED
        """
        for inst, t in sorted(self._iter_trace.items()):
            lines = [f"=== Signal trace {inst} iter={self._iteration} ==="]
            zs = t.get("zscores", {})
            if zs:
                # Show first non-None z-score with strategy name.
                pieces = [
                    f"{v:+.3f} ({k})" for k, v in zs.items() if v is not None
                ]
                if pieces:
                    lines.append(f"  Z-score:       " + " | ".join(pieces))

            # Per-strategy forecast contributions, with normalized weights.
            contribs = t.get("strategy_contribs", [])
            total_raw = t.get("total_raw_weight", 0.0)
            if contribs:
                terms = []
                for c in contribs:
                    terms.append(
                        f"{c['forecast']:+.3f}×{c['norm_weight']:.3f}"
                        f"={c['term']:+.3f} ({c['strategy']}"
                        f", raw w={c['raw_weight']:.2f})"
                    )
                lines.append(f"  Strategies:    " + "  +  ".join(terms))

            fc = t.get("combined_forecast")
            if fc is not None:
                if len(contribs) > 1:
                    lines.append(
                        f"  Forecast:      {fc:+.3f}   "
                        f"(weighted average across {len(contribs)} "
                        f"active strategies, total raw weight {total_raw:.2f})"
                    )
                else:
                    lines.append(
                        f"  Forecast:      {fc:+.3f}   "
                        f"(single active strategy)"
                    )

            if t.get("below_threshold"):
                fcst_thresh = float(
                    self.config.get("trading", {})
                                  .get("forecast_threshold", 0.0)
                )
                lines.append(
                    f"  Threshold:     |forecast| < {fcst_thresh:.2f} "
                    f"→ zeroed out (too weak to trade)"
                )

            if "target_dollars" in t:
                lines.append(
                    f"  Vol-target:    {t['forecast']:+.3f} × ${t['equity']:.2f}"
                    f" × {t['vol_target']:.2f} / {t['annual_vol']:.3f}"
                    f" = ${t['target_dollars']:+.2f}"
                )
                lines.append(
                    f"  Target units:  ${t['target_dollars']:+.2f}"
                    f" / ${t['price']:.2f} = {t['target_units']:+.6f} {inst}"
                )
            elif t.get("vol_target_skipped"):
                lines.append(f"  Vol-target:    skipped — {t['vol_target_skipped']}")

            if "risk_approved" in t:
                approved_str = "approved" if t["risk_approved"] else "REJECTED"
                lines.append(f"  Risk-mgr:      {approved_str} | reason: {t.get('risk_reason', '?')}")
                if "after_risk" in t and "price" in t:
                    final_dollars = t["after_risk"] * t["price"]
                    final_pct = (
                        abs(final_dollars) / t["equity"] * 100 if t["equity"] else 0
                    )
                    lines.append(
                        f"  After risk:    {t['after_risk']:+.6f} {inst}"
                        f" (~${final_dollars:+.2f}, {final_pct:.1f}% of equity)"
                    )

            if "current_size" in t:
                lines.append(
                    f"  Execute:       current={t['current_size']:+.6f}"
                    f" → change={t['required_change']:+.6f}"
                    f" (~${t['notional_change']:.2f})"
                )

            if "outcome" in t:
                lines.append(f"  Outcome:       {t['outcome']}")

            for line in lines:
                logger.info(line)

    def _get_annualized_vol(self, inst: str) -> float:
        """Annualized realized volatility of inst's returns.

        Reads the rolling per-bar vol that extend_dataframe stored as
        '{inst} % ret vol' on the strategy DataFrame and scales by
        sqrt(bars_per_year).  Returns 0.0 if no usable value is found.
        """
        col = f"{inst} % ret vol"
        annualization = float(self.timeframe.bars_per_year) ** 0.5
        for strat in self.strategies.values():
            if col in strat.historical_df.columns:
                recent = strat.historical_df[col].iloc[-1]
                if not pd.isna(recent) and recent > 0:
                    return float(recent) * annualization
        return 0.0

    def _vol_target_position(self, forecast: float, inst: str) -> float:
        """Convert a dimensionless forecast in [-1, +1] to a target
        position size in coin units, using volatility targeting:

            target_dollars = forecast × equity × vol_target / annual_vol
            target_units   = target_dollars / current_price

        This is the conversion the live engine was missing — without it,
        the risk manager treated raw forecasts as if they were "buy N
        BTC" sizes, producing the absurd '44033 % of equity' messages.

        Side-effect: writes vol-target inputs and outputs to
        ``self._iter_trace[inst]`` for the per-signal lifecycle log.
        """
        trace = self._iter_trace.setdefault(inst, {})
        trace["forecast"] = float(forecast)

        if forecast == 0 or self.current_equity <= 0:
            trace["vol_target_skipped"] = "forecast=0 or equity<=0"
            return 0.0
        price = self.market_data_cache.get(inst, {}).get("mid", 0)
        if price <= 0:
            trace["vol_target_skipped"] = "no price"
            return 0.0
        annual_vol = self._get_annualized_vol(inst)
        if annual_vol <= 0:
            annual_vol = 0.6  # Fallback for crypto majors
            trace["annual_vol_fallback"] = True
        vol_target = float(self.config["trading"]["vol_target"])
        target_dollars = (
            float(forecast) * float(self.current_equity)
            * vol_target / annual_vol
        )
        target_units = target_dollars / float(price)

        trace["price"]          = float(price)
        trace["annual_vol"]     = float(annual_vol)
        trace["vol_target"]     = float(vol_target)
        trace["equity"]         = float(self.current_equity)
        trace["target_dollars"] = float(target_dollars)
        trace["target_units"]   = float(target_units)
        return target_units

    async def _risk_check_signals(self, signals: Dict) -> Dict:
        """
        Combine multi-strategy signals into one dict per instrument,
        run vol-targeting to convert forecasts → coin-unit targets,
        then run them through the risk manager.

        Args:
            signals: {strategy_name: {instrument: forecast in [-1, +1]}}

        Returns:
            Approved & modified {instrument: position_in_units},
            or {} if rejected.
        """

        if not signals:
            return {}

        # Capture per-strategy z-scores for the lifecycle trace.
        for strat_name, strat in self.strategies.items():
            zscores = getattr(strat, "last_zscores", {}) or {}
            for inst, z in zscores.items():
                trace = self._iter_trace.setdefault(inst, {})
                trace.setdefault("zscores", {})[strat_name] = z

        # Combining forecasts across strategies as a NORMALIZED weighted
        # average: combined = Σ(forecast_i × weight_i) / Σ(weight_i).
        # This keeps combined forecasts bounded in [-1, +1] no matter
        # how many strategies are active or what raw weight values you
        # configure — weights now mean "relative importance" rather
        # than "multiplicative scalar".
        #
        # NOTE: iterating `signals` (the parameter), not `signal` — fixed
        # from earlier hand-typed version where the inner-loop variable
        # had been shadowing the outer name and causing a NameError.
        combined_signals: Dict[str, float] = {}
        weights = self.config['strategies']

        # Total weight of all strategies that produced signals this iter.
        # Strategies with weight 0 (or missing) contribute nothing and
        # don't count toward the denominator either.
        active_weights = {
            name: float(weights.get(name, {}).get('weight', 0.0))
            for name in signals.keys()
        }
        total_weight = sum(w for w in active_weights.values() if w > 0)

        for strategy_name, strategy_signals in signals.items():
            raw_weight = active_weights.get(strategy_name, 0.0)
            norm_weight = (raw_weight / total_weight) if total_weight > 0 else 0.0
            for inst, sig in strategy_signals.items():
                combined_signals[inst] = (
                    combined_signals.get(inst, 0.0) + sig * norm_weight
                )
                # Record this strategy's contribution to the inst trace.
                trace = self._iter_trace.setdefault(inst, {})
                contribs = trace.setdefault("strategy_contribs", [])
                contribs.append({
                    "strategy":    strategy_name,
                    "forecast":    float(sig),
                    "raw_weight":  float(raw_weight),
                    "norm_weight": float(norm_weight),
                    "term":        float(sig * norm_weight),
                })

        # Stash for trace display (so the user can see total raw weight).
        if total_weight > 0:
            for inst in combined_signals:
                self._iter_trace.setdefault(inst, {})[
                    "total_raw_weight"
                ] = float(total_weight)

        # Capture combined forecast in trace.
        for inst, sig in combined_signals.items():
            self._iter_trace.setdefault(inst, {})["combined_forecast"] = float(sig)

        # Apply explicit forecast strength threshold.  Any |combined| below
        # this is treated as "too weak to act on" — independent of dollar
        # amounts, so the threshold's meaning doesn't drift as equity grows
        # or vol_target changes.
        forecast_threshold = float(
            self.config.get("trading", {}).get("forecast_threshold", 0.0)
        )
        if forecast_threshold > 0:
            for inst, sig in list(combined_signals.items()):
                if 0 < abs(sig) < forecast_threshold:
                    reason = (
                        f"forecast {sig:+.3f} below threshold "
                        f"{forecast_threshold:.2f} — too weak to act on"
                    )
                    logger.info(f"{inst}: {reason}")
                    self._record_decision(
                        decision_type="below_threshold",
                        reason=reason,
                        original={inst: float(sig)},
                        modified={inst: 0.0},
                    )
                    self._iter_trace.setdefault(inst, {})[
                        "below_threshold"
                    ] = True
                    combined_signals[inst] = 0.0

        # NEW: convert forecasts in [-1, +1] to target position sizes in
        # coin units via vol-targeting before risk evaluation.
        target_positions = {
            inst: self._vol_target_position(forecast, inst)
            for inst, forecast in combined_signals.items()
        }

        # Run through the risk manager — it expects position sizes
        # (coin units), not raw forecasts.
        approved, reason, modified_signals = self.risk_manager.evaluate_signal(
            signal=target_positions,
            current_positions=self.positions,
            market_data=self.market_data_cache,
        )

        # Capture risk-manager outcome in trace.
        for inst, target in target_positions.items():
            tr = self._iter_trace.setdefault(inst, {})
            tr["risk_approved"] = bool(approved)
            tr["risk_reason"]   = reason
            if modified_signals is not None:
                tr["after_risk"] = float(modified_signals.get(inst, 0.0))
            else:
                tr["after_risk"] = 0.0

        # Record the decision for the dashboard.  Using `target_positions`
        # (post-vol-targeting, in coin units) rather than raw forecasts so
        # the dashboard's "Original Signal" column shows what the risk
        # manager actually saw.
        if not approved:
            self._record_decision(
                "rejected", reason, target_positions, None
            )
            logger.warning(f"Signals rejected: {reason}")
            return {}

        # Approved.  Did the risk manager scale anything?
        if modified_signals != target_positions:
            self._record_decision(
                "scaled", reason, target_positions, modified_signals
            )
        # else: clean approval, no need to log decision (would be noisy)

        logger.info(f"Signals approved: {modified_signals}")
        return modified_signals
        
    async def _execute_orders(self, signals: Dict[str, float]):
        """Submit a market order per instrument for the delta vs. current position."""
        # Don't bother placing orders below this notional ($).  Hyperliquid's
        # minimum is ~$10 anyway.  Notional-based, NOT unit-based — a 0.001
        # BTC trade is ~$80, but a 0.001 ETH trade is $2 (would get rejected).
        MIN_NOTIONAL_USD = self.config['broker'].get('min_trade_notional_usd', 10.0)

        for inst, target_size in signals.items():
            try:
                current_size = self.positions.get(inst, 0.0)
                required_change = target_size - current_size

                # Convert size delta to notional via cached mid price.
                mid = self.market_data_cache.get(inst, {}).get('mid', 0)
                notional_change = abs(required_change) * mid if mid > 0 else 0

                # Record execution-stage data in the trace.
                tr = self._iter_trace.setdefault(inst, {})
                tr["current_size"]    = float(current_size)
                tr["required_change"] = float(required_change)
                tr["notional_change"] = float(notional_change)

                if notional_change > MIN_NOTIONAL_USD:
                    result = await self.broker.place_order(
                        symbol=inst,
                        size=required_change,
                        order_type='market',
                    )
                    side_label = 'buy' if required_change > 0 else 'sell'
                    msg = (
                        f"{inst} {side_label} {abs(required_change):.5f} "
                        f"(~${notional_change:.2f}) — order placed"
                    )
                    logger.info(f"Order executed {msg}")
                    self.trades_executed += 1
                    self._record_trade(inst, required_change, side_label, "strategy")
                    # Surface every successful execution as an "executed"
                    # decision row so the timeline shows the full lifecycle:
                    # signal → approved → executed (or dust-skipped, etc.).
                    self._record_decision(
                        decision_type="executed",
                        reason=msg,
                        original={inst: float(target_size)},
                        modified={inst: float(target_size)},
                    )
                    tr["outcome"] = "EXECUTED"
                else:
                    # Dust skip — surface this to the dashboard / decisions
                    # CSV so the user can see why a "tradeable" signal didn't
                    # result in an order.
                    msg = (
                        f"Skip dust trade {inst}: change={required_change:+.6f} "
                        f"× mid=${mid:.2f} = ${notional_change:.2f} "
                        f"< ${MIN_NOTIONAL_USD} min notional"
                    )
                    logger.info(msg)
                    self._record_decision(
                        decision_type="dust_skipped",
                        reason=msg,
                        original={inst: float(target_size)},
                        modified={inst: float(current_size)},
                    )
                    tr["outcome"] = "DUST_SKIP"

            except Exception as e:
                # Real exception details — not "Meow" — so we can actually
                # diagnose why an order failed (signed payload, size, etc.).
                logger.error(
                    f"place_order failed for {inst} "
                    f"(target={target_size}, current={current_size}, "
                    f"required_change={required_change}): {e}",
                    exc_info=True,
                )
                self._record_decision(
                    decision_type="order_error",
                    reason=f"place_order failed for {inst}: {e}",
                    original={inst: float(target_size)},
                    modified=None,
                )
                self._iter_trace.setdefault(inst, {})["outcome"] = "ERROR"
    
    async def _log_status(self):
        """One-line status report — equity, risk, positions, counters."""
        risk_stats = self.risk_manager.get_statistics()

        logger.info("-" * 60)
        logger.info(f"Equity: ${self.current_equity:.2f}")
        logger.info(f"Risk Level: {risk_stats['risk_level']}")
        logger.info(f"Drawdown: {risk_stats['current_drawdown']:.2f}%")
        logger.info(f"Positions: {len(self.positions)}")
        logger.info(f"Signals Generated: {self.signals_generated}")
        logger.info(f"Trades Executed: {self.trades_executed}")
        logger.info("-" * 60)

    async def _flatten_all_positions(self):
        """Close every open position to zero.  Called when risk shutdown fires."""
        logger.critical("RISK SHUTDOWN - Flattening all positions")
        
        for inst, size in list(self.positions.items()):
            if size == 0:
                continue

            try:
                close_size = -size
                await self.broker.place_order(
                    symbol = inst,
                    size=close_size,
                    order_type="market",
                    # Why market? and not limit?
                )
                logger.critical(f"Flattened {inst}: closed {size:.4f} units")
                self.trades_executed += 1
                self._record_trade(inst, close_size, "flatten", "risk_shutdown")
            except Exception as e:
                logger.error(f"Failed to flatten {inst}: {e}")
        
    
    async def run_event_loop(self):
        """Continuous trading loop. For strategies need long term. Works every 60s"""
        logger.info("=" * 60)
        logger.info("STARTING LIVE TRADING EVENT LOOP")
        logger.info("=" * 60)

        self.is_running = True
        # Flag set by SIGINT/SIGTERM handlers (below) so we can tell a
        # graceful user-stop apart from a crash in the finally block.
        self._user_stop_requested = False

        # Install signal handlers that flip is_running off, NO exception.
        # This is the modern-asyncio way: trying to use signal.signal +
        # `except KeyboardInterrupt` is fragile under Python 3.13's
        # Runner, which converts SIGINT into asyncio.CancelledError
        # inside the task and only surfaces KeyboardInterrupt at the
        # asyncio.run() level — outside this function's try/except.
        import signal as _signal
        loop = asyncio.get_running_loop()

        def _on_stop_signal(signame):
            if self._user_stop_requested:
                logger.warning(
                    f"{signame} received again — already shutting down. "
                    f"Use `kill -9 <pid>` from another terminal to "
                    f"force-quit (skips position flatten)."
                )
                return
            logger.warning(
                f"{signame} received — finishing current iteration then "
                f"flattening any open positions."
            )
            self._user_stop_requested = True
            self.is_running = False

        try:
            loop.add_signal_handler(
                _signal.SIGINT,  lambda: _on_stop_signal("SIGINT")
            )
            loop.add_signal_handler(
                _signal.SIGTERM, lambda: _on_stop_signal("SIGTERM")
            )
        except NotImplementedError:
            # Windows asyncio loops don't support add_signal_handler.
            logger.warning(
                "Platform doesn't support loop signal handlers. "
                "Ctrl+C may not flatten positions on shutdown."
            )

        # Warmup historical data.
        historical_df = await self.fetch_historical_warmup(lookback_days=60)

        # INitialzie strategies with warmup data
        await self._initialize_strategies(historical_df)

        try:
            while self.is_running:
                loop_start = datetime.now()
                iter_t0 = time.perf_counter()
                self._iteration += 1
                # Per-iteration scratchpad populated by each pipeline
                # stage (z-score, forecast, vol-target inputs/outputs,
                # risk decision, execution outcome).  Dumped as a
                # contiguous log block at the end of the iteration.
                self._iter_trace = {}

                # 0. Hot-reload config from disk if it changed since
                #    last iteration.  Lets the dashboard's settings
                #    panel mutate live behavior without restart.
                self._reload_config_if_changed()

                # 1. Refresh market data.
                #    asyncio.wait_for guards against the underlying SDK
                #    HTTP call hanging forever after a network glitch —
                #    `requests` has no default timeout, so without this
                #    wrap a stuck socket can block the loop indefinitely.
                with metrics.timer("loop.update_market_data"):
                    try:
                        await asyncio.wait_for(
                            self._update_market_data(), timeout=20
                        )
                    except asyncio.TimeoutError:
                        logger.warning(
                            "update_market_data exceeded 20s — skipping this iter"
                        )

                # 2. Refresh equity + positions.  Same wrap as above.
                with metrics.timer("loop.update_account_state"):
                    try:
                        await asyncio.wait_for(
                            self._update_account_state(), timeout=15
                        )
                    except asyncio.TimeoutError:
                        logger.warning(
                            "update_account_state exceeded 15s — skipping this iter"
                        )

                # Profit target hit?  Flatten and exit cleanly.
                if self._profit_target_hit():
                    gain_pct = (
                        self.current_equity / self._daily_start_equity - 1
                    ) * 100
                    logger.critical(
                        f"PROFIT TARGET REACHED: +{gain_pct:.2f}% "
                        f"(${self._daily_start_equity:.2f} → "
                        f"${self.current_equity:.2f}) "
                        f"— flattening and stopping"
                    )
                    await self._flatten_all_positions()
                    self.is_running = False
                    await self._log_status()
                    self._write_state()
                    break

                # Flattening Positions
                if self.risk_manager.is_shutdown and self.positions:
                    await self._flatten_all_positions()
                    # Positions refresh next iteration via _update_account_state.
                    await self._log_status()
                    self._write_state()
                    await self._sleep_until_next_minute(loop_start)
                    continue

                # 3a. Refresh each strategy's DataFrame with the latest
                #     live bars so indicators (bb_zscore, EMAs, etc.)
                #     advance with the market.
                with metrics.timer("loop.refresh_strategy_data"):
                    try:
                        await asyncio.wait_for(
                            self._refresh_strategy_data(), timeout=30
                        )
                    except asyncio.TimeoutError:
                        logger.warning(
                            "refresh_strategy_data exceeded 30s — using "
                            "previous strategy DataFrame this iter"
                        )

                # 3b. Generate signals from every enable strategy.
                # CPU-bound — short timeout to catch infinite-loop bugs.
                with metrics.timer("loop.generate_signals"):
                    try:
                        signals = await asyncio.wait_for(
                            self._generate_signals(), timeout=10
                        )
                    except asyncio.TimeoutError:
                        logger.warning(
                            "generate_signals exceeded 10s — skipping this iter"
                        )
                        signals = {}

                # 4. Risk-gate the signals (also blocked if shutdown)
                approved_signals = await self._risk_check_signals(signals)

                # 5. Execute approved orders
                if approved_signals:
                    with metrics.timer("loop.execute_orders"):
                        try:
                            await asyncio.wait_for(
                                self._execute_orders(approved_signals),
                                timeout=30,
                            )
                        except asyncio.TimeoutError:
                            logger.warning(
                                "execute_orders exceeded 30s — orders may "
                                "be in flight; positions will reconcile next iter"
                            )

                # 5b. Per-instrument lifecycle trace block (z-score →
                #     forecast → vol-target → risk → execution outcome).
                if self._iter_trace:
                    self._emit_signal_traces()

                # 6. Log heartbeat
                await self._log_status()

                # 7. Record total iteration time before snapshotting state.
                metrics.observe(
                    "loop.iter_seconds", time.perf_counter() - iter_t0
                )

                # 8. Snapshot state for the dashboard
                self._write_state()

                # 9. Sleep until the next minute
                await self._sleep_until_next_minute(loop_start)
        except asyncio.CancelledError:
            # Older shutdown path: if asyncio cancels us anyway (e.g. a
            # second Ctrl+C bypasses the signal handler), treat it the
            # same as a graceful user stop so we still attempt flatten.
            logger.warning("Loop cancelled — treating as graceful stop")
            self._user_stop_requested = True

        except Exception as e:
            logger.critical(f"Fatal error in event loop: {e}", exc_info=True)
            self.is_running = False
            # Deliberate: no flatten on crash. Next launch will read
            # actual positions from the exchange and the strategy will
            # decide what to do with them.

        finally:
            # Graceful user-stop → flatten any open positions before
            # we go.  Crashes (handled above) deliberately skip this
            # so the next launch can recover from whatever state the
            # exchange holds.
            if self._user_stop_requested:
                try:
                    actual = await asyncio.wait_for(
                        self.broker.get_positions(), timeout=15
                    )
                    self.positions = actual
                except (asyncio.TimeoutError, Exception) as e:
                    logger.warning(
                        f"Could not refetch positions before flatten: "
                        f"{e}. Will flatten using last-known cache."
                    )

                open_count = sum(
                    1 for s in self.positions.values() if s != 0
                )
                if open_count:
                    logger.info(
                        f"Flattening {open_count} open position(s) "
                        f"before exit..."
                    )
                    try:
                        await asyncio.wait_for(
                            self._flatten_all_positions(), timeout=60
                        )
                        logger.info("Flatten on exit complete.")
                    except asyncio.TimeoutError:
                        logger.warning(
                            "Flatten exceeded 60s — some positions may "
                            "still be open. Run `python close_all.py` "
                            "or close manually on the Hyperliquid web UI."
                        )
                    except Exception as e:
                        logger.error(
                            f"Flatten on exit failed: {e}", exc_info=True
                        )
                else:
                    logger.info("No open positions to flatten.")

            await self.shutdown()
    
    async def _sleep_until_next_minute(self, loop_start: datetime):
        """Sleep just long enough that each iteration lasts ~one bar total."""
        loop_duration = (datetime.now() - loop_start).total_seconds()
        sleep_time = max(0, self.timeframe.seconds_per_bar - loop_duration)
        if sleep_time > 0:
            await asyncio.sleep(sleep_time)

    # ------------------------------------------------------------------
    # Dashboard state output
    # ------------------------------------------------------------------

    def _record_trade(self, symbol: str, size: float,
                      side: str, source: str) -> None:
        """Append to the rolling recent-trades buffer for the dashboard
        and to the persistent trades.csv."""
        self._recent_trades.append({
            "time": datetime.now().isoformat(timespec="seconds"),
            "symbol": symbol,
            "size": float(size),
            "side": side,
            "source": source,
        })
        # Persist to CSV.  expected_mid / fill_price / slippage_bps are
        # captured upstream in metrics; here we record the high-level
        # trade event with whatever the broker cache has on hand.
        cache = self.broker.market_data_cache.get(symbol, {}) \
            if self.broker is not None else {}
        self.csv_logger.log_trade(
            iteration=self._iteration,
            symbol=symbol, side=side, size=float(size),
            expected_mid=cache.get("mid"),
            fill_price=None,        # broker logs fill price separately
            slippage_bps=None,
            source=source,
        )

    def _record_decision(
        self,
        decision_type: str,            # "rejected" | "scaled"
        reason: str,
        original: dict,
        modified: dict | None,
    ) -> None:
        """Log a non-trivial risk-manager decision so the dashboard can show it."""
        self._recent_decisions.append({
            "time": datetime.now().isoformat(timespec="seconds"),
            "type": decision_type,
            "reason": reason or "",
            "original": {k: float(v) for k, v in (original or {}).items()},
            "modified": (
                {k: float(v) for k, v in modified.items()}
                if modified else None
            ),
            "risk_level": (
                self.risk_manager.risk_level.value
                if self.risk_manager else "?"
            ),
        })
        # Persist to CSV.
        self.csv_logger.log_decision(
            iteration=self._iteration,
            decision_type=decision_type,
            risk_level=(self.risk_manager.risk_level.value
                        if self.risk_manager else "?"),
            reason=reason or "",
            original=original or {},
            modified=modified,
        )

    def _write_state(self) -> None:
        """
        Snapshot current engine state into state/live_state.json so the
        Streamlit dashboard can read it.  Called once per loop iteration.
        Failures here MUST NOT take down the trading loop.
        """
        try:
            STATE_FILE.parent.mkdir(parents=True, exist_ok=True)

            # Equity sample.
            self._equity_history.append({
                "time": datetime.now().isoformat(timespec="seconds"),
                "value": float(self.current_equity),
            })

            risk_stats = (
                self.risk_manager.get_statistics()
                if self.risk_manager else {}
            )

            # Serialize market_data — drop the datetime object, keep ISO string.
            market_data = {}
            for sym, cache in self.market_data_cache.items():
                entry = dict(cache)
                ts = entry.get('timestamp')
                if hasattr(ts, 'isoformat'):
                    entry['timestamp'] = ts.isoformat(timespec="seconds")
                market_data[sym] = entry

            state = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "iteration": self._iteration,
                "engine": {
                    "is_running": self.is_running,
                    "trades_executed": self.trades_executed,
                    "signals_generated": self.signals_generated,
                    "timeframe": self.timeframe.granularity,
                },
                "equity": {
                    "current": float(self.current_equity),
                    "history": list(self._equity_history),
                },
                "risk": risk_stats,
                "positions": {k: float(v) for k, v in self.positions.items()},
                "market_data": market_data,
                "recent_trades": list(self._recent_trades),
                "recent_decisions": list(self._recent_decisions),
                "strategies": list(self.strategies.keys()),
                "metrics": metrics.snapshot(),
                # Per-instrument signal-lifecycle trace for the just-
                # completed iteration.  Lets the dashboard render the
                # full pipeline (z-score → forecast → vol-target →
                # risk → execute → outcome) one row per instrument.
                "signal_traces": (
                    self._iter_trace if self._iter_trace else {}
                ),
            }

            tmp = STATE_FILE.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, indent=2, default=str))
            tmp.replace(STATE_FILE)  # atomic swap
        except Exception as e:
            logger.error(f"Failed to write dashboard state: {e}")

        # Append one row to equity.csv per loop iteration.
        try:
            self.csv_logger.log_equity(
                iteration=self._iteration,
                equity=float(self.current_equity),
                drawdown_pct=float(risk_stats.get("current_drawdown", 0.0)),
                risk_level=str(risk_stats.get("risk_level", "?")).upper(),
                is_shutdown=bool(risk_stats.get("is_shutdown", False)),
                trades_executed=int(self.trades_executed),
                signals_generated=int(self.signals_generated),
            )
        except Exception as e:
            logger.error(f"Failed to write equity CSV row: {e}")

    async def shutdown(self):
        if self.broker:
            await self.broker.cleanup()
        try:
            self.csv_logger.close()
        except Exception:
            pass
        logger.info("Shutdown complete")

# ---------------------------------------------------------------------------
# Module-level entry point
# ---------------------------------------------------------------------------

async def run_live_trading(
    config_path: str = 'config/config.json',
    profit_target: float | None = None,
):
    """Build the engine, initialize and run forever.

    Args:
        config_path: Path to config.json.
        profit_target: If set, overrides risk_management.daily_profit_target
            in the loaded config.  Use a fraction (0.10 = +10%) to enable
            auto-flatten; pass None to leave config value unchanged.
    """
    with open(config_path, 'r') as f:
        config = json.load(f)

    cli_overrides: Dict = {}
    if profit_target is not None:
        config.setdefault('risk_management', {})['daily_profit_target'] = (
            profit_target
        )
        # Stash the override so the engine's hot-reload can re-apply it
        # on top of any subsequent dashboard saves.
        cli_overrides.setdefault('risk_management', {})[
            'daily_profit_target'
        ] = profit_target
        logger.info(
            f"CLI override: daily_profit_target = {profit_target:+.2%}"
        )

    engine = LiveTradingEngine(config, config_path=config_path)
    engine._cli_overrides = cli_overrides
    await engine. initialize()
    await engine.run_event_loop()

if __name__ == "__main__":
    """Run live trading.

    Usage:
        python live_trading.py                     # use config as-is
        python live_trading.py --profit-target 0.10  # auto-flatten at +10%
    """
    import argparse
    parser = argparse.ArgumentParser(
        description="Live trading engine for Hyperliquid."
    )
    parser.add_argument(
        '--config', default='config/config.json',
        help='Path to config file (default: config/config.json)',
    )
    parser.add_argument(
        '--profit-target', type=float, default=None,
        help=('Auto-flatten and stop when daily gain reaches this fraction. '
              'E.g., 0.10 = +10%%. Overrides config.json. '
              'Default: disabled.'),
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    )

    # Note: we deliberately do NOT install a signal.signal(SIGINT, ...)
    # handler here.  asyncio.run() in Python 3.13 installs its own
    # SIGINT handler that cancels the running task, and a process-wide
    # signal.signal() conflicts with that.  Instead, the engine's
    # run_event_loop() uses loop.add_signal_handler() to set a flag
    # cleanly without raising.  See the comment block in there.

    try:
        asyncio.run(run_live_trading(
            config_path=args.config,
            profit_target=args.profit_target,
        ))
    except KeyboardInterrupt:
        # asyncio.run() re-raises this once the cancelled task fully
        # finishes its cleanup (including our flatten step in the
        # finally block).  We don't need to do anything here — just
        # exit silently with code 0 instead of dumping a traceback.
        pass

    

 
