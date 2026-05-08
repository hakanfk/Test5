"""
Main Driver
Orchestrates the entire trading system.
Combines Test1's structure with Test2's async pattern.
"""

import asyncio
import json
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

# Broker
from brokers.hyperliquid import Hyperliquid

# Strategies
from strategies.crypto_momentum import CryptoMomentum
from strategies.bollinger import bollingerMeanReversion
from strategies.dual_momentum import DualMomentum
# TODO: uncomment once this strategy is built
# from strategies.funding_arbitrage import FundingRateArbitrage

# Utils
from utils.data_loader import load_ohlcv_pickle
from utils.data_utils import extend_dataframe, combine_ohlcv_dfs
from utils.secrets import resolve_credentials
from utils.timeframe import TimeFrame

# Setup logging
logging.basicConfig(
    level = logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)
logger = logging.getLogger(__name__)

class TradingSystem:
    """Main trading system orchestrator."""

    def __init__(self, config_path: str = "config/config.json"):
        with open(config_path, "r") as f:
            self.config = json.load(f)

        logger.info(
            f"Loaded config: {self.config['project_name']} "
            f"v{self.config['version']}"
        )

        # Single source of truth for bar-frequency-derived constants.
        granularity = self.config['trading'].get('bar_granularity', '1d')
        self.timeframe = TimeFrame(granularity)
        logger.info(f"Trading on {self.timeframe!r}")

        #Components
        self.broker = None
        self.strategies = {}
        self.results = {}

    async def initialize_broker(self):
        """Initialize broker — load pickle and create Hyperliquid in historical mode."""
        broker_config = self.config['broker']

        logger.info("Loading historical data for broker...")

        # Load historical data from pickle(our adaptation vs the live API)
        data_path = broker_config.get('data_path', 'ohlcvs.pickle')
        instruments = self.config['trading']['instruments']
        historical_data = load_ohlcv_pickle(data_path, instruments)
        logger.info(
        f"Loaded {len(historical_data)} symbols from {data_path}"
            )
        
        # Historical mode doesn't place orders, so credentials are optional.
        api_key, secret_key = resolve_credentials(broker_config, required=False)
        self.broker = Hyperliquid(
            api_key=api_key,
            secret_key=secret_key,
            testnet=broker_config.get('testnet', True),
            rate_limit_per_second=broker_config.get('rate_limit_per_second', 10),
            mode='historical',
            historical_data=historical_data,
        )

        await self.broker.init_client()
        logger.info("Broker initialized in historical mode.")

    async def fetch_historical_data(self):
        """Fetch a date-bounded OHLCV slice per instrument via the broker."""
        instruments = self.config['trading']['instruments']
        backtest_config = self.config['backtesting']

        start = datetime.strptime(backtest_config['start_date'], '%Y-%m-%d')
        end = datetime.strptime(backtest_config['end_date'], '%Y-%m-%d')
        granularity = backtest_config.get('granularity', '1d')

        logger.info(f"Fetching data for {len(instruments)} instruments...")
        logger.info(
            f"Period: {start.date()} to {end.date()}, "
            f"Granularity: {granularity}"
        )

        # Fetch all instruments concurrently
        tasks = [
            self.broker.get_market_data(symbol, start, end, granularity)
            for symbol in instruments
        ]
        dfs = await asyncio.gather(*tasks)

        dfs_dict = {inst: df for inst, df in zip(instruments, dfs)}
        logger.info(f"Fetched {sum(len(df) for df in dfs)} total candles")

        return dfs_dict
    
    def prepare_data(self, dfs_dict):
        """Combine + extend OHLCV data for backtesting."""
        logger.info("Preparing data...")
        instruments = list(dfs_dict.keys())
        combined_df = combine_ohlcv_dfs(dfs_dict)
        extended_df = extend_dataframe(instruments, combined_df)

        logger.info(
            f"Data prepared: {len(extended_df)} rows, "
            f"{len(extended_df.columns)} columns"
        )

        return extended_df
    
    def initialize_strategies(self, historical_df):
        """Build all enabled strategies from config."""
        instruments = self.config['trading']['instruments']
        vol_target = self.config['trading']['vol_target']
        start_date = self.config['backtesting']['start_date']

        strategies_config = self.config['strategies']
        trading_config = self.config['trading']

        #Crypto Momentum
        if strategies_config['crypto_momentum']['enabled']:
            self.strategies['crypto_momentum'] = CryptoMomentum(
            instruments=instruments,
            historical_df=historical_df,
            simulation_start=start_date,
            vol_target=vol_target,
            portfolio_config={
                **trading_config,
                **strategies_config['crypto_momentum'],
            },
            timeframe=self.timeframe,
        )
        #Bollinger Mean Reversion
        if strategies_config['bollinger_reversion']['enabled']:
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

        # Dual Momentum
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

        logger.info(
        f"Initialized {len(self.strategies)} strategies: "
        f"{list(self.strategies.keys())}"
    )
        
    def run_backtests(self):
        """Run a backtest for every initialized strategy."""
        logger.info("Running backtests for all strategies...")

        for name, strategy in self.strategies.items():
            logger.info(f"Running backtest for {name}...")

            portfolio_df = strategy.run_simulation(debug=False)
            metrics = strategy.get_performance_metrics()

            self.results[name] = {
                'portfolio_df': portfolio_df,
                'metrics': metrics,
            }

            logger.info(f"{name} results:")
            for metric, value in metrics.items():
                logger.info(f"  {metric}: {value:.2f}")

    def save_results(self):
        """Persist portfolios and metrics to disk if config says so."""
        if not self.config['output']['save_results']:
            return
        
        output_dir = Path(self.config['output']['results_dir'])
        output_dir.mkdir(exist_ok=True)

        logger.info(f"Saving results to {output_dir}...")

        for name, result in self.results.items():
            # Per-strategy portfolio_df -> csv
            csv_path = output_dir / f"{name}_portfolio.csv"
            result['portfolio_df'].to_csv(csv_path)

            # Per-strategy metrics → JSON.
            metrics_path = output_dir / f"{name}_metrics.json"
            with open(metrics_path, 'w') as f:
                json.dump(result['metrics'], f, indent=2)

            logger.info(f"Saved {name} results")

        all_metrics = {
            name: result['metrics']
            for name, result in self.results.items()
        }

        combined_path = output_dir / "combined_metrics.json"
        with open(combined_path, 'w') as f:
            json.dump(all_metrics, f, indent=2)
        logger.info(f"Saved combined metrics")
    
    def print_summary(self):
        """Print a human-readable results table to stdout."""
        print("\n" + "=" * 60)
        print("BACKTEST RESULTS SUMMARY")
        print("=" * 60)

        for name, result in self.results.items():
            print(f"\n{name.upper()}:")
            print("-" * 40)

            metrics = result['metrics']
            print(f"Total Return:      {metrics['total_return']:.2f}%")
            print(f"Annual Return:     {metrics['annual_return']:.2f}%")
            print(f"Sharpe Ratio:      {metrics['sharpe_ratio']:.3f}")
            print(f"Sortino Ratio:     {metrics['sortino_ratio']:.3f}")
            print(f"Calmar Ratio:      {metrics['calmar_ratio']:.3f}")
            print(f"Max Drawdown:      {metrics['max_drawdown']:.2f}%")
            print(f"Annual Volatility: {metrics['annual_volatility']:.2f}%")

        print("\n" + "=" * 60)
    
    async def run_backtest_mode(self):
        """Run the full backtest workflow end-to-end."""
        logger.info("=" * 60)
        logger.info("BACKTEST MODE")
        logger.info("=" * 60) 

        # 1. Initialize broker (loads pickle, creates Hyperliquid in historical mode).
        await self.initialize_broker()

        # 2. Fetch historical data for all instruments via the broker.
        dfs_dict = await self.fetch_historical_data()

        # 3. Combine + add indicator columns
        historical_df = self.prepare_data(dfs_dict)

        # 4. Build all enabled strategies
        self.initialize_strategies(historical_df)

        # 5. Run backtest for each strategy
        self.run_backtests()

        # 6. Save results to disk if configured
        self.save_results()

        # 7. Close broker connections/sessions
        await self.broker.cleanup()

        logger.info("=" * 60)
        logger.info("BACKTEST COMPLETE")
        logger.info("=" * 60)

        # 8. Print summary table to stdout
        self.print_summary()


async def main():
        """Main entry point."""
        system = TradingSystem(config_path="config/config.json")
        await system.run_backtest_mode()

if __name__ == "__main__":
    asyncio.run(main())






