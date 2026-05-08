"""
Raw-signal trading test — no risk manager, no vol targeting, no leverage cap,
no inertia.  Per instrument (BTC and ETH) so we can see what each strategy's
raw signal would do if you just took it at face value.

Treats each strategy's compute_forecasts() output as a *position fraction*
in [-1, +1].  PnL evolves as:

    capital_{t+1} = capital_t * (1 + signal_t * return_{t+1})

That's "yesterday's signal × today's return" — no lookahead, no infrastructure.
Useful for understanding the raw alpha each strategy provides on each asset,
isolated from the safeguards the production loop normally applies on top.

Run from the from_scratch/ directory:
    python test_raw_signals.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from utils.data_loader import load_ohlcv_pickle
from utils.data_utils import combine_ohlcv_dfs, extend_dataframe


def naive_signal_trader(strategy, instrument: str, historical_df,
                        start_capital: float = 10000.0) -> pd.Series:
    """
    Walk every bar; signal_t × return_{t+1} compounds capital.

    Returns the equity curve as a pd.Series indexed by date.
    """
    capital = start_capital
    equity = []
    prev_signal = 0.0
    ret_col = f'{instrument} % ret'

    for date in historical_df.index:
        # 1. Realize PnL from yesterday's signal × today's return.
        ret = historical_df.loc[date, ret_col]
        if pd.notna(ret) and ret != 0:
            capital *= (1.0 + prev_signal * ret)
        equity.append(capital)

        # 2. Compute today's signal for tomorrow's PnL.
        forecasts = strategy.compute_forecasts(date, [instrument])
        sig = forecasts.get(instrument, 0.0)
        if pd.isna(sig):
            sig = 0.0
        prev_signal = float(sig)

    return pd.Series(equity, index=historical_df.index, name=f'{instrument}_naive')


def main():
    instruments = ['BTC', 'ETH']

    # Same data prep as main.py does for the backtest.
    raw = load_ohlcv_pickle('ohlcvs.pickle', instruments)
    combined = combine_ohlcv_dfs(raw)
    extended = extend_dataframe(instruments, combined, vol_window=30)

    # Match main.py's backtest window for a like-for-like comparison.
    extended = extended.loc['2023-01-01':'2024-12-31']

    # Lazy imports — match the class names actually defined in your files.
    from strategies.crypto_momentum import CryptoMomentum
    from strategies.bollinger import bollingerMeanReversion

    strategy_classes = {
        'crypto_momentum':    CryptoMomentum,
        'bollinger_reversion': bollingerMeanReversion,
    }

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        "Raw-signal trades — no risk manager / vol target / inertia / leverage cap",
        fontsize=14, fontweight='bold',
    )

    for col, (strat_name, StrategyCls) in enumerate(strategy_classes.items()):
        # One strategy instance per class — pre_compute once.
        strat = StrategyCls(
            instruments=instruments,
            historical_df=extended.copy(),
            simulation_start='2023-01-01',
            vol_target=0.20,
            portfolio_config={},
        )
        strat.pre_compute(extended.index)

        for row, inst in enumerate(['BTC', 'ETH']):
            equity = naive_signal_trader(strat, inst, strat.historical_df)

            final_pct = (equity.iloc[-1] / 10000 - 1) * 100
            max_dd_pct = ((equity / equity.cummax() - 1) * 100).min()
            ann_vol_pct = equity.pct_change().std() * (365 ** 0.5) * 100

            ax = axes[row, col]
            color = '#1f77b4' if strat_name == 'crypto_momentum' else '#ff7f0e'
            ax.plot(equity.index, equity, linewidth=1.5, color=color)
            ax.axhline(10000, color='gray', linestyle='--', alpha=0.5,
                       label='start')
            ax.set_title(
                f"{strat_name} on {inst}\n"
                f"Total: {final_pct:+.1f}%   "
                f"Max DD: {max_dd_pct:.1f}%   "
                f"Vol: {ann_vol_pct:.1f}%"
            )
            ax.set_ylabel('Capital ($)')
            ax.legend(loc='best', fontsize=9)
            ax.grid(alpha=0.3)

    plt.tight_layout()
    out = Path('results/raw_signal_test.png')
    out.parent.mkdir(exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print(f"Saved {out}")

    try:
        plt.show()
    except Exception:
        pass


if __name__ == '__main__':
    main()
