"""
Side-by-side comparison: raw signal vs. vol-targeted signal.

Per (strategy, instrument), overlays two equity curves:
  - RAW         — signal in [-1, +1] used directly as position fraction.
                  No safeguards.
  - SAFEGUARDED — signal scaled by (vol_target / annualized_per_asset_vol),
                  the same vol-targeting AlphaStrategy applies internally.

Both run on single instruments (BTC, ETH) so we can see what the safeguard
actually does to per-asset equity.  Backtest's RiskManager is NOT involved
in either case — that class only runs in live trading.

Run from the from_scratch/ directory:
    python test_safeguards_comparison.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils.data_loader import load_ohlcv_pickle
from utils.data_utils import combine_ohlcv_dfs, extend_dataframe


def naive_raw(strategy, instrument: str, df, start_capital=10000.0,
              leverage_cap=None) -> pd.Series:
    """Signal-as-fraction; no safeguards."""
    capital = start_capital
    equity = []
    prev_signal = 0.0
    ret_col = f'{instrument} % ret'

    for date in df.index:
        ret = df.loc[date, ret_col]
        if pd.notna(ret) and ret != 0:
            capital *= (1.0 + prev_signal * ret)
        equity.append(capital)

        sig = strategy.compute_forecasts(date, [instrument]).get(instrument, 0.0)
        if pd.isna(sig):
            sig = 0.0
        prev_signal = float(sig)
        if leverage_cap is not None:
            prev_signal = max(-leverage_cap, min(leverage_cap, prev_signal))

    return pd.Series(equity, index=df.index)


def naive_voltargeted(strategy, instrument: str, df,
                      vol_target=0.20, start_capital=10000.0,
                      leverage_cap=10.0) -> pd.Series:
    """
    Signal scaled by vol_target / annualized_asset_vol.
    Mirrors AlphaStrategy's per-asset vol-targeting step (the bit that
    most matters for taming drawdowns).
    """
    capital = start_capital
    equity = []
    prev_position_frac = 0.0
    ret_col = f'{instrument} % ret'
    vol_col = f'{instrument} % ret vol'

    for date in df.index:
        ret = df.loc[date, ret_col]
        if pd.notna(ret) and ret != 0:
            capital *= (1.0 + prev_position_frac * ret)
        equity.append(capital)

        sig = strategy.compute_forecasts(date, [instrument]).get(instrument, 0.0)
        if pd.isna(sig):
            sig = 0.0

        bar_vol = df.loc[date, vol_col]
        if pd.notna(bar_vol) and bar_vol > 0:
            ann_vol = bar_vol * np.sqrt(365)
            target_frac = float(sig) * vol_target / ann_vol
        else:
            target_frac = 0.0

        # Apply leverage cap.
        target_frac = max(-leverage_cap, min(leverage_cap, target_frac))
        prev_position_frac = target_frac

    return pd.Series(equity, index=df.index)


def stats(equity: pd.Series, start=10000.0):
    final_pct = (equity.iloc[-1] / start - 1) * 100
    max_dd_pct = ((equity / equity.cummax() - 1) * 100).min()
    ann_vol_pct = equity.pct_change().std() * np.sqrt(365) * 100
    return final_pct, max_dd_pct, ann_vol_pct


def main():
    instruments = ['BTC', 'ETH']

    raw = load_ohlcv_pickle('ohlcvs.pickle', instruments)
    combined = combine_ohlcv_dfs(raw)
    extended = extend_dataframe(instruments, combined, vol_window=30)
    extended = extended.loc['2023-01-01':'2024-12-31']

    from strategies.crypto_momentum import CryptoMomentum
    from strategies.bollinger import bollingerMeanReversion

    strategy_classes = {
        'crypto_momentum':     CryptoMomentum,
        'bollinger_reversion': bollingerMeanReversion,
    }

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(
        "Per-instrument comparison: RAW signal vs. VOL-TARGETED signal",
        fontsize=14, fontweight='bold',
    )

    for col, (strat_name, StrategyCls) in enumerate(strategy_classes.items()):
        # Build the strategy once per class; pre-compute indicators.
        strat = StrategyCls(
            instruments=instruments,
            historical_df=extended.copy(),
            simulation_start='2023-01-01',
            vol_target=0.20,
            portfolio_config={},
        )
        strat.pre_compute(extended.index)

        for row, inst in enumerate(['BTC', 'ETH']):
            ax = axes[row, col]

            # Raw — no safeguards.
            eq_raw = naive_raw(strat, inst, strat.historical_df)
            r_total, r_dd, r_vol = stats(eq_raw)

            # With vol-targeting + leverage cap.
            eq_safe = naive_voltargeted(strat, inst, strat.historical_df,
                                        vol_target=0.20, leverage_cap=10.0)
            s_total, s_dd, s_vol = stats(eq_safe)

            ax.plot(eq_raw.index, eq_raw, color='#d62728',
                    linewidth=1.4, alpha=0.8,
                    label=f'RAW       (Total {r_total:+.1f}%, DD {r_dd:.1f}%, Vol {r_vol:.1f}%)')
            ax.plot(eq_safe.index, eq_safe, color='#1f77b4',
                    linewidth=1.4,
                    label=f'VOL-TARG  (Total {s_total:+.1f}%, DD {s_dd:.1f}%, Vol {s_vol:.1f}%)')
            ax.axhline(10000, color='gray', linestyle='--', alpha=0.5)
            ax.set_title(f"{strat_name}  on  {inst}", fontsize=11)
            ax.set_ylabel('Capital ($)')
            ax.legend(loc='best', fontsize=8)
            ax.grid(alpha=0.3)

    plt.tight_layout()
    out = Path('results/safeguards_comparison.png')
    out.parent.mkdir(exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print(f"Saved {out}")

    try:
        plt.show()
    except Exception:
        pass


if __name__ == '__main__':
    main()
