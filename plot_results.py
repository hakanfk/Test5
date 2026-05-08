"""
Plot backtest results for inclusion in a report.

Reads results/{strategy}_portfolio.csv and results/combined_metrics.json
that main.py writes, plus the raw OHLCV pickle for asset-price context,
and produces a six-panel figure saved to results/backtest_plots.png.

Run from from_scratch/:
    python plot_results.py
"""

from pathlib import Path
import json

import matplotlib.pyplot as plt
import pandas as pd

from utils.data_loader import load_ohlcv_pickle


# Stable colors per strategy.
COLORS = {
    'crypto_momentum':     '#1f77b4',   # blue
    'bollinger_reversion': '#ff7f0e',   # orange
    'dual_momentum':       '#2ca02c',   # green
    'funding_arbitrage':   '#d62728',   # red
    'random_noise':        '#9467bd',   # purple
}


def load_results(results_dir: Path):
    """Read combined metrics JSON and per-strategy portfolio CSVs."""
    metrics_path = results_dir / 'combined_metrics.json'
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"No combined_metrics.json in {results_dir}. "
            "Run main.py first to generate backtest results."
        )
    with open(metrics_path) as f:
        all_metrics = json.load(f)

    portfolios = {}
    for name in all_metrics:
        csv = results_dir / f'{name}_portfolio.csv'
        if csv.exists():
            df = pd.read_csv(csv, index_col=0, parse_dates=True)
            portfolios[name] = df

    return portfolios, all_metrics


# --------------------------------------------------------------------- panels

def plot_equity_curves(ax, portfolios):
    for name, df in portfolios.items():
        ax.plot(df.index, df['capital'],
                label=name, color=COLORS.get(name), linewidth=1.5)
    ax.axhline(10000, color='gray', linestyle='--', alpha=0.5,
               label='starting capital')
    ax.set_title('Equity (cash + realized PnL)')
    ax.set_ylabel('Capital ($)')
    ax.legend(loc='best', fontsize=9)
    ax.grid(alpha=0.3)


def plot_cumulative_returns(ax, portfolios):
    for name, df in portfolios.items():
        ax.plot(df.index, df['cum_ret'],
                label=name, color=COLORS.get(name), linewidth=1.5)
    ax.axhline(1.0, color='gray', linestyle='--', alpha=0.5,
               label='breakeven')
    ax.set_title('Cumulative return (compounded)')
    ax.set_ylabel('Growth factor')
    ax.legend(loc='best', fontsize=9)
    ax.grid(alpha=0.3)


def plot_drawdowns(ax, portfolios):
    for name, df in portfolios.items():
        ax.fill_between(df.index, df['drawdown'] * 100, 0,
                        color=COLORS.get(name), alpha=0.4, label=name)
    ax.set_title('Drawdown from running peak')
    ax.set_ylabel('Drawdown (%)')
    ax.legend(loc='best', fontsize=9)
    ax.grid(alpha=0.3)


def plot_leverage(ax, portfolios):
    for name, df in portfolios.items():
        ax.plot(df.index, df['leverage'],
                label=name, color=COLORS.get(name), linewidth=1.0, alpha=0.8)
    ax.set_title('Gross leverage (nominal / capital)')
    ax.set_ylabel('Leverage')
    ax.legend(loc='best', fontsize=9)
    ax.grid(alpha=0.3)


def plot_asset_prices(ax, instruments, pickle_path):
    """Normalize each asset to 100 at its first observation."""
    raw = load_ohlcv_pickle(pickle_path, instruments)
    for sym, df in raw.items():
        norm = df['close'] / df['close'].iloc[0] * 100
        ax.plot(norm.index, norm, label=sym, linewidth=1.2)
    ax.set_title('Underlying assets (normalized to 100)')
    ax.set_ylabel('Price (rebased)')
    ax.legend(loc='best', fontsize=9)
    ax.grid(alpha=0.3)


def plot_metrics_bars(ax, all_metrics):
    """Risk-adjusted return metrics, side-by-side."""
    metric_keys = ['sharpe_ratio', 'sortino_ratio', 'calmar_ratio']
    strategies = list(all_metrics.keys())
    width = 0.25

    for i, key in enumerate(metric_keys):
        vals = [all_metrics[s].get(key, 0) for s in strategies]
        xs = [j + i * width for j in range(len(strategies))]
        ax.bar(xs, vals, width, label=key.replace('_', ' ').title())

    ax.set_xticks([j + width for j in range(len(strategies))])
    ax.set_xticklabels(strategies, rotation=15, ha='right')
    ax.set_title('Risk-adjusted return metrics')
    ax.axhline(0, color='gray', linestyle='-', alpha=0.5)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, axis='y')


# --------------------------------------------------------------------- runner

def main():
    results_dir = Path('results')
    portfolios, all_metrics = load_results(results_dir)

    if not portfolios:
        raise SystemExit("No strategy CSVs found in results/.")

    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    fig.suptitle('Backtest Results', fontsize=16, fontweight='bold')

    plot_equity_curves(axes[0, 0], portfolios)
    plot_cumulative_returns(axes[0, 1], portfolios)
    plot_drawdowns(axes[1, 0], portfolios)
    plot_leverage(axes[1, 1], portfolios)
    plot_asset_prices(axes[2, 0], ['BTC', 'ETH', 'SOL'], 'ohlcvs.pickle')
    plot_metrics_bars(axes[2, 1], all_metrics)

    plt.tight_layout()
    out_path = results_dir / 'backtest_plots.png'
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved {out_path}")

    # Try to display interactively; ignore if no display available.
    try:
        plt.show()
    except Exception:
        pass


if __name__ == '__main__':
    main()
