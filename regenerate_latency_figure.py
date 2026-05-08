"""
Regenerate fig6_http_vs_ws_latency.png from real measurements.

Intended workflow:
  1. Run a smoke test in HTTP mode and save its state file:
        python test_mainnet_smoke.py --mainnet --symbols BTC ETH \
            --usd 25 --cycles 3
        cp state/live_state.json state/smoke_http.json

  2. Run the same smoke test with --ws and save it under a different name:
        python test_mainnet_smoke.py --mainnet --symbols BTC ETH \
            --usd 25 --cycles 3 --ws
        cp state/live_state.json state/smoke_ws.json

  3. Rebuild the figure with your real numbers:
        python regenerate_latency_figure.py state/smoke_http.json state/smoke_ws.json

The script reads each file's `metrics` block and rebuilds
`../rapport3_figures/fig6_http_vs_ws_latency.png` with the same layout
as the illustrative version, but with the actual measured means and p95s.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt


def load_metrics(path: Path) -> dict:
    """Pull the metrics block out of a smoke-test state file."""
    with open(path) as f:
        state = json.load(f)
    metrics = state.get("metrics", {})
    if not metrics:
        raise RuntimeError(
            f"{path} has no 'metrics' block.  Make sure you ran "
            f"test_mainnet_smoke.py with the metrics-enabled version."
        )
    return metrics


def get_ms(metrics: dict, key: str, stat: str) -> float | None:
    """Return a metric stat (mean / p95 / etc.) in milliseconds, or None."""
    rec = metrics.get(key)
    if not rec or not rec.get("window"):
        return None
    return rec[stat] * 1000


def breakdown(metrics: dict, mode: str, stat: str) -> dict:
    """Three-way split of where time is spent for one mode."""
    if mode == "http":
        price = get_ms(metrics, "price_lookup.http", stat) or 0.0
    else:
        price = get_ms(metrics, "price_lookup.ws", stat) or 0.0
    order = get_ms(metrics, "order.place_market", stat) or 0.0
    # Sizing is dominated by a few divisions — we don't measure it
    # separately; assume ~0.5 ms (conservative).
    sizing = 0.5
    return {
        "Lookup prix":      price,
        "Calcul taille":    sizing,
        "Soumission ordre": order,
    }


def stacked_bar(ax, http_data, ws_data, title):
    categories = list(http_data.keys())
    colors = {
        "Lookup prix":      "#1f77b4",
        "Calcul taille":    "#9c9c9c",
        "Soumission ordre": "#ff7f0e",
    }
    modes = ["HTTP polling", "WebSocket"]
    bottom_http = 0.0
    bottom_ws = 0.0
    for cat in categories:
        h = http_data[cat]
        w = ws_data[cat]
        ax.bar(modes, [h, w], bottom=[bottom_http, bottom_ws],
               label=cat, color=colors[cat],
               edgecolor="black", linewidth=0.4)
        bottom_http += h
        bottom_ws += w
    total_http = sum(http_data.values())
    total_ws = sum(ws_data.values())
    ax.text(0, total_http + max(total_http, 10) * 0.03,
            f"{total_http:.0f} ms", ha="center",
            fontweight="bold", fontsize=11)
    ax.text(1, total_ws + max(total_ws, 10) * 0.03,
            f"{total_ws:.0f} ms", ha="center",
            fontweight="bold", fontsize=11)
    if total_http > 0:
        savings = total_http - total_ws
        pct = savings / total_http * 100
        # Sign convention: positive savings → WS is faster, label as a
        # reduction (red minus); negative savings → WS is slower, label as
        # a regression.
        if savings >= 0:
            label = f"Économie\n{savings:.0f} ms\n(−{abs(pct):.0f} %)"
            color, fc = "#2ca02c", "#e8f5e9"  # green
        else:
            label = f"Surcoût\n+{-savings:.0f} ms\n(+{abs(pct):.0f} %)"
            color, fc = "#c00000", "#fdecea"  # red
        ax.annotate(
            label,
            xy=(0.5, (total_http + total_ws) / 2),
            ha="center", va="center", fontsize=10,
            color=color, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.4", fc=fc, ec=color, lw=1.2),
        )
    ax.set_title(title, fontsize=11)
    ax.set_ylabel("Latence cumulée (ms)")
    ax.set_ylim(0, max(total_http, total_ws) * 1.25 if max(total_http, total_ws) else 10)


def main(http_state: Path, ws_state: Path, out_path: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25,
    })

    m_http = load_metrics(http_state)
    m_ws = load_metrics(ws_state)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), sharey=False)

    stacked_bar(
        ax1,
        breakdown(m_http, "http", "mean"),
        breakdown(m_ws, "ws", "mean"),
        "Latence Moyenne — Signal → Soumission",
    )
    stacked_bar(
        ax2,
        breakdown(m_http, "http", "p95"),
        breakdown(m_ws, "ws", "p95"),
        "Latence p95 — Signal → Soumission",
    )

    handles = [
        plt.Rectangle((0, 0), 1, 1, color="#1f77b4"),
        plt.Rectangle((0, 0), 1, 1, color="#9c9c9c"),
        plt.Rectangle((0, 0), 1, 1, color="#ff7f0e"),
    ]
    fig.legend(handles, ["Lookup prix", "Calcul taille", "Soumission ordre"],
               loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.04), frameon=False)

    fig.suptitle(
        "Décomposition de la Latence d'Exécution — HTTP Polling vs WebSocket\n"
        f"(mesures empiriques : {http_state.name} vs {ws_state.name})",
        fontsize=12, y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(
            "Usage: python regenerate_latency_figure.py "
            "<http_state.json> <ws_state.json>",
            file=sys.stderr,
        )
        sys.exit(1)
    main(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        Path("../rapport3_figures/fig6_http_vs_ws_latency.png"),
    )
