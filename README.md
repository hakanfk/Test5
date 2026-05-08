# Hyperliquid Quant System — From Scratch

A clean-slate rebuild of the parent project, written step-by-step for learning.

## Architecture (bottom-up)

```
utils/         pure functions: indicators, data prep
brokers/       abstract broker + Hyperliquid implementation
core/          AlphaStrategy base class (simulation loop, vol targeting)
strategies/    concrete strategies (momentum, bollinger, dual, funding arb)
risk/          portfolio-level risk manager
main.py        backtest orchestrator
live_trading.py paper/live runner
```

## Quickstart

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python main.py
```

## Build log

- [x] 1. Skeleton
- [ ] 2. utils/indicators.py
- [ ] 3. utils/data_utils.py
- [ ] 4. brokers/base.py
- [ ] 5. brokers/hyperliquid.py
- [ ] 6. core/alpha_base.py
- [ ] 7. strategies/crypto_momentum.py
- [ ] 8. strategies/bollinger.py
- [ ] 9. strategies/dual_momentum.py
- [ ] 10. strategies/funding_arbitrage.py
- [ ] 11. risk/risk_manager.py
- [ ] 12. main.py
- [ ] 13. live_trading.py
- [ ] 14. End-to-end verification
