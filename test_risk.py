# test_risk.py
from risk.risk_manager import RiskManager, RiskLevel

rm = RiskManager(config={
    'max_drawdown': 0.20,
    'daily_loss_limit': 0.05,
    'position_size_limit': 0.20,
    'max_slippage_bps': 50,
})

# Walk equity down through the levels.
for eq in [10_000, 9_000, 8_500, 8_400, 8_000]:
    rm.update_equity(eq)
    print(f"  equity=${eq}, level={rm.risk_level.value}, shutdown={rm.is_shutdown}")

# Try a signal in shutdown state.
ok, reason, sig = rm.evaluate_signal({'BTC': 0.1}, {})
print(f"approved={ok}, reason={reason}")

print(rm.get_statistics())