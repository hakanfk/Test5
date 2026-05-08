# test_bollinger.py
from utils.data_loader import load_ohlcv_pickle
from utils.data_utils import combine_ohlcv_dfs, extend_dataframe
from strategies.bollinger import bollingerMeanReversion

raw = load_ohlcv_pickle("ohlcvs.pickle", ["BTC", "ETH", "SOL"])
combined = combine_ohlcv_dfs(raw)
extended = extend_dataframe(["BTC", "ETH", "SOL"], combined, vol_window=30)

strat = bollingerMeanReversion(
    instruments=["BTC", "ETH", "SOL"],
    historical_df=extended,
    simulation_start="2021-01-01",
    vol_target=0.20,
)
df = strat.run_simulation(debug=False)
print(f"Final capital: ${df['capital'].iloc[-1]:,.2f}")
print(f"Total return:  {(df['cum_ret'].iloc[-1]-1)*100:.2f}%")
print(f"Max drawdown:  {df['drawdown'].min()*100:.2f}%")