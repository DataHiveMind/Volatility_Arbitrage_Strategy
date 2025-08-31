import backtrader as bt   


class Backtesting(bt.Strategy):
    def __init__(self):
        pass
    
    def backtest_vectorized(self, prices, signals):
        returns = prices.pct_change().shift(-1) 
        strat_returns = signals.shift(1)* returns
        cumulative_returns = (1 + strat_returns).cumprod()
        return cumulative_returns
    
    def rolling_backtest(self, prices, strategy_fn, window= 252):
        results= []
        
        for start in range(0, len(prices) - window):
            end = start + window
            window_data = prices[start:end]
            result = strategy_fn(window_data)
            results.append(result)
        return results