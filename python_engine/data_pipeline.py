"""
python_engine/data_pipeline.py

Purpose: This script is for data fetching and cleaning 
"""
import numpy as np
import pandas as pd    
import yfinance as yf   


def download_raw_data(ticker: str, start : str, 
                    end: str, directory : str = 'data/raw') -> pd.DataFrame:
    
    data = yf.download(ticker, start = start, end = end)
    if data is not None:
        data.to_csv(f"{directory}/{ticker}.csv")
        return data
    else:
        print("DataFrame is Empty, Try again")
        return pd.DataFrame()

def clean_market_data(data: pd.DataFrame,
                    name : str, 
                    z_thresh: float = 3.0, 
                    directory: str = "data/processed") -> pd.DataFrame:
    
    if data is not None:
        # Drop NaNs
        data.dropna(inplace = True)
    
        # Drop duplicates rows
        data.drop_duplicates(inplace = True)
    
        # Remove outliers using z-score
        def filter_outliers(df, z_thresh=3.0, cols=None):
            df = df.copy()
            if cols is None:
                cols = df.select_dtypes(include=np.number).columns
            z_scores = np.abs((df[cols] - df[cols].mean()) / df[cols].std())
            return df[(z_scores < z_thresh).all(axis=1)]

        data = filter_outliers(data)
    
        data.to_csv(f"{directory}/cleaned_{name}_data.csv")
        return data
    else:
        print("DataFrame is Empty, Try again")
        return pd.DataFrame()


def technical_indictor(data: pd.DataFrame, 
                    short : int, long: int)-> pd.DataFrame:
    
    if data is not None:
        # Simple Moving Averages
        data[f"SMA_{short}"] = data["Close"].rolling(window = short).mean()
        data[f"SMA_{long}"] = data["Close"].rolling(window = long).mean()
        
        # Exponential Moving Averages
        data[f"EMA_{short}"] = data["Close"].ewm(span = short, adjust = False).mean()
        data[f"EMA_{long}"] = data["Close"].ewm(span = short, adjust = False).mean()
        
        return data
    else:
        print("DataFrame is Empty, Try again")
        return pd.DataFrame()






if __name__ == "__main__":
    portfolio = ["AAPL", "MSFT", "META", "AMZN", "IBM", "GOOG", "TSLA"]
    for i in portfolio:
        data = download_raw_data(i, "2014-01-01", "2024-01-01")
        data = clean_market_data(data, i)
        data = technical_indictor(data, 25, 50)
        data.head(10)