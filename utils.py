import os
import time
import requests
import pandas as pd
from dotenv import load_dotenv
from datetime import datetime,timedelta
import io
import numpy as np

load_dotenv()

API_KEY = os.environ.get("ALPHAVANTAGE_API_KEY")

REQUESTS_PER_MIN = 75  
SLEEP_PER_CALL = 60 / REQUESTS_PER_MIN  

def fetch_alpha_vantage_csv(params: dict) -> pd.DataFrame:
    url = "https://www.alphavantage.co/query"
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    return df

def fetch_intraday_alpha(symbol: str, month: str, interval: str = "60min") -> pd.DataFrame:
    params = {
        "function": "TIME_SERIES_INTRADAY",
        "symbol": symbol,
        "interval": interval,
        # "outputsize": "full",
        "apikey": API_KEY,
        "datatype": "csv",
        "month": month,
    }
    df = fetch_alpha_vantage_csv(params)
    return df

def generate_time_windows(start_date: str, end_date: str, window_days: int = 5):
    fmt = "%Y%m%dT%H%M"
    start = datetime.strptime(start_date, fmt)
    end = datetime.strptime(end_date, fmt)
    windows = []
    while start < end:
        window_end = start + timedelta(days=window_days)
        if window_end > end:
            window_end = end
        windows.append((start.strftime(fmt), window_end.strftime(fmt)))
        start = window_end
    return windows


def fetch_nvidia_news_alpha(limit: int = 1000, time_from: str = None, time_to: str = None):
    params = {
        "function": "NEWS_SENTIMENT",
        "tickers": "NVDA",
        "limit": str(limit),
        "apikey": API_KEY,
        "time_from": time_from,
        "time_to": time_to,
        "sort": "EARLIEST",
    }
    url = "https://www.alphavantage.co/query"
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    news_json = resp.json()
    return news_json


def fetch_all_news_windows(windows, year: int):
    all_news = []
    for time_from, time_to in windows:
        print(f"Fetching news from {time_from} to {time_to}...")
        news = fetch_nvidia_news_alpha(time_from=time_from, time_to=time_to)
        all_news.append(news)
        time.sleep(SLEEP_PER_CALL)
    # os.makedirs("news", exist_ok=True)
    return all_news
        
def extract_nvda_info(feed_list):
    rows = []
    for item in feed_list:
        # Find NVDA ticker sentiment
        nvda_info = next((t for t in item.get("ticker_sentiment", []) if t.get("ticker") == "NVDA"), None)
        if nvda_info:
            rows.append(
                {
                    "title": item.get("title"),
                    "url": item.get("url"),
                    "time_published": item.get("time_published"),
                    "authors": item.get("authors"),
                    "summary": item.get("summary"),
                    "banner_image": item.get("banner_image"),
                    "source": item.get("source"),
                    "category_within_source": item.get("category_within_source"),
                    "source_domain": item.get("source_domain"),
                    "overall_sentiment_score": item.get("overall_sentiment_score"),
                    "overall_sentiment_label": item.get("overall_sentiment_label"),
                    "nvda_sentiment_score": nvda_info.get("ticker_sentiment_score"),
                    "nvda_sentiment_label": nvda_info.get("ticker_sentiment_label"),
                    "nvda_relevance_score": nvda_info.get("relevance_score"),
                }
            )
    return pd.DataFrame(rows)


def fetch_insider_transactions(symbol: str):
    params = {"function": "INSIDER_TRANSACTIONS", "symbol": symbol, "apikey": API_KEY}
    url = "https://www.alphavantage.co/query"
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    return data

def fetch_daily_alpha_adjusted(symbol: str) -> pd.DataFrame:
    params = {
        "function": "TIME_SERIES_DAILY_ADJUSTED",
        "symbol": symbol,
        # "outputsize": "full",
        "apikey": API_KEY,
        "datatype": "csv",
    }
    df = fetch_alpha_vantage_csv(params)
    return df


def filter_from_2020(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df[df["timestamp"] >= pd.Timestamp("2020-01-01")]
    return df


def filter_before_2025_07(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df[df["timestamp"] < pd.Timestamp("2025-07-01")]
    return df

def fix_stock_split_insider(df_insider, df_d):
    df = df_insider.copy()
    dates_to_adjust = df_d[df_d["split_coefficient"] != 1.0]
    for date, row in dates_to_adjust.iterrows():
        split_coeff = row["split_coefficient"]
        df.loc[: date - pd.Timedelta(1), "shares"] *= split_coeff
    return df

# def nvda_insider_preprocessing(price_D,nvda_insider):
#     nvda_insider["shares"] = nvda_insider["shares"].astype(float)
#     nvda_insider.index = nvda_insider["transaction_date"]
#     nvda_insider = nvda_insider.drop(columns=["transaction_date"])
#     nvda_insider = fix_stock_split_insider(nvda_insider, price_D)
#     action_map = {"A": 1, "D": -1}
#     nvda_insider["action_sign"] = nvda_insider["acquisition_or_disposal"].map(action_map)

#     # Calculate signed shares
#     nvda_insider["signed_shares"] = nvda_insider["shares"] * nvda_insider["action_sign"]

#     # Group by transaction_date and calculate sum of signed shares per day
#     daily_signed_shares = nvda_insider.groupby("transaction_date")["signed_shares"].sum()
#     # Shift daily values 3 days ahead and broadcast per-day to the hourly index
#     shifted = daily_signed_shares.copy()
#     # make sure the daily index is date-only; if it's already date-like, normalize is harmless
#     shifted.index = shifted.index.normalize() + pd.Timedelta(days=3)

#     # All calendar dates present in the hourly index
#     hourly_dates = nvda_1h_fixed.index.normalize()

#     # Reindex the shifted daily series/dataframe to the set of needed dates; fill missing days with 0
#     needed_dates = pd.Index(hourly_dates.unique()).sort_values()
#     shifted_by_date = shifted.reindex(needed_dates).fillna(0)

#     # Broadcast each date's value to every timestamp within that date
#     # Works for both Series and DataFrame:
#     shifted_hourly = shifted_by_date.loc[hourly_dates].set_axis(nvda_1h_fixed.index)
#     return daily_signed_shares



def nvda_news_preprocessing(nvda_news):
    nvda_news = nvda_news.drop_duplicates(
        subset=[
            "title",
            "url",
            "overall_sentiment_score",
            "nvda_sentiment_score",
            "nvda_relevance_score",
        ],
    )
    nvda_news["overall_sentiment_score"] = nvda_news["overall_sentiment_score"].astype(float)
    nvda_news["nvda_sentiment_score"] = nvda_news["nvda_sentiment_score"].astype(float)
    nvda_news["nvda_relevance_score"] = nvda_news["nvda_relevance_score"].astype(float)
    # nvda_news.loc[:, "overall_sentiment_score"] = nvda_news["overall_sentiment_score"].astype(float)
    # nvda_news.loc[:, "nvda_sentiment_score"] = nvda_news["nvda_sentiment_score"].astype(float)
    # nvda_news.loc[:, "nvda_relevance_score"] = nvda_news["nvda_relevance_score"].astype(float)

    numeric_cols = nvda_news.select_dtypes(include="number").columns
    nvda_news_agg = nvda_news[numeric_cols].resample("h").mean().reset_index()
    nvda_news_agg = nvda_news_agg.rename(columns={"time_published": "timestamp"})
    nvda_news_agg = nvda_news_agg.fillna(0.0)

    prepend_rows = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp("2022-03-03 04:00:00"), pd.Timestamp("2022-03-03 05:00:00")],
            "overall_sentiment_score": [0.0, 0.0],
            "nvda_sentiment_score": [0.0, 0.0],
            "nvda_relevance_score": [0.0, 0.0],
        }
    )

    nvda_news_agg = pd.concat([prepend_rows, nvda_news_agg], ignore_index=True)
    nvda_news_agg.index = nvda_news_agg["timestamp"]
    nvda_news_agg = nvda_news_agg.drop(columns=["timestamp"])
    nvda_news_agg = nvda_news_agg.tz_localize("UTC")
    return nvda_news_agg

def fix_extreme_wicks(df, window=100, mad_multiplier=3):
    df_fixed = df.copy()

    high_body = df_fixed["high"] - df_fixed[["open", "close"]].max(axis=1)
    low_body = df_fixed[["open", "close"]].min(axis=1) - df_fixed["low"]
    candle_range = df_fixed["high"] - df_fixed["low"]

    median_range = candle_range.rolling(window=window, min_periods=10).median()
    mad_range = candle_range.rolling(window=window, min_periods=10).apply(
        lambda x: np.median(np.abs(x - np.median(x))), raw=True
    )
    wick_threshold = median_range + mad_multiplier * mad_range

    too_high = high_body > wick_threshold
    too_low = low_body > wick_threshold

    df_fixed.loc[too_high, "high"] = df_fixed.loc[too_high, ["open", "close"]].max(axis=1) + wick_threshold[too_high]
    df_fixed.loc[too_low, "low"] = df_fixed.loc[too_low, ["open", "close"]].min(axis=1) - wick_threshold[too_low]

    return df_fixed

def clip_extreme_values_with_daily(df_h, df_d):
    # No candle in intraday can exceed the daily high or go below the daily low
    df_d_indexed = df_d.reindex(df_h.index, method="ffill")
    df_h_clipped = df_h.copy()
    df_h_clipped["high"] = np.minimum(df_h["high"], df_d_indexed["high"])
    df_h_clipped["low"] = np.maximum(df_h["low"], df_d_indexed["low"])
    df_h_clipped["open"] = np.clip(df_h["open"], df_h_clipped["low"], df_h_clipped["high"])
    df_h_clipped["close"] = np.clip(df_h["close"], df_h_clipped["low"], df_h_clipped["high"])
    return df_h_clipped

def fix_stock_split(df_d):
    df = df_d.copy()
    dates_to_adjust = df[df["split_coefficient"] != 1.0]
    for date, row in dates_to_adjust.iterrows():
        split_coeff = row["split_coefficient"]
        df.loc[: date - pd.Timedelta(1), ["open", "high", "low", "close"]] /= split_coeff
        df.loc[: date - pd.Timedelta(1), "volume"] *= split_coeff
    return df

def fix_low_greater_than_close(df):
    # new low = current min(open, close, high)
    df_fixed = df.copy()
    low_greater_than_close_indices = df_fixed["low"] > df_fixed["close"]
    df_fixed.loc[low_greater_than_close_indices, "low"] = df_fixed.loc[
        low_greater_than_close_indices, ["open", "close"]
    ].min(axis=1)
    return df_fixed

def fix_high_less_than_low(df):
    # new high = current max(open, close, low)
    df_fixed = df.copy()
    high_less_then_low_indices = df_fixed["high"] < df_fixed["low"]
    df_fixed.loc[high_less_then_low_indices, "high"] = df_fixed.loc[high_less_then_low_indices, ["open", "close"]].max(
        axis=1
    )
    return df_fixed

def fix_everything(df_h, df_d, window=5000, mad_multiplier=1.5):
    df_h_fixed = df_h.copy()
    df_h_fixed = clip_extreme_values_with_daily(df_h_fixed, fix_stock_split(df_d))
    df_h_fixed = fix_low_greater_than_close(df_h_fixed)
    df_h_fixed = fix_high_less_than_low(df_h_fixed)
    df_h_fixed = fix_extreme_wicks(df_h_fixed, window=window, mad_multiplier=mad_multiplier)
    return df_h_fixed

def fix_everything_except_clip_extreme_values(df_h, window=5000, mad_multiplier=1.5):
    df_h_fixed = df_h.copy()
    # Skip clip_extreme_values_with_daily
    df_h_fixed = fix_low_greater_than_close(df_h_fixed)
    df_h_fixed = fix_high_less_than_low(df_h_fixed)
    df_h_fixed = fix_extreme_wicks(df_h_fixed, window=window, mad_multiplier=mad_multiplier)
    return df_h_fixed

def flatten_windowed_data(X: pd.DataFrame, window_size: int) -> pd.DataFrame:
    X_windowed = []
    columns = X.columns
    for i in range(len(X) - window_size + 1):
        window = X.iloc[i : i + window_size][::-1].values.flatten()
        X_windowed.append(window)
    column_names = [f"{col}_t-{w}" for w in range(window_size) for col in columns]
    # preserve the timestamp index aligned with the end of each window
    index = X.index[window_size - 1 :]
    X_windowed_df = pd.DataFrame(X_windowed, columns=column_names, index=index)
    return X_windowed_df


def generate_column_names(base_cols, window_size):
    column_names = []
    for w in range(window_size):
        for col in base_cols:
            column_names.append(f"{col}_t-{w}")
    return column_names

def getData(window_size):
    window_size *= 2
    stock_tickers = [
        "NVDA",  # Main stock and 4 competitors
    ]

    # etf_tickers = [
    #     # "SPY",  # S&P 500 ETF, have some NVDA exposure about 7.84% right now
    #     # "DIA",  # Dow Jones Industrial Average ETF, about 2% NVDA exposure right now
    #     "IWM",  # Russell 2000 ETF (small cap stocks), no NVDA exposure
    # ]

    # tickers = stock_tickers + etf_tickers
    tickers = stock_tickers
    now = datetime.now()
    formatted_date = now.strftime("%Y-%m")
    ####### Get Price #####
    for ticker in tickers:
        print(f"Fetching 60min {ticker} data from Alpha Vantage")
        df_60min = fetch_intraday_alpha(ticker, month=formatted_date, interval="60min") 
        df_60min.index = pd.to_datetime(df_60min["timestamp"])
        df_60min = df_60min.drop(columns=["timestamp"])
        df_60min = df_60min.sort_index()
        # all_price_hour.append(df_60min) # Convert time to UTC
        
        time.sleep(SLEEP_PER_CALL)
        df_1d_adj = fetch_daily_alpha_adjusted(ticker)
        # print(df_1d_adj)
        df_1d_adj.index = pd.to_datetime(df_1d_adj["timestamp"])
        df_1d_adj = df_1d_adj.drop(columns=["timestamp"])
        df_1d_adj = df_1d_adj.sort_index()
        # all_price_daily.append(df_1d_adj) 
        if ticker in stock_tickers:
            fix_price = fix_everything(df_60min,df_1d_adj)
        else:
            fix_price = fix_everything_except_clip_extreme_values(df_60min)
            
        fix_price.columns = [f"{ticker.lower()}_{col}" for col in fix_price.columns]
        
        if ticker == "NVDA":
            final_df = fix_price.copy()
        else:
            final_df = final_df.join(fix_price, how="left")
        
    ###### Get News #######
    # five_days_ago = now - timedelta(days=window_size)
    # now_str = now.strftime("%Y%m%dT%H%M")
    # five_days_ago_str = five_days_ago.strftime("%Y%m%dT%H%M")

    # windows = generate_time_windows(five_days_ago_str, now_str, window_days=5)
    # temp = fetch_all_news_windows(windows, now.year)
    # df_chunks = []

    # for i in temp:
    #     feed_list = i.get("feed", [])
    #     nvda_news = extract_nvda_info(feed_list)
    #     df_chunks.append(nvda_news)
    # nvda_news = pd.concat(df_chunks, ignore_index=True)
    # nvda_news.index = pd.to_datetime(nvda_news["time_published"], format="%Y%m%dT%H%M%S")
    # nvda_news = nvda_news.drop(columns=["time_published"])
    # nvda_news = nvda_news.sort_index()
    # nvda_news_agg = nvda_news_preprocessing(nvda_news)
    final_df = final_df.tz_localize("America/New_York").tz_convert("UTC")

    # final_df = final_df.join(nvda_news_agg, how="left")

    # nvda_news_agg

    ###### Get Insiders ######
    # nvda_insiders = fetch_insider_transactions("NVDA")
    # nvda_insiders_df = pd.DataFrame(nvda_insiders["data"])
    # nvda_insiders_df["transaction_date"] = pd.to_datetime(nvda_insiders_df["transaction_date"])

    # nvda_insiders_df = nvda_insiders_df.sort_values(by="transaction_date").reset_index(drop=True)
    # nvda_insiders_df = nvda_insider_preprocessing(df_1d_adj,nvda_insiders_df)

    return final_df