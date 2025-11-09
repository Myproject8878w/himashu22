#!/usr/bin/env python
# coding: utf-8

# In[1]:


get_ipython().system('pip install python-binance pandas numpy tqdm')


# In[ ]:


"""
Binance 4H Golden/Death Cross Scanner (Hardcoded Keys)
- Scans ONLY for 50/200 EMA Golden/Death crosses on the 4H timeframe.
- API keys are hardcoded for immediate use.
"""

import os
import time
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from binance.client import Client
from tqdm import tqdm

# -------------------- CONFIG --------------------
SHORT_WINDOW = 50
LONG_WINDOW = 200
TIMEFRAME = Client.KLINE_INTERVAL_4HOUR
LOOKBACK_DAYS = 5
CANDLE_FETCH_LIMIT = 1000
QUOTE_ASSET = "USDT"
RATE_LIMIT_SLEEP = 0.18
OUTPUT_CSV = "ema_crossover_4H_results.csv"

# -------------------- API KEYS --------------------
# WARNING: Keep this file secure. Hardcoded keys can be risky if shared.
api_key = "5PJMeT3qiP9vGkgDuF3aoQ5954JUPq4S1TxjhWAVDSfgI1fUPdSdFMCYqqpDWaYq"
api_secret = "sfgYmR93LHbt2qXwfCzIyeKMNh56EPJAFa8eyENHdOPeMDM7srxEgCeOszQm9hqG"

# -------------------- API CLIENT --------------------
try:
    client = Client(api_key, api_secret)
    # Test connection
    client.get_account() 
    print("Binance API connection successful.")
except Exception as e:
    print(f"Error connecting to Binance with provided hardcoded API keys: {e}")
    print("Please check the keys in the script and try again.")
    exit()

# -------------------- HELPERS --------------------

def klines_to_df(klines):
    """Converts Binance kline data to a pandas DataFrame."""
    df = pd.DataFrame(klines, columns=[
        'open_time', 'open', 'high', 'low', 'close', 'volume',
        'close_time', 'quote_asset_volume', 'num_trades', 'taker_buy_base',
        'taker_buy_quote', 'ignore'
    ])
    df['open_time'] = pd.to_datetime(df['open_time'], unit='ms')
    df['close_time'] = pd.to_datetime(df['close_time'], unit='ms')
    df[['open','high','low','close','volume']] = df[['open','high','low','close','volume']].astype(float)
    return df


def interpolate_crossover_time(prev_row, curr_row):
    """Estimate exact crossover time between two candles using linear interpolation."""
    t1, t2 = prev_row['close_time'], curr_row['close_time']
    d1 = prev_row['ema_short'] - prev_row['ema_long']
    d2 = curr_row['ema_short'] - curr_row['ema_long']
    if d1 == d2:
        return t2
    ratio = abs(d1) / (abs(d1) + abs(d2))
    cross_time = t1 + (t2 - t1) * ratio
    return cross_time


def detect_precise_crosses(df, short_window=SHORT_WINDOW, long_window=LONG_WINDOW, lookback_candles=None):
    """
    Calculates EMAs and detects precise crossovers.
    Returns the DataFrame with EMA columns AND the list of crosses.
    """
    if len(df) < long_window + 2:
        return [], df

    df = df.copy()
    df['ema_short'] = df['close'].ewm(span=short_window, adjust=False).mean()
    df['ema_long'] = df['close'].ewm(span=long_window, adjust=False).mean()

    crosses = []
    for i in range(1, len(df)):
        prev = df.iloc[i-1]
        curr = df.iloc[i]
        diff_prev = prev['ema_short'] - prev['ema_long']
        diff_curr = curr['ema_short'] - curr['ema_long']

        if diff_prev < 0 and diff_curr > 0:
            ctime = interpolate_crossover_time(prev, curr)
            crosses.append({'type': 'golden', 'event_time': ctime})
        elif diff_prev > 0 and diff_curr < 0:
            ctime = interpolate_crossover_time(prev, curr)
            crosses.append({'type': 'death', 'event_time': ctime})

    if lookback_candles is not None:
        cutoff_time = df['close_time'].iloc[-lookback_candles]
        crosses = [c for c in crosses if c['event_time'] >= cutoff_time]

    return crosses, df

# -------------------- MAIN LOGIC --------------------
def main():
    print("Fetching Binance symbols...")
    try:
        exchange_info = client.get_exchange_info()
        symbols = [s['symbol'] for s in exchange_info['symbols'] if s['status'] == 'TRADING' and s['isSpotTradingAllowed']]
        symbols = [s for s in symbols if s.endswith(QUOTE_ASSET)]
        print(f"Scanning {len(symbols)} {QUOTE_ASSET}-based pairs on 4H timeframe...")
    except Exception as e:
        print(f"Error fetching symbols: {e}")
        return

    # Calculate lookback for 4H candles (6 candles per day)
    candles_per_day = 24 // 4
    lookback_candles = LOOKBACK_DAYS * candles_per_day
    print(f"Looking back {LOOKBACK_DAYS} days ({lookback_candles} candles).")

    results = []

    for symbol in tqdm(symbols, desc='Scanning 4H'):
        try:
            klines = client.get_klines(symbol=symbol, interval=TIMEFRAME, limit=CANDLE_FETCH_LIMIT)
            time.sleep(RATE_LIMIT_SLEEP)
            
            if not klines or len(klines) < LONG_WINDOW + 2:
                continue
            
            df = klines_to_df(klines)
            
            crosses, df = detect_precise_crosses(df, SHORT_WINDOW, LONG_WINDOW, lookback_candles)

            if crosses:
                last_cross = crosses[-1]
                
                results.append({
                    'symbol': symbol,
                    'cross_type': last_cross['type'],
                    'event_time': last_cross['event_time'],
                    'last_close': df['close'].iloc[-1],
                    'ema_short': df['ema_short'].iloc[-1],
                    'ema_long': df['ema_long'].iloc[-1]
                })

        except Exception as e:
            # print(f"\nError processing {symbol}: {e}")
            time.sleep(0.5)

    # -------------------- RESULTS --------------------
    if results:
        res_df = pd.DataFrame(results)
        res_df['event_time'] = pd.to_datetime(res_df['event_time'])
        res_df.sort_values(['event_time'], ascending=False, inplace=True)
        res_df.to_csv(OUTPUT_CSV, index=False)
        
        print(f"\n✅ Found {len(res_df)} EMA crossovers in last {LOOKBACK_DAYS} days. Saved to {OUTPUT_CSV}")
        
        print("\n--- Recent Crossovers (4H) ---")
        display_df = res_df[['symbol', 'cross_type', 'event_time']]
        print(display_df.head(20).to_string(index=False))

    else:
        print(f"\nNo EMA crossovers found in last {LOOKBACK_DAYS} days.")

    print("\nScan complete.")

if __name__ == "__main__":
    main()


# In[ ]:




