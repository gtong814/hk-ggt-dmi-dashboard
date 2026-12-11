import io
import os
import json
import datetime
import requests
import yfinance as yf
import pandas as pd
import numpy as np

LEN = 14
LOOKBACK_DAYS = 5  # 同時記錄近 5 個交易日內出現訊號的股票

def get_ggt_list():
    """直接從深交所官方接口下載最新港股通名單（不依賴 akshare / 東方財富）"""
    url = "https://www.szse.cn/api/report/ShowReport?SHOWTYPE=xlsx&CATALOGID=SGT_GGTBDQD&TABKEY=tab1"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    cache_file = "ggt_list.xlsx"

    try:
        resp = requests.get(url, headers=headers, timeout=20)
        resp.raise_for_status()
        df = pd.read_excel(io.BytesIO(resp.content), dtype=str)
        with open(cache_file, "wb") as f:
            f.write(resp.content)
        print("已從官方接口即時取得最新港股通名單。")
    except Exception as e:
        print(f"官方接口連線失敗（{e}），改讀本地 {cache_file}...")
        if os.path.exists(cache_file):
            df = pd.read_excel(cache_file, dtype=str)
        else:
            raise RuntimeError("無法下載官方名單，且找不到本地 ggt_list.xlsx。")

    code_col = [c for c in df.columns if "代码" in str(c) or "Code" in str(c)][0]
    name_col = [c for c in df.columns if "简称" in str(c) or "Name" in str(c)][0]

    stocks = []
    for _, row in df.iterrows():
        raw_code = str(row[code_col]).strip()
        if not raw_code.isdigit():
            continue
        code_5 = raw_code.zfill(5)
        name = str(row[name_col]).strip()
        yf_ticker = f"{int(code_5):04d}.HK"
        stocks.append({"code": code_5, "name": name, "ticker": yf_ticker})

    print(f"共解析出 {len(stocks)} 隻港股通合資格證券。")
    return stocks

def calc_dmi_and_signal(df, length=14):
    """與 Pine Script 完全一致的 Wilder 平滑 ADX/DI 及陽燭買入狀態機"""
    high = df["High"].values
    low = df["Low"].values
    close = df["Close"].values
    open_p = df["Open"].values
    n = len(df)

    if n < length * 2 + 5:
        return None

    tr = np.zeros(n)
    dm_plus = np.zeros(n)
    dm_minus = np.zeros(n)

    for i in range(n):
        prev_c = close[i - 1] if i > 0 else 0.0
        prev_h = high[i - 1] if i > 0 else 0.0
        prev_l = low[i - 1] if i > 0 else 0.0

        tr[i] = max(high[i] - low[i], abs(high[i] - prev_c), abs(low[i] - prev_c))
        up_move = high[i] - prev_h
        down_move = prev_l - low[i]

        dm_plus[i] = max(up_move, 0.0) if up_move > down_move else 0.0
        dm_minus[i] = max(down_move, 0.0) if down_move > up_move else 0.0

    str_s = np.zeros(n)
    sdmp = np.zeros(n)
    sdmm = np.zeros(n)

    for i in range(n):
        prev_str = str_s[i - 1] if i > 0 else 0.0
        prev_sdmp = sdmp[i - 1] if i > 0 else 0.0
        prev_sdmm = sdmm[i - 1] if i > 0 else 0.0

        str_s[i] = prev_str - (prev_str / length) + tr[i]
        sdmp[i] = prev_sdmp - (prev_sdmp / length) + dm_plus[i]
        sdmm[i] = prev_sdmm - (prev_sdmm / length) + dm_minus[i]

    di_plus = np.where(str_s == 0, 0.0, sdmp / str_s * 100.0)
    di_minus = np.where(str_s == 0, 0.0, sdmm / str_s * 100.0)
    di_sum = di_plus + di_minus
    dx = np.where(di_sum == 0, 0.0, np.abs(di_plus - di_minus) / di_sum * 100.0)
    adx = pd.Series(dx).rolling(length).mean().values

    # 狀態機：+DI 上穿 -DI 後，等待第一根陽燭 (Close > Open)
    wait_for_bullish = False
    buy_signals = np.zeros(n, dtype=bool)

    for i in range(1, n):
        cross_up = (di_plus[i] > di_minus[i]) and (di_plus[i - 1] <= di_minus[i - 1])
        cross_down = (di_plus[i] < di_minus[i]) and (di_plus[i - 1] >= di_minus[i - 1])
        is_bullish = close[i] > open_p[i]

        if cross_up:
            wait_for_bullish = True
        elif cross_down:
            wait_for_bullish = False

        if wait_for_bullish and is_bullish and (di_plus[i] > di_minus[i]):
            buy_signals[i] = True
            wait_for_bullish = False

    recent_idx = np.where(buy_signals[-LOOKBACK_DAYS:])[0]
    if len(recent_idx) == 0:
        return None

    last_sig_pos = (n - LOOKBACK_DAYS) + recent_idx[-1]
    days_ago = (n - 1) - last_sig_pos
    pct_chg = ((close[-1] - close[-2]) / close[-2] * 100.0) if close[-2] != 0 else 0.0

    return {
        "signal_date": df.index[last_sig_pos].strftime("%Y-%m-%d"),
        "days_ago": int(days_ago),
        "close": round(float(close[-1]), 3),
        "pct_chg": round(float(pct_chg), 2),
        "di_plus": round(float(di_plus[-1]), 2),
        "di_minus": round(float(di_minus[-1]), 2),
        "adx": round(float(adx[-1]), 2) if not np.isnan(adx[-1]) else 0.0,
        "volume": int(df["Volume"].iloc[-1]),
    }

def main():
    stocks = get_ggt_list()
    tickers = [s["ticker"] for s in stocks]
    stock_map = {s["ticker"]: s for s in stocks}

    print(f"正在下載 {len(tickers)} 隻港股通數據...")
    raw = yf.download(tickers, period="6mo", interval="1d", group_by="ticker", threads=True, progress=False)

    results = []
    for t in tickers:
        try:
            df = raw[t].dropna(subset=["Open", "High", "Low", "Close"])
            if df.empty:
                continue
            res = calc_dmi_and_signal(df, LEN)
            if res:
                info = stock_map[t]
                results.append({
                    "code": info["code"],
                    "name": info["name"],
                    "tv_symbol": f"HKEX:{int(info['code'])}",
                    **res
                })
        except Exception:
            continue

    results.sort(key=lambda x: (x["days_ago"], -x["adx"]))

    hk_time = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
    output = {
        "updated_at": hk_time.strftime("%Y-%m-%d %H:%M HKT"),
        "total_scanned": len(tickers),
        "signal_count": len(results),
        "today_count": sum(1 for r in results if r["days_ago"] == 0),
        "stocks": results,
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"掃描完成，共找到 {len(results)} 隻符合訊號（今日：{output['today_count']} 隻）。")

if __name__ == "__main__":
    main()
