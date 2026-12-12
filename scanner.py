import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta

import akshare as ak
import numpy as np
import pandas as pd
import yfinance as yf

# ================= 設定參數 =================
DMI_LENGTH = 14
ADX_SMOOTHING = 14
MAX_WORKERS = 10
OUTPUT_JSON = "data.json"
OUTPUT_CSV = "dmi_signals.csv"
HKT = timezone(timedelta(hours=8))


def get_ggt_list():
    """抓取最新港股通成分股名單"""
    try:
        df = ak.stock_hk_ggt_components_em()
        stocks = []
        for _, row in df.iterrows():
            code_raw = str(row["代码"]).strip().zfill(5)
            name = str(row["名称"]).strip()
            # yfinance 港股格式為 4 位數（如 0700.HK），5 位數則保留（如 09988 -> 9988.HK）
            yf_code = f"{int(code_raw):04d}.HK"
            stocks.append({"code": code_raw, "yf_code": yf_code, "name": name})
        return stocks
    except Exception as e:
        print(f"抓取港股通名單失敗: {e}")
        return []


def rma(series: pd.Series, length: int) -> pd.Series:
    """Wilder's Smoothing (RMA)，對齊 TradingView ta.rma"""
    return series.ewm(alpha=1 / length, adjust=False).mean()


def calculate_dmi(df: pd.DataFrame, di_len: int = 14, adx_len: int = 14) -> pd.DataFrame:
    """計算 +DI, -DI, ADX（對齊 TradingView ta.dmi）"""
    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    up_move = high - high.shift(1)
    down_move = low.shift(1) - low

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr_rma = rma(tr, di_len)
    plus_di = 100 * rma(pd.Series(plus_dm, index=df.index), di_len) / tr_rma.replace(0, np.nan)
    minus_di = 100 * rma(pd.Series(minus_dm, index=df.index), di_len) / tr_rma.replace(0, np.nan)

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = rma(dx, adx_len)

    df = df.copy()
    df["plus_di"] = plus_di
    df["minus_di"] = minus_di
    df["adx"] = adx
    return df


def analyze_stock(stock: dict):
    """下載單隻股票數據並執行 DMI 買賣狀態機"""
    yf_code = stock["yf_code"]
    try:
        ticker = yf.Ticker(yf_code)
        df = ticker.history(period="6mo", interval="1d", auto_adjust=False)
        if df is None or len(df) < 40:
            return None

        # 移除無效數據
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        if len(df) < 40:
            return None

        df = calculate_dmi(df, DMI_LENGTH, ADX_SMOOTHING)

        # ================= 買賣狀態機 =================
        in_position = False
        waiting_bull_candle = False
        buy_candle_low = None
        buy_price = None
        buy_date = None

        last_signal = "WAIT"
        last_signal_date = ""
        sell_date = ""
        sell_price = None

        for i in range(1, len(df)):
            o = float(df["Open"].iloc[i])
            c = float(df["Close"].iloc[i])
            l = float(df["Low"].iloc[i])
            p_di = float(df["plus_di"].iloc[i])
            m_di = float(df["minus_di"].iloc[i])
            prev_p_di = float(df["plus_di"].iloc[i - 1])
            prev_m_di = float(df["minus_di"].iloc[i - 1])
            dt_str = df.index[i].strftime("%Y-%m-%d")

            if np.isnan(p_di) or np.isnan(m_di) or np.isnan(prev_p_di) or np.isnan(prev_m_di):
                continue

            is_bull_candle = c > o
            di_cross_up = (prev_p_di <= prev_m_di) and (p_di > m_di)

            if not in_position:
                # 偵測 +DI 上穿 -DI
                if di_cross_up:
                    waiting_bull_candle = True

                # 若 +DI 跌回 -DI 以下，取消等待陽燭狀態
                if p_di <= m_di:
                    waiting_bull_candle = False

                # 等待期間出現陽燭 -> 觸發買入訊號
                if waiting_bull_candle and is_bull_candle:
                    in_position = True
                    waiting_bull_candle = False
                    buy_candle_low = l
                    buy_price = c
                    buy_date = dt_str
                    last_signal = "BUY"
                    last_signal_date = dt_str
                    sell_date = ""
                    sell_price = None

            else:
                # 已持倉：收市價低於買入訊號燭最低價 -> 觸發賣出訊號
                if c < buy_candle_low:
                    in_position = False
                    waiting_bull_candle = False
                    last_signal = "SELL"
                    last_signal_date = dt_str
                    sell_date = dt_str
                    sell_price = c
                    # 保留 buy_candle_low 供當日賣出紀錄參考，若之後再有新買入會覆蓋

        # ================= 整理最新一日結果 =================
        latest = df.iloc[-1]
        prev = df.iloc[-2]
        latest_date = df.index[-1].strftime("%Y-%m-%d")
        latest_close = round(float(latest["Close"]), 3)
        prev_close = float(prev["Close"])
        pct_change = round(((latest_close - prev_close) / prev_close) * 100, 2) if prev_close > 0 else 0.0

        # 判斷今日狀態標籤
        if last_signal == "BUY" and last_signal_date == latest_date:
            status = "BUY_TODAY"
        elif last_signal == "SELL" and last_signal_date == latest_date:
            status = "SELL_TODAY"
        elif in_position:
            status = "HOLDING"
        else:
            status = "WAIT"

        pnl_pct = None
        if in_position and buy_price:
            pnl_pct = round(((latest_close - buy_price) / buy_price) * 100, 2)
        elif status == "SELL_TODAY" and buy_price and sell_price:
            pnl_pct = round(((sell_price - buy_price) / buy_price) * 100, 2)

        return {
            "code": stock["code"],
            "yf_code": yf_code,
            "name": stock["name"],
            "date": latest_date,
            "close": latest_close,
            "pct_change": pct_change,
            "plus_di": round(float(latest["plus_di"]), 2),
            "minus_di": round(float(latest["minus_di"]), 2),
            "adx": round(float(latest["adx"]), 2),
            "status": status,  # BUY_TODAY / SELL_TODAY / HOLDING / WAIT
            "buy_date": buy_date or "",
            "buy_price": round(buy_price, 3) if buy_price else None,
            "stop_loss": round(buy_candle_low, 3) if buy_candle_low else None,
            "sell_date": sell_date,
            "pnl_pct": pnl_pct,
        }

    except Exception:
        return None


def main():
    start_time = time.time()
    print("正在抓取港股通成分股名單...")
    stocks = get_ggt_list()
    print(f"共取得 {len(stocks)} 隻港股通股票，開始掃描 DMI 訊號...")

    results = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(analyze_stock, s): s for s in stocks}
        for future in as_completed(futures):
            res = future.result()
            if res is not None:
                results.append(res)

    # 排序：今日買入 -> 今日賣出 -> 持倉中 -> 觀望，同組按 ADX 由高至低
    status_order = {"BUY_TODAY": 0, "SELL_TODAY": 1, "HOLDING": 2, "WAIT": 3}
    results.sort(key=lambda x: (status_order.get(x["status"], 9), -(x["adx"] or 0)))

    now_hkt = datetime.now(HKT).strftime("%Y-%m-%d %H:%M:%S HKT")
    payload = {
        "updated_at": now_hkt,
        "total_scanned": len(results),
        "summary": {
            "buy_today": sum(1 for r in results if r["status"] == "BUY_TODAY"),
            "sell_today": sum(1 for r in results if r["status"] == "SELL_TODAY"),
            "holding": sum(1 for r in results if r["status"] == "HOLDING"),
        },
        "data": results,
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    elapsed = round(time.time() - start_time, 1)
    print(f"掃描完成！耗時 {elapsed} 秒，共輸出 {len(results)} 筆結果至 {OUTPUT_JSON} 與 {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
