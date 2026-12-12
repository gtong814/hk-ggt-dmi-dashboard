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
HISTORY_DAYS = 10
MAX_WORKERS = 10
OUTPUT_JSON = "data.json"
OUTPUT_CSV = "dmi_signals.csv"
OUTPUT_HISTORY_CSV = "dmi_history_10d.csv"
HKT = timezone(timedelta(hours=8))


def get_ggt_list():
    """抓取最新港股通成分股名單（含重試與備援名單）"""
    for attempt in range(3):
        try:
            df = ak.stock_hk_ggt_components_em()
            if df is not None and len(df) > 0:
                stocks = []
                for _, row in df.iterrows():
                    code_raw = str(row["代码"]).strip().zfill(5)
                    name = str(row["名称"]).strip()
                    yf_code = f"{int(code_raw):04d}.HK"
                    stocks.append({"code": code_raw, "yf_code": yf_code, "name": name})
                if stocks:
                    return stocks
        except Exception as e:
            print(f"第 {attempt + 1} 次抓取港股通名單失敗: {e}")
            time.sleep(2)

    print("akshare 港股通名單未能取得，改用備援名單繼續掃描...")
    return [
        {"code": "00700", "yf_code": "0700.HK", "name": "騰訊控股"},
        {"code": "09988", "yf_code": "9988.HK", "name": "阿里巴巴-W"},
        {"code": "01810", "yf_code": "1810.HK", "name": "小米集團-W"},
        {"code": "02899", "yf_code": "2899.HK", "name": "紫金礦業"},
        {"code": "06693", "yf_code": "6693.HK", "name": "赤峰黃金"},
        {"code": "01177", "yf_code": "1177.HK", "name": "中國生物製藥"},
        {"code": "01299", "yf_code": "1299.HK", "name": "友邦保險"},
        {"code": "02318", "yf_code": "2318.HK", "name": "中國平安"},
    ]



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
    """下載單隻股票數據並執行 DMI 買賣狀態機，同時保留過去 N 日記錄"""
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

        daily_records = []

        for i in range(1, len(df)):
            o = float(df["Open"].iloc[i])
            c = float(df["Close"].iloc[i])
            l = float(df["Low"].iloc[i])
            prev_c = float(df["Close"].iloc[i - 1])
            p_di = float(df["plus_di"].iloc[i])
            m_di = float(df["minus_di"].iloc[i])
            adx_val = float(df["adx"].iloc[i])
            prev_p_di = float(df["plus_di"].iloc[i - 1])
            prev_m_di = float(df["minus_di"].iloc[i - 1])
            dt_str = df.index[i].strftime("%Y-%m-%d")

            if np.isnan(p_di) or np.isnan(m_di) or np.isnan(prev_p_di) or np.isnan(prev_m_di):
                continue

            is_bull_candle = c > o
            di_cross_up = (prev_p_di <= prev_m_di) and (p_di > m_di)
            day_action = None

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
                    day_action = "BUY"

            else:
                # 已持倉：收市價低於買入訊號燭最低價 -> 觸發賣出訊號
                if c < buy_candle_low:
                    in_position = False
                    waiting_bull_candle = False
                    last_signal = "SELL"
                    last_signal_date = dt_str
                    sell_date = dt_str
                    sell_price = c
                    day_action = "SELL"

            # 記錄當日狀態
            if day_action == "BUY":
                day_status = "BUY"
            elif day_action == "SELL":
                day_status = "SELL"
            elif in_position:
                day_status = "HOLDING"
            else:
                day_status = "WAIT"

            day_pct_change = round(((c - prev_c) / prev_c) * 100, 2) if prev_c > 0 else 0.0

            day_pnl_pct = None
            if in_position and buy_price:
                day_pnl_pct = round(((c - buy_price) / buy_price) * 100, 2)
            elif day_status == "SELL" and buy_price and sell_price:
                day_pnl_pct = round(((sell_price - buy_price) / buy_price) * 100, 2)

            daily_records.append(
                {
                    "date": dt_str,
                    "close": round(c, 3),
                    "pct_change": day_pct_change,
                    "plus_di": round(p_di, 2),
                    "minus_di": round(m_di, 2),
                    "adx": round(adx_val, 2) if not np.isnan(adx_val) else None,
                    "status": day_status,
                    "buy_date": buy_date or "",
                    "buy_price": round(buy_price, 3) if buy_price else None,
                    "stop_loss": round(buy_candle_low, 3) if buy_candle_low else None,
                    "pnl_pct": day_pnl_pct,
                }
            )

        if not daily_records:
            return None

        # ================= 整理最新一日與過去 10 日結果 =================
        history_10d = daily_records[-HISTORY_DAYS:]
        latest_rec = history_10d[-1]
        latest_date = latest_rec["date"]

        # 判斷今日狀態標籤
        if last_signal == "BUY" and last_signal_date == latest_date:
            status = "BUY_TODAY"
        elif last_signal == "SELL" and last_signal_date == latest_date:
            status = "SELL_TODAY"
        elif in_position:
            status = "HOLDING"
        else:
            status = "WAIT"

        # 摘要過去 10 日內觸發過的買賣訊號（方便在 CSV 快速瀏覽）
        recent_signals = [
            f"{r['date']}:{r['status']}"
            for r in history_10d
            if r["status"] in ("BUY", "SELL")
        ]

        return {
            "code": stock["code"],
            "yf_code": yf_code,
            "name": stock["name"],
            "date": latest_date,
            "close": latest_rec["close"],
            "pct_change": latest_rec["pct_change"],
            "plus_di": latest_rec["plus_di"],
            "minus_di": latest_rec["minus_di"],
            "adx": latest_rec["adx"],
            "status": status,  # BUY_TODAY / SELL_TODAY / HOLDING / WAIT
            "buy_date": buy_date or "",
            "buy_price": round(buy_price, 3) if buy_price else None,
            "stop_loss": round(buy_candle_low, 3) if buy_candle_low else None,
            "sell_date": sell_date,
            "pnl_pct": latest_rec["pnl_pct"],
            "recent_10d_signals": "; ".join(recent_signals),
            "history_10d": history_10d,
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
        "history_days": HISTORY_DAYS,
        "summary": {
            "buy_today": sum(1 for r in results if r["status"] == "BUY_TODAY"),
            "sell_today": sum(1 for r in results if r["status"] == "SELL_TODAY"),
            "holding": sum(1 for r in results if r["status"] == "HOLDING"),
        },
        "data": results,
    }

    # 1. 輸出完整 JSON（包含 history_10d）
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # 2. 輸出最新一日摘要 CSV（排除巢狀的 history_10d）
    summary_rows = [{k: v for k, v in r.items() if k != "history_10d"} for r in results]
    pd.DataFrame(summary_rows).to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    # 3. 輸出過去 10 日展開明細 CSV
    history_rows = []
    for r in results:
        for h in r["history_10d"]:
            history_rows.append(
                {
                    "code": r["code"],
                    "yf_code": r["yf_code"],
                    "name": r["name"],
                    **h,
                }
            )
    pd.DataFrame(history_rows).to_csv(OUTPUT_HISTORY_CSV, index=False, encoding="utf-8-sig")

    elapsed = round(time.time() - start_time, 1)
    print(
        f"掃描完成！耗時 {elapsed} 秒，共輸出 {len(results)} 筆摘要至 {OUTPUT_JSON} / {OUTPUT_CSV}，"
        f"以及 {len(history_rows)} 筆過去 {HISTORY_DAYS} 日明細至 {OUTPUT_HISTORY_CSV}"
    )


if __name__ == "__main__":
    main()
