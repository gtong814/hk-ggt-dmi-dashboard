import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta

import akshare as ak
import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ================= 設定參數 =================
DMI_LENGTH = 14
ADX_SMOOTHING = 14
HISTORY_DAYS = 10
MAX_WORKERS = 10
OUTPUT_JSON = "data.json"
OUTPUT_CSV = "dmi_signals.csv"
OUTPUT_HISTORY_CSV = "dmi_history_10d.csv"
CACHE_GGT_JSON = "ggt_list.json"
EXCEL_GGT_FILE = "ggt_list.xlsx"
HKT = timezone(timedelta(hours=8))


def load_ggt_from_excel(xlsx_path: str = EXCEL_GGT_FILE) -> list:
    """從本地 Excel（ggt_list.xlsx）讀取港股通名單"""
    if not os.path.exists(xlsx_path):
        return []

    df = pd.read_excel(xlsx_path, dtype=str, engine="openpyxl")
    if df is None or len(df) == 0:
        return []

    code_col = next(
        (c for c in df.columns if any(k in str(c) for k in ("代码", "代號", "Code", "code"))),
        df.columns[0],
    )
    name_col = next(
        (c for c in df.columns if any(k in str(c) for k in ("名称", "名稱", "Name", "name"))),
        df.columns[1] if len(df.columns) > 1 else df.columns[0],
    )

    stock_map = {}
    for _, row in df.iterrows():
        raw_c = str(row[code_col] or "").replace(".HK", "").replace(".hk", "").strip()
        digits = "".join(ch for ch in raw_c if ch.isdigit())
        name = str(row[name_col] or "").strip()
        if digits and name and name.lower() != "nan":
            code_5 = digits.zfill(5)
            yf_code = f"{int(digits):04d}.HK"
            stock_map[code_5] = {
                "code": code_5,
                "yf_code": yf_code,
                "name": name,
            }

    return sorted(stock_map.values(), key=lambda x: x["code"])


def fetch_ggt_from_eastmoney_api() -> list:
    """直接分頁請求東方财富港股通（滬港通 MK0144 + 深港通 MK0146）完整名單"""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        ),
        "Referer": "https://quote.eastmoney.com/",
    }
    url = "https://push2.eastmoney.com/api/qt/clist/get"
    stock_map = {}

    for board in ("b:MK0144", "b:MK0146"):
        page = 1
        while True:
            params = {
                "pn": page,
                "pz": 200,
                "po": 1,
                "np": 1,
                "ut": "bd1d9ddb04089700cf9c27f6f7426281",
                "fltt": 2,
                "invt": 2,
                "fid": "f12",
                "fs": board,
                "fields": "f12,f14",
            }
            resp = requests.get(url, params=params, headers=headers, timeout=15)
            resp.raise_for_status()
            payload = resp.json()
            diff = (payload.get("data") or {}).get("diff") or []
            if not diff:
                break

            for item in diff:
                code_raw = str(item.get("f12", "")).strip().zfill(5)
                name = str(item.get("f14", "")).strip()
                if code_raw.isdigit() and name:
                    yf_code = f"{int(code_raw):04d}.HK"
                    stock_map[code_raw] = {
                        "code": code_raw,
                        "yf_code": yf_code,
                        "name": name,
                    }

            if len(diff) < 200:
                break
            page += 1
            time.sleep(0.2)

    return sorted(stock_map.values(), key=lambda x: x["code"])


def get_ggt_list() -> list:
    """優先讀取 ggt_list.xlsx，其次線上抓取，最後用 ggt_list.json 快取"""
    # 1. 優先讀取本地上傳嘅 ggt_list.xlsx
    try:
        xlsx_stocks = load_ggt_from_excel(EXCEL_GGT_FILE)
        if len(xlsx_stocks) > 0:
            print(f"成功從 {EXCEL_GGT_FILE} 讀取港股通名單：共 {len(xlsx_stocks)} 隻")
            with open(CACHE_GGT_JSON, "w", encoding="utf-8") as f:
                json.dump(xlsx_stocks, f, ensure_ascii=False, indent=2)
            return xlsx_stocks
    except Exception as e:
        print(f"讀取 {EXCEL_GGT_FILE} 失敗: {e}")

    # 2. 次選使用東方财富分頁 API（滬港通 + 深港通合併去重）
    for attempt in range(2):
        try:
            stocks = fetch_ggt_from_eastmoney_api()
            if len(stocks) >= 300:
                print(f"成功從東方财富 API 取得完整港股通名單：共 {len(stocks)} 隻")
                with open(CACHE_GGT_JSON, "w", encoding="utf-8") as f:
                    json.dump(stocks, f, ensure_ascii=False, indent=2)
                return stocks
        except Exception as e:
            print(f"第 {attempt + 1} 次東方财富 API 抓取失敗: {e}")
            time.sleep(2)

    # 3. 再次選使用 akshare 接口
    for attempt in range(2):
        try:
            df = ak.stock_hk_ggt_components_em()
            if df is not None and len(df) > 0:
                stocks = []
                for _, row in df.iterrows():
                    code_raw = str(row["代码"]).strip().zfill(5)
                    name = str(row["名称"]).strip()
                    yf_code = f"{int(code_raw):04d}.HK"
                    stocks.append({"code": code_raw, "yf_code": yf_code, "name": name})
                if len(stocks) >= 100:
                    print(f"成功從 akshare 取得港股通名單：共 {len(stocks)} 隻")
                    with open(CACHE_GGT_JSON, "w", encoding="utf-8") as f:
                        json.dump(stocks, f, ensure_ascii=False, indent=2)
                    return stocks
        except Exception as e:
            print(f"第 {attempt + 1} 次 akshare 抓取失敗: {e}")
            time.sleep(2)

    # 4. 最後讀取本地快取名單 ggt_list.json
    if os.path.exists(CACHE_GGT_JSON):
        try:
            with open(CACHE_GGT_JSON, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if isinstance(cached, list) and len(cached) > 0:
                print(f"線上抓取受阻，改用本地快取名單 {CACHE_GGT_JSON}：共 {len(cached)} 隻")
                return cached
        except Exception as e:
            print(f"讀取快取名單失敗: {e}")

    print("所有線上與快取名單均未能取得，返回空清單")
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
    """下載單隻股票數據並執行 DMI 買賣狀態機，同時保留過去 N 日記錄"""
    yf_code = stock["yf_code"]
    try:
        ticker = yf.Ticker(yf_code)
        df = ticker.history(period="6mo", interval="1d", auto_adjust=False)
        if df is None or len(df) < 40:
            return None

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
                if di_cross_up:
                    waiting_bull_candle = True

                if p_di <= m_di:
                    waiting_bull_candle = False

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
                if c < buy_candle_low:
                    in_position = False
                    waiting_bull_candle = False
                    last_signal = "SELL"
                    last_signal_date = dt_str
                    sell_date = dt_str
                    sell_price = c
                    day_action = "SELL"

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

        if last_signal == "BUY" and last_signal_date == latest_date:
            status = "BUY_TODAY"
        elif last_signal == "SELL" and last_signal_date == latest_date:
            status = "SELL_TODAY"
        elif in_position:
            status = "HOLDING"
        else:
            status = "WAIT"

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
            "status": status,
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
    print("正在抓取完整港股通成分股名單...")
    stocks = get_ggt_list()
    print(f"共取得 {len(stocks)} 隻港股通股票，開始掃描 DMI 訊號...")

    if not stocks:
        print("名單為空，略過覆蓋現有 data.json 以保留舊數據。")
        return

    results = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(analyze_stock, s): s for s in stocks}
        for future in as_completed(futures):
            res = future.result()
            if res is not None:
                results.append(res)

    if not results:
        print("掃描結果為空，略過覆蓋現有 data.json。")
        return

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

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    summary_rows = [{k: v for k, v in r.items() if k != "history_10d"} for r in results]
    pd.DataFrame(summary_rows).to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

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
