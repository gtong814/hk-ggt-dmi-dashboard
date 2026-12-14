import json
import os
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import yfinance as yf

HKT = timezone(timedelta(hours=8))
EXCEL_CANDIDATES = ["ggt_list.xlsx", "hk_ggt_list.xlsx", "stock_list.xlsx"]
OUTPUT_JSON = "data.json"


def normalize_hk_code(raw_code: Any) -> Optional[str]:
    """將代號標準化為 5 位港股代號，例如 '6693' 或 '6693.hk' -> '06693'"""
    if raw_code is None or (isinstance(raw_code, float) and np.isnan(raw_code)):
        return None
    s = str(raw_code).strip().upper().replace(".HK", "")
    digits = "".join(ch for ch in s if ch.isdigit())
    if not digits:
        return None
    return digits.zfill(5)


def load_stock_list() -> List[Dict[str, str]]:
    """優先由本地 Excel 讀取港股通名單；若找不到則使用預設測試標的（含 06693 赤峰黃金）"""
    for path in EXCEL_CANDIDATES:
        if os.path.exists(path):
            df = pd.read_excel(path)
            cols = {str(c).strip().lower(): c for c in df.columns}
            code_col = (
                cols.get("code")
                or cols.get("symbol")
                or cols.get("代號")
                or cols.get("股票代號")
                or df.columns[0]
            )
            name_col = (
                cols.get("name")
                or cols.get("名稱")
                or cols.get("股票名稱")
                or (df.columns[1] if len(df.columns) > 1 else None)
            )
            stocks: List[Dict[str, str]] = []
            seen = set()
            for _, row in df.iterrows():
                code5 = normalize_hk_code(row[code_col])
                if not code5 or code5 in seen:
                    continue
                seen.add(code5)
                name = str(row[name_col]).strip() if name_col and pd.notna(row[name_col]) else code5
                yf_code = f"{int(code5):04d}.HK"
                stocks.append({"code": code5, "name": name, "yf_code": yf_code})
            if stocks:
                return stocks

    fallback = [
        ("06693", "赤峰黃金"),
        ("01030", "新城發展"),
        ("01316", "耐世特"),
        ("02272", "科拓股份"),
        ("01177", "中國生物製藥"),
        ("02800", "盈富基金"),
    ]
    return [{"code": c, "name": n, "yf_code": f"{int(c):04d}.HK"} for c, n in fallback]


def clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """清理日線欄位、排序及去除重複日期"""
    if df is None or df.empty:
        return pd.DataFrame()
    sub = df.copy()
    sub = sub[~sub.index.duplicated(keep="last")].sort_index()
    required = ["Open", "High", "Low", "Close"]
    if not all(col in sub.columns for col in required):
        return pd.DataFrame()
    sub = sub.dropna(subset=["Close"])
    if sub.empty:
        return pd.DataFrame()
    sub["Open"] = sub["Open"].fillna(sub["Close"])
    sub["High"] = sub["High"].fillna(sub[["Open", "High", "Close"]].max(axis=1))
    sub["Low"] = sub["Low"].fillna(sub[["Open", "Low", "Close"]].min(axis=1))
    return sub


def compute_indicators(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """使用 Wilder 平滑（EWM alpha=1/period, adjust=False）計算 +DI、-DI、ADX 與 20 SMA"""
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)

    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_close = close.shift(1)

    up_move = high - prev_high
    down_move = prev_low - low

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    alpha = 1.0 / period
    atr = tr.ewm(alpha=alpha, adjust=False).mean()
    plus_di = (
        100.0
        * pd.Series(plus_dm, index=df.index).ewm(alpha=alpha, adjust=False).mean()
        / atr.replace(0, np.nan)
    )
    minus_di = (
        100.0
        * pd.Series(minus_dm, index=df.index).ewm(alpha=alpha, adjust=False).mean()
        / atr.replace(0, np.nan)
    )

    di_sum = (plus_di + minus_di).replace(0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum
    adx = dx.ewm(alpha=alpha, adjust=False).mean()

    out = df.copy()
    out["plus_di"] = plus_di
    out["minus_di"] = minus_di
    out["adx"] = adx
    out["sma20"] = close.rolling(20).mean()
    out["pct_change"] = close.pct_change() * 100.0
    return out


def evaluate_trend_v3(df: pd.DataFrame) -> Dict[str, Any]:
    """
    規則（v3.2）：
    - 轉升勢／再轉升：無論目前是否已處於升勢，只要前一日 +DI 上穿 -DI 且當日收市為陽燭 (close > open)
      -> 觸發 UP_TODAY（進入 UP_TREND），更新轉升日期、轉升收市價及訊號燭最低價 (sig_low)。
    - 轉跌勢：升勢期間，收市跌穿 20 SMA (close < sma20) 或收市跌穿轉升勢訊號最低價 (close < sig_low)
      -> DOWN_TODAY，退出 UP_TREND，記錄 last_down_date。
    - 重上 20 SMA 恢復升勢：非升勢期間，若收市重上或企穩 20 SMA (close >= sma20) 且未跌穿訊號低 -> 恢復 UP_TREND。
    """
    in_up_trend = False
    ref_date: str = "--"
    ref_price: Optional[float] = None
    sig_low_ref: Optional[float] = None
    last_down_date: str = "--"
    last_status = "NEUTRAL"
    last_reason = "--"
    all_bars: List[Dict[str, Any]] = []

    pdi_arr = df["plus_di"].to_numpy(dtype=float)
    mdi_arr = df["minus_di"].to_numpy(dtype=float)
    adx_arr = df["adx"].to_numpy(dtype=float)
    sma20_arr = df["sma20"].to_numpy(dtype=float)
    pct_arr = df["pct_change"].to_numpy(dtype=float)
    open_arr = df["Open"].to_numpy(dtype=float)
    high_arr = df["High"].to_numpy(dtype=float)
    low_arr = df["Low"].to_numpy(dtype=float)
    close_arr = df["Close"].to_numpy(dtype=float)
    idx_list = df.index.tolist()

    n = len(df)
    for i in range(n):
        date_str = idx_list[i].strftime("%Y-%m-%d") if hasattr(idx_list[i], "strftime") else str(idx_list[i])[:10]
        o_val = float(open_arr[i]) if not np.isnan(open_arr[i]) else None
        h_val = float(high_arr[i]) if not np.isnan(high_arr[i]) else None
        l_val = float(low_arr[i]) if not np.isnan(low_arr[i]) else None
        c_val = float(close_arr[i]) if not np.isnan(close_arr[i]) else None
        pdi_val = float(pdi_arr[i]) if not np.isnan(pdi_arr[i]) else None
        mdi_val = float(mdi_arr[i]) if not np.isnan(mdi_arr[i]) else None
        adx_val = float(adx_arr[i]) if not np.isnan(adx_arr[i]) else None
        sma20_val = float(sma20_arr[i]) if not np.isnan(sma20_arr[i]) else None
        pct_val = float(pct_arr[i]) if not np.isnan(pct_arr[i]) else None

        prev_cross_up = False
        if i >= 2 and not any(np.isnan(x) for x in [pdi_arr[i - 2], mdi_arr[i - 2], pdi_arr[i - 1], mdi_arr[i - 1]]):
            prev_cross_up = (pdi_arr[i - 2] <= mdi_arr[i - 2]) and (pdi_arr[i - 1] > mdi_arr[i - 1])

        is_bull_bar = c_val is not None and o_val is not None and c_val > o_val
        new_up_trigger = prev_cross_up and is_bull_bar and c_val is not None and l_val is not None

        break_sma20 = c_val is not None and sma20_val is not None and c_val < sma20_val
        break_sig_low = c_val is not None and sig_low_ref is not None and c_val < sig_low_ref
        reclaim_sma20 = (
            c_val is not None
            and sma20_val is not None
            and c_val >= sma20_val
            and (sig_low_ref is None or c_val >= sig_low_ref)
        )

        bar_status = "UP_TREND" if in_up_trend else "NEUTRAL"
        bar_reason = "升勢中" if in_up_trend else "--"
        day_signal: Optional[str] = None

        if new_up_trigger:
            was_up = in_up_trend
            bar_status = "UP_TODAY"
            in_up_trend = True
            ref_date = date_str
            ref_price = c_val
            sig_low_ref = l_val
            bar_reason = "升勢中再交叉陽燭" if was_up else "交叉翌日陽燭"
            day_signal = f"{date_str}:UP({'再轉升' if was_up else '轉升'})"
        elif in_up_trend:
            if break_sma20 or break_sig_low:
                bar_status = "DOWN_TODAY"
                in_up_trend = False
                last_down_date = date_str
                if break_sma20 and break_sig_low:
                    bar_reason = "跌穿20SMA+訊號低"
                elif break_sma20:
                    bar_reason = "跌穿20SMA"
                else:
                    bar_reason = "跌穿訊號燭低"
                day_signal = f"{date_str}:DOWN({bar_reason})"
        else:
            if reclaim_sma20 and ref_date != "--":
                bar_status = "UP_TREND"
                in_up_trend = True
                bar_reason = "重上20SMA恢復升勢"

        pnl_pct: Optional[float] = None
        if ref_price and ref_price != 0 and c_val is not None and ref_date != "--":
            pnl_pct = round(((c_val - ref_price) / ref_price) * 100.0, 2)

        all_bars.append({
            "date": date_str,
            "open": round(o_val, 3) if o_val is not None else None,
            "high": round(h_val, 3) if h_val is not None else None,
            "low": round(l_val, 3) if l_val is not None else None,
            "close": round(c_val, 3) if c_val is not None else None,
            "pct_change": round(pct_val, 2) if pct_val is not None else None,
            "sma20": round(sma20_val, 3) if sma20_val is not None else None,
            "sig_low": round(sig_low_ref, 3) if sig_low_ref is not None else None,
            "plus_di": round(pdi_val, 2) if pdi_val is not None else None,
            "minus_di": round(mdi_val, 2) if mdi_val is not None else None,
            "adx": round(adx_val, 2) if adx_val is not None else None,
            "status": bar_status,
            "reason": bar_reason,
            "pnl_pct": pnl_pct,
            "_signal": day_signal,
        })

        if i == n - 1:
            last_status = bar_status
            last_reason = bar_reason

    recent_bars = all_bars[-10:] if len(all_bars) > 10 else all_bars
    recent_signals = "; ".join([b["_signal"] for b in recent_bars if b.get("_signal")])
    latest = all_bars[-1] if all_bars else {}

    clean_recent = [{k: v for k, v in b.items() if k != "_signal"} for b in recent_bars]
    clean_candles = [{k: v for k, v in b.items() if k != "_signal"} for b in all_bars[-90:]]

    return {
        "status": last_status,
        "exit_reason": last_reason,
        "close": latest.get("close"),
        "pct_change": latest.get("pct_change"),
        "sma20": latest.get("sma20"),
        "sig_low": latest.get("sig_low"),
        "stop_loss": latest.get("sig_low"),
        "plus_di": latest.get("plus_di"),
        "minus_di": latest.get("minus_di"),
        "adx": latest.get("adx"),
        "up_date": ref_date,
        "up_price": round(ref_price, 3) if ref_price is not None else None,
        "buy_date": ref_date,
        "buy_price": round(ref_price, 3) if ref_price is not None else None,
        "last_down_date": last_down_date,
        "pnl_pct": latest.get("pnl_pct"),
        "recent_10d_signals": recent_signals,
        "history_10d": clean_recent,
        "candles": clean_candles,
    }


def download_batch(yf_codes: List[str], retries: int = 2, delay_sec: float = 2.0) -> Dict[str, pd.DataFrame]:
    """批次下載約 1 年日線資料，失敗時自動重試"""
    if not yf_codes:
        return {}

    result: Dict[str, pd.DataFrame] = {}
    for attempt in range(retries + 1):
        try:
            raw = yf.download(
                tickers=yf_codes,
                period="1y",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
            temp: Dict[str, pd.DataFrame] = {}
            if raw is not None and not raw.empty:
                if isinstance(raw.columns, pd.MultiIndex):
                    lvl0 = set(raw.columns.get_level_values(0))
                    lvl1 = set(raw.columns.get_level_values(1))
                    for sym in yf_codes:
                        if sym in lvl0:
                            sub = clean_ohlcv(raw[sym])
                        elif sym in lvl1:
                            sub = clean_ohlcv(raw.xs(sym, axis=1, level=1))
                        else:
                            sub = pd.DataFrame()
                        if not sub.empty:
                            temp[sym] = sub
                else:
                    sub = clean_ohlcv(raw)
                    if not sub.empty:
                        temp[yf_codes[0]] = sub

            result.update(temp)
            if len(result) >= max(1, int(len(yf_codes) * 0.8)) or attempt == retries:
                break
        except Exception as exc:
            print(f"[WARN] 批次下載第 {attempt + 1} 次失敗：{exc}")
            if attempt == retries:
                break

        time.sleep(delay_sec * (attempt + 1))

    return result


def main() -> None:
    stocks = load_stock_list()
    yf_codes = [s["yf_code"] for s in stocks]

    price_map: Dict[str, pd.DataFrame] = {}
    chunk_size = 80
    for idx in range(0, len(yf_codes), chunk_size):
        batch = yf_codes[idx : idx + chunk_size]
        price_map.update(download_batch(batch))

    latest_dates: Counter[str] = Counter()
    output_items: List[Dict[str, Any]] = []

    for s in stocks:
        df = price_map.get(s["yf_code"])
        if df is None or len(df) < 25:
            output_items.append({
                "code": s["code"],
                "yf_code": s["yf_code"],
                "name": s["name"],
                "status": "NEUTRAL",
                "exit_reason": "數據不足",
                "close": None,
                "pct_change": None,
                "sma20": None,
                "sig_low": None,
                "stop_loss": None,
                "plus_di": None,
                "minus_di": None,
                "adx": None,
                "up_date": "--",
                "up_price": None,
                "buy_date": "--",
                "buy_price": None,
                "last_down_date": "--",
                "pnl_pct": None,
                "recent_10d_signals": "",
                "history_10d": [],
                "candles": [],
            })
            continue

        ind_df = compute_indicators(df, period=14)
        ev = evaluate_trend_v3(ind_df)
        if ev["history_10d"]:
            latest_dates[ev["history_10d"][-1]["date"]] += 1

        output_items.append({
            "code": s["code"],
            "yf_code": s["yf_code"],
            "name": s["name"],
            **ev,
        })

    now_hkt = datetime.now(HKT).strftime("%Y-%m-%d %H:%M:%S HKT")
    payload = {
        "updated_at": now_hkt,
        "strategy": "HK-DMI Trend Signal v3.2 (Re-trigger UP in UpTrend + Reclaim 20 SMA + Last Down Date)",
        "total": len(output_items),
        "data": output_items,
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    top_dates = ", ".join([f"{d} ({cnt})" for d, cnt in latest_dates.most_common(3)]) or "無"
    print(f"已產生 {OUTPUT_JSON}，共 {len(output_items)} 隻標的（更新時間：{now_hkt}；最新交易日：{top_dates}）。")


if __name__ == "__main__":
    main()
