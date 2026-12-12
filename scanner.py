from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf

HKT = timezone(timedelta(hours=8))


def compute_adx_di_signals(
    df: pd.DataFrame,
    len_period: int = 14,
    sma_len: int = 20,
    use_adx_filter: bool = False,
    adx_min: float = 20.0,
) -> pd.DataFrame:
    """
    對應 TradingView Pine Script v6 邏輯：
    - 買入：+DI 上穿 -DI 後首支陽燭 (close > open)
    - 賣出：收市跌穿買入燭低位 OR 收市跌穿向下運行的 20 SMA
    """
    out = df.copy()
    out.columns = [str(c).lower() for c in out.columns]

    o = out["open"].astype(float)
    h = out["high"].astype(float)
    l = out["low"].astype(float)
    c = out["close"].astype(float)

    prev_h = h.shift(1)
    prev_l = l.shift(1)
    prev_c = c.shift(1)

    tr = pd.concat(
        [
            h - l,
            (h - prev_c).abs(),
            (l - prev_c).abs(),
        ],
        axis=1,
    ).max(axis=1)

    dm_plus_raw = h - prev_h
    dm_minus_raw = prev_l - l

    dm_plus = np.where((dm_plus_raw > dm_minus_raw) & (dm_plus_raw > 0), dm_plus_raw, 0.0)
    dm_minus = np.where((dm_minus_raw > dm_plus_raw) & (dm_minus_raw > 0), dm_minus_raw, 0.0)

    n = len(out)
    sm_tr = np.zeros(n, dtype=float)
    sm_dmp = np.zeros(n, dtype=float)
    sm_dmm = np.zeros(n, dtype=float)

    tr_arr = tr.fillna(0.0).to_numpy()
    for i in range(n):
        if i == 0:
            sm_tr[i] = tr_arr[i]
            sm_dmp[i] = dm_plus[i]
            sm_dmm[i] = dm_minus[i]
        else:
            sm_tr[i] = sm_tr[i - 1] - (sm_tr[i - 1] / len_period) + tr_arr[i]
            sm_dmp[i] = sm_dmp[i - 1] - (sm_dmp[i - 1] / len_period) + dm_plus[i]
            sm_dmm[i] = sm_dmm[i - 1] - (sm_dmm[i - 1] / len_period) + dm_minus[i]

    di_plus = np.where(sm_tr == 0, 0.0, (sm_dmp / np.where(sm_tr == 0, 1.0, sm_tr)) * 100.0)
    di_minus = np.where(sm_tr == 0, 0.0, (sm_dmm / np.where(sm_tr == 0, 1.0, sm_tr)) * 100.0)

    di_sum = di_plus + di_minus
    dx = np.where(di_sum == 0, 0.0, (np.abs(di_plus - di_minus) / np.where(di_sum == 0, 1.0, di_sum)) * 100.0)

    adx = (
        pd.Series(dx, index=out.index)
        .rolling(window=len_period, min_periods=len_period)
        .mean()
        .to_numpy()
    )

    sma20 = c.rolling(window=sma_len, min_periods=sma_len).mean()
    sma20_falling = (sma20 < sma20.shift(1)).fillna(False).to_numpy()
    cross_under_sma = ((c < sma20) & (prev_c >= sma20.shift(1))).fillna(False).to_numpy()

    di_p_s = pd.Series(di_plus, index=out.index)
    di_m_s = pd.Series(di_minus, index=out.index)
    di_cross_up = ((di_p_s > di_m_s) & (di_p_s.shift(1) <= di_m_s.shift(1))).fillna(False).to_numpy()
    di_cross_down = ((di_p_s < di_m_s) & (di_p_s.shift(1) >= di_m_s.shift(1))).fillna(False).to_numpy()

    is_bullish = (c > o).to_numpy()
    adx_pass = np.ones(n, dtype=bool) if not use_adx_filter else (adx >= adx_min)

    wait_for_bullish = False
    watch_sell = False
    buy_candle_low = np.nan

    buy_signal = np.zeros(n, dtype=bool)
    sell_signal = np.zeros(n, dtype=bool)
    sell_reason = [""] * n
    active_stop_low = np.full(n, np.nan, dtype=float)
    in_position = np.zeros(n, dtype=bool)

    c_arr = c.to_numpy()
    l_arr = l.to_numpy()
    sma20_arr = sma20.to_numpy()

    for i in range(n):
        if di_cross_up[i]:
            wait_for_bullish = True
        elif di_cross_down[i]:
            wait_for_bullish = False

        b_sig = bool(
            wait_for_bullish
            and is_bullish[i]
            and (di_plus[i] > di_minus[i])
            and adx_pass[i]
        )
        if b_sig:
            wait_for_bullish = False

        s_sig = False
        reason = ""
        if watch_sell and not b_sig:
            break_buy_low = bool(np.isfinite(buy_candle_low) and (c_arr[i] < buy_candle_low))
            break_sma20 = bool(cross_under_sma[i] and sma20_falling[i])
            if break_buy_low or break_sma20:
                s_sig = True
                watch_sell = False
                if break_buy_low and break_sma20:
                    reason = "跌穿買入低+跌穿下彎20SMA"
                elif break_buy_low:
                    reason = "跌穿買入燭低位"
                else:
                    reason = "跌穿下彎20SMA"

        if b_sig:
            buy_candle_low = float(l_arr[i])
            watch_sell = True

        buy_signal[i] = b_sig
        sell_signal[i] = s_sig
        sell_reason[i] = reason
        active_stop_low[i] = buy_candle_low if watch_sell else np.nan
        in_position[i] = watch_sell

    out["di_plus"] = di_plus
    out["di_minus"] = di_minus
    out["adx"] = adx
    out["sma20"] = sma20_arr
    out["sma20_falling"] = sma20_falling
    out["buy_signal"] = buy_signal
    out["sell_signal"] = sell_signal
    out["sell_reason"] = sell_reason
    out["stop_low"] = active_stop_low
    out["in_position"] = in_position
    return out


def load_ggt_list(xlsx_path: str = "ggt_list.xlsx") -> list[dict]:
    df = pd.read_excel(xlsx_path)
    cols = {str(c).strip().lower(): c for c in df.columns}
    code_col = cols.get("code") or cols.get("股票代號") or df.columns[0]
    name_col = cols.get("name") or cols.get("股票名稱") or (df.columns[1] if len(df.columns) > 1 else code_col)
    yf_col = cols.get("yf_code") or cols.get("yahoo")

    items = []
    for _, r in df.iterrows():
        raw_code = str(r[code_col]).strip().replace(".HK", "").zfill(5)
        if not raw_code.isdigit():
            continue
        yf_code = str(r[yf_col]).strip() if yf_col and pd.notna(r[yf_col]) else f"{int(raw_code)}.HK"
        items.append(
            {
                "code": raw_code,
                "yf_code": yf_code,
                "name": str(r[name_col]).strip() if pd.notna(r[name_col]) else raw_code,
            }
        )
    return items


def fetch_stock_df(yf_code: str, period: str = "1y") -> pd.DataFrame:
    df = yf.download(yf_code, period=period, interval="1d", auto_adjust=False, progress=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).lower() for c in df.columns]
    df = df.dropna(subset=["open", "high", "low", "close"])
    return df


def main(out_file: str = "data.json", history_days: int = 10) -> None:
    stock_list = load_ggt_list("ggt_list.xlsx")
    rows = []
    buy_today = 0
    sell_today = 0
    holding = 0

    for item in stock_list:
        df = fetch_stock_df(item["yf_code"])
        if df.empty or len(df) < 25:
            continue

        sig_df = compute_adx_di_signals(df)
        hist_records = []
        last_buy_date = ""
        last_buy_price = None
        last_sell_date = ""
        last_stop_loss = None

        for i in range(len(sig_df)):
            r = sig_df.iloc[i]
            dt_str = str(sig_df.index[i])[:10]
            close_val = float(r["close"])
            prev_close = float(sig_df["close"].iloc[i - 1]) if i > 0 else close_val
            pct_chg = round(((close_val - prev_close) / prev_close) * 100.0, 2) if prev_close else 0.0

            b_sig = bool(r["buy_signal"])
            s_sig = bool(r["sell_signal"])
            in_pos = bool(r["in_position"])

            if b_sig:
                last_buy_date = dt_str
                last_buy_price = round(close_val, 3)
                if pd.notna(r["stop_low"]):
                    last_stop_loss = round(float(r["stop_low"]), 3)
            if s_sig:
                last_sell_date = dt_str
                last_stop_loss = None

            if b_sig:
                day_status = "BUY"
            elif s_sig:
                day_status = "SELL"
            elif in_pos:
                day_status = "HOLD"
            else:
                day_status = "WAIT"

            pnl_pct = None
            if (in_pos or s_sig) and last_buy_price not in (None, 0.0):
                pnl_pct = round(((close_val - float(last_buy_price)) / float(last_buy_price)) * 100.0, 2)

            stop_loss_val = last_stop_loss if (in_pos or b_sig or s_sig) else None

            hist_records.append(
                {
                    "date": dt_str,
                    "close": round(close_val, 3),
                    "pct_change": pct_chg,
                    "plus_di": round(float(r["di_plus"]), 2),
                    "minus_di": round(float(r["di_minus"]), 2),
                    "adx": round(float(r["adx"]), 2) if pd.notna(r["adx"]) else None,
                    "sma20": round(float(r["sma20"]), 3) if pd.notna(r["sma20"]) else None,
                    "sma20_falling": bool(r["sma20_falling"]),
                    "sell_reason": str(r["sell_reason"] or ""),
                    "status": day_status,
                    "buy_date": last_buy_date,
                    "buy_price": last_buy_price,
                    "stop_loss": stop_loss_val,
                    "pnl_pct": pnl_pct,
                }
            )

        last_r = hist_records[-1]
        if sig_df["buy_signal"].iloc[-1]:
            top_status = "BUY_TODAY"
            buy_today += 1
        elif sig_df["sell_signal"].iloc[-1]:
            top_status = "SELL_TODAY"
            sell_today += 1
        elif sig_df["in_position"].iloc[-1]:
            top_status = "HOLD"
            holding += 1
        else:
            top_status = "WAIT"

        recent_slice = hist_records[-history_days:]
        recent_signals = "; ".join(
            f"{x['date']}:{x['status']}" for x in recent_slice if x["status"] in ("BUY", "SELL")
        )

        rows.append(
            {
                "code": item["code"],
                "yf_code": item["yf_code"],
                "name": item["name"],
                "date": last_r["date"],
                "close": last_r["close"],
                "pct_change": last_r["pct_change"],
                "plus_di": last_r["plus_di"],
                "minus_di": last_r["minus_di"],
                "adx": last_r["adx"],
                "sma20": last_r["sma20"],
                "sma20_falling": last_r["sma20_falling"],
                "status": top_status,
                "buy_date": last_buy_date,
                "buy_price": last_buy_price,
                "stop_loss": last_r["stop_loss"],
                "sell_date": last_sell_date,
                "sell_reason": last_r["sell_reason"],
                "pnl_pct": last_r["pnl_pct"] if last_r["pnl_pct"] is not None else 0.0,
                "recent_10d_signals": recent_signals,
                "history_10d": recent_slice,
            }
        )

    payload = {
        "updated_at": datetime.now(HKT).strftime("%Y-%m-%d %H:%M:%S HKT"),
        "total_scanned": len(rows),
        "history_days": history_days,
        "summary": {
            "buy_today": buy_today,
            "sell_today": sell_today,
            "holding": holding,
        },
        "data": rows,
    }

    Path(out_file).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
