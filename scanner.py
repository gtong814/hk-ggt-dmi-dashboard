from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional
import numpy as np
import pandas as pd


def compute_adx_di_signals(
    df: pd.DataFrame,
    len_period: int = 14,
    sma_len: int = 20,
    use_adx_filter: bool = False,
    adx_min: float = 20.0,
) -> pd.DataFrame:
    """
    完全對齊 Pine Script v6 'ADX and DI - 主圖陽燭買入與雙重條件賣出':
    - 買入: +DI 上穿 -DI 後首根陽燭 (close > open)，可選 ADX >= adx_min
    - 賣出: 收市跌穿買入燭低位 (close < buyCandleLow) OR 收市跌穿向下 20 SMA (crossunder(close, sma20) and sma20 < sma20[1])
    """
    required_cols = {"open", "high", "low", "close"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"DataFrame 缺少必要欄位: {sorted(missing)}")

    out = df.copy()
    if out.empty:
        for col in [
            "di_plus",
            "di_minus",
            "adx",
            "sma20",
            "sma20_falling",
            "buy_signal",
            "sell_signal",
            "sell_reason",
            "stop_low",
            "in_position",
        ]:
            out[col] = pd.Series(dtype="object" if col == "sell_reason" else "float64")
        return out

    o = out["open"].astype(float)
    h = out["high"].astype(float)
    l = out["low"].astype(float)
    c = out["close"].astype(float)

    prev_h = h.shift(1)
    prev_l = l.shift(1)
    prev_c = c.shift(1)

    # 1. True Range 與 DM+ / DM-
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

    dm_plus = np.where(
        (dm_plus_raw > dm_minus_raw) & (dm_plus_raw > 0),
        dm_plus_raw,
        0.0,
    )
    dm_minus = np.where(
        (dm_minus_raw > dm_plus_raw) & (dm_minus_raw > 0),
        dm_minus_raw,
        0.0,
    )

    # 2. 對應 Pine 的 Wilder 遞迴平滑與 ta.sma(DX, len)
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

    di_plus = np.where(
        sm_tr == 0,
        0.0,
        (sm_dmp / np.where(sm_tr == 0, 1.0, sm_tr)) * 100.0,
    )
    di_minus = np.where(
        sm_tr == 0,
        0.0,
        (sm_dmm / np.where(sm_tr == 0, 1.0, sm_tr)) * 100.0,
    )

    di_sum = di_plus + di_minus
    dx = np.where(
        di_sum == 0,
        0.0,
        (np.abs(di_plus - di_minus) / np.where(di_sum == 0, 1.0, di_sum)) * 100.0,
    )

    adx = (
        pd.Series(dx, index=out.index)
        .rolling(window=len_period, min_periods=len_period)
        .mean()
        .to_numpy()
    )

    # 3. 20 SMA 與雙重賣出條件所需序列
    sma20 = c.rolling(window=sma_len, min_periods=sma_len).mean()
    sma20_falling = (sma20 < sma20.shift(1)).fillna(False).to_numpy()
    cross_under_sma = ((c < sma20) & (prev_c >= sma20.shift(1))).fillna(False).to_numpy()

    di_p_s = pd.Series(di_plus, index=out.index)
    di_m_s = pd.Series(di_minus, index=out.index)
    di_cross_up = ((di_p_s > di_m_s) & (di_p_s.shift(1) <= di_m_s.shift(1))).fillna(False).to_numpy()
    di_cross_down = ((di_p_s < di_m_s) & (di_p_s.shift(1) >= di_m_s.shift(1))).fillna(False).to_numpy()

    is_bullish = (c > o).to_numpy()
    adx_pass = np.ones(n, dtype=bool) if not use_adx_filter else (adx >= adx_min)

    # 4. 逐根狀態機（waitForBullish, watchSell, buyCandleLow）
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


def _safe_round(val: Any, digits: int = 3) -> Optional[float]:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    if np.isnan(f) or np.isinf(f):
        return None
    return round(f, digits)


def scan_ticker_df(
    ticker: str,
    df: pd.DataFrame,
    name: str = "",
    len_period: int = 14,
    sma_len: int = 20,
    use_adx_filter: bool = False,
    adx_min: float = 20.0,
) -> Optional[Dict[str, Any]]:
    if df is None or df.empty:
        return None

    sig_df = compute_adx_di_signals(
        df=df,
        len_period=len_period,
        sma_len=sma_len,
        use_adx_filter=use_adx_filter,
        adx_min=adx_min,
    )
    last = sig_df.iloc[-1]
    prev_close = float(sig_df["close"].iloc[-2]) if len(sig_df) >= 2 else None
    last_close = float(last["close"])
    chg_pct = (
        ((last_close - prev_close) / prev_close) * 100.0
        if prev_close not in (None, 0.0)
        else None
    )

    buy_indices = sig_df.index[sig_df["buy_signal"]].tolist()
    sell_indices = sig_df.index[sig_df["sell_signal"]].tolist()

    last_buy_date = str(buy_indices[-1])[:10] if buy_indices else None
    last_buy_price = (
        _safe_round(sig_df.loc[buy_indices[-1], "close"], 3) if buy_indices else None
    )
    last_sell_date = str(sell_indices[-1])[:10] if sell_indices else None

    # 計算當前追蹤區間盈虧（若仍在 watchSell / in_position，以最近一次 buy_signal 收市價為基準）
    pnl_pct: Optional[float] = None
    if bool(last["in_position"]) and last_buy_price not in (None, 0.0):
        pnl_pct = round(((last_close - float(last_buy_price)) / float(last_buy_price)) * 100.0, 2)

    status_label = (
        "今日買入"
        if bool(last["buy_signal"])
        else ("今日賣出" if bool(last["sell_signal"]) else ("持倉中" if bool(last["in_position"]) else "觀望"))
    )

    return {
        "ticker": str(ticker),
        "name": name,
        "date": str(sig_df.index[-1])[:10],
        "status": status_label,
        "close": _safe_round(last_close, 3),
        "chg_pct": _safe_round(chg_pct, 2),
        "in_position": bool(last["in_position"]),
        "buy_signal": bool(last["buy_signal"]),
        "sell_signal": bool(last["sell_signal"]),
        "sell_reason": str(last["sell_reason"] or ""),
        "stop_low": _safe_round(last["stop_low"], 3),
        "buy_date": last_buy_date,
        "buy_price": last_buy_price,
        "last_sell_date": last_sell_date,
        "pnl_pct": pnl_pct,
        "di_plus": _safe_round(last["di_plus"], 2),
        "di_minus": _safe_round(last["di_minus"], 2),
        "adx": _safe_round(last["adx"], 2),
        "sma20": _safe_round(last["sma20"], 3),
        "sma20_falling": bool(last["sma20_falling"]),
    }


def run_scanner(
    items: Iterable[Dict[str, Any]],
    len_period: int = 14,
    sma_len: int = 20,
    use_adx_filter: bool = False,
    adx_min: float = 20.0,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for item in items:
        row = scan_ticker_df(
            ticker=str(item.get("ticker", "")),
            df=item.get("df"),
            name=str(item.get("name", "")),
            len_period=len_period,
            sma_len=sma_len,
            use_adx_filter=use_adx_filter,
            adx_min=adx_min,
        )
        if row is not None:
            results.append(row)
    return results
