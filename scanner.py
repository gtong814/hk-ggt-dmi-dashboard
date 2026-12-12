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
