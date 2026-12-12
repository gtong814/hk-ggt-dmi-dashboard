in_position = False
buy_candle_low = None
buy_date = None

signals = []  # 記錄每日訊號狀態

for i in range(1, len(df)):
    close_price = df["Close"].iloc[i]
    low_price = df["Low"].iloc[i]
    curr_date = df.index[i]

    signal = ""

    # 1. 未持倉：檢查買入訊號（保留你原本的 DMI + 陽燭條件）
    if not in_position:
        if buy_condition.iloc[i]:  # 替換為你原本的買入條件變數
            in_position = True
            buy_candle_low = low_price  # 鎖定買入訊號燭的最低價作為防守位
            buy_date = curr_date
            signal = "BUY"

    # 2. 已持倉：檢查賣出訊號（收市價低於買入訊號燭低位）
    elif in_position:
        if close_price < buy_candle_low:
            signal = "SELL"
            in_position = False
            buy_candle_low = None
            buy_date = None

    signals.append(signal)
