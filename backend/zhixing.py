"""知行合一白黄线策略指标与信号。仅用于研究/模拟，不构成交易指令。"""
import pandas as pd
import numpy as np


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    x = df.sort_values("trade_date").copy()
    for c in ("open", "high", "low", "close", "vol"):
        x[c] = pd.to_numeric(x[c], errors="coerce")
    # 白线：双重 EMA(10)；黄线：四条均线的算术平均。
    x["white"] = x["close"].ewm(span=10, adjust=False).mean().ewm(span=10, adjust=False).mean()
    x["yellow"] = sum(x["close"].rolling(n).mean() for n in (14, 28, 57, 114)) / 4
    low_n = x["low"].rolling(9).min()
    high_n = x["high"].rolling(9).max()
    rsv = ((x["close"] - low_n) / (high_n - low_n).replace(0, np.nan) * 100).fillna(50)
    x["k"] = rsv.ewm(alpha=1/3, adjust=False).mean()
    x["d"] = x["k"].ewm(alpha=1/3, adjust=False).mean()
    x["j"] = 3 * x["k"] - 2 * x["d"]
    x["vol_ma5"] = x["vol"].rolling(5).mean()
    x["prev_yellow"] = x["yellow"].shift(1)
    x["prev_close"] = x["close"].shift(1)
    x["prev_white"] = x["white"].shift(1)
    return x


def screen_history(df: pd.DataFrame):
    if df is None or len(df) < 120:
        return None
    x = add_indicators(df).dropna(subset=["yellow", "white", "j", "vol_ma5"])
    if len(x) < 2:
        return None
    last, prev = x.iloc[-1], x.iloc[-2]
    if not (last["white"] > last["yellow"]):
        return None
    if last["yellow"] <= 0:
        return None
    high_ratio = (float(last["high"]) / float(last["yellow"]) - 1) * 100
    # 暂定参数：两线距离不超过3%；视频未给出精确阈值。
    line_gap = abs(float(last["white"]) / float(last["yellow"]) - 1) * 100
    if high_ratio < 0 or high_ratio > 30 or line_gap > 3:
        return None
    # 暂定“放量大跌”排除：近5日出现跌幅<=-3%且成交量>=5日均量1.5倍。
    recent = x.tail(5)
    pct = recent["close"].pct_change() * 100
    heavy_down = ((pct <= -3) & (recent["vol"] >= recent["vol_ma5"] * 1.5)).any()
    if heavy_down:
        return None
    # 首次回踩近似定义：昨日收盘在黄线上方，今日最低触及黄线附近，
    # 收盘仍在黄线-1.5%以上；量缩且J<13。
    first_pullback = (
        float(prev["close"]) > float(prev["prev_yellow"])
        and float(last["low"]) <= float(last["yellow"]) * 1.01
        and float(last["close"]) >= float(last["yellow"]) * 0.985
    )
    volume_shrinking = float(last["vol"]) < float(last["vol_ma5"])
    if not (first_pullback and volume_shrinking and float(last["j"]) < 13):
        return None
    return {
        "signal": "模拟观察买入",
        "close": round(float(last["close"]), 3),
        "white": round(float(last["white"]), 3),
        "yellow": round(float(last["yellow"]), 3),
        "j": round(float(last["j"]), 2),
        "high_to_yellow_pct": round(high_ratio, 2),
        "line_gap_pct": round(line_gap, 2),
        "volume_ratio": round(float(last["vol"] / last["vol_ma5"]), 2),
        "trade_date": str(last["trade_date"]),
        "reason": "白线在黄线上方；首次回踩黄线附近；缩量；J<13（含暂定参数）"
    }
