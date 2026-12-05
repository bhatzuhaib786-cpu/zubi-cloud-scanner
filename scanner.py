import os
import time
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timezone

TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")

BASE_URL = "https://fapi.binance.com"
TOP_PAIRS_LIMIT = 45
MIN_24H_QUOTE_VOL = 15_000_000  # $15M minimum liquidity
MAX_SIGNALS_PER_SCAN = 3
RR_TARGET = 1.3  # High-win-rate 1.3R target


def send_telegram(text: str):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("Missing Telegram credentials.")
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    try:
        r = requests.post(url, json=payload, timeout=15)
        print("Telegram status:", r.status_code)
    except Exception as e:
        print("Telegram error:", e)


def get_top_symbols():
    """Fetch top liquid perpetual futures symbols from Binance public API (zero auth)."""
    r = requests.get(f"{BASE_URL}/fapi/v1/ticker/24hr", timeout=15)
    r.raise_for_status()
    tickers = r.json()

    zero_fee_candidates = []
    usdt_candidates = []

    for t in tickers:
        sym = t.get("symbol", "")
        if "_" in sym:  # Skip quarterly delivery contracts
            continue
        try:
            q_vol = float(t.get("quoteVolume", 0))
            pct_chg = abs(float(t.get("priceChangePercent", 0)))
        except (ValueError, TypeError):
            continue

        if q_vol < MIN_24H_QUOTE_VOL or pct_chg < 1.2:
            continue

        # Prioritize USDC and U (0% maker fee promo pairs) first
        if sym.endswith("USDC") or sym.endswith("U"):
            zero_fee_candidates.append((sym, q_vol, pct_chg))
        elif sym.endswith("USDT"):
            usdt_candidates.append((sym, q_vol, pct_chg))

    zero_fee_candidates.sort(key=lambda x: x[1], reverse=True)
    usdt_candidates.sort(key=lambda x: x[1], reverse=True)

    combined = zero_fee_candidates[:20] + usdt_candidates[:TOP_PAIRS_LIMIT]
    seen = set()
    ordered = []
    for sym, q_vol, pct_chg in combined:
        if sym not in seen:
            seen.add(sym)
            ordered.append((sym, q_vol, pct_chg))
    return ordered[:TOP_PAIRS_LIMIT]


def fetch_klines(symbol: str, interval: str, limit: int = 80) -> pd.DataFrame:
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    r = requests.get(f"{BASE_URL}/fapi/v1/klines", params=params, timeout=12)
    r.raise_for_status()
    raw = r.json()
    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_vol", "trades", "taker_base", "taker_quote", "ignore"
    ]
    df = pd.DataFrame(raw, columns=cols)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    return df


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def analyze_symbol(symbol: str, q_vol: float, pct_chg: float):
    df_1h = fetch_klines(symbol, "1h", 70)
    df_30m = fetch_klines(symbol, "30m", 70)

    if len(df_1h) < 55 or len(df_30m) < 55:
        return None

    # 1H Trend Filter (use last closed candle -2)
    df_1h["ema20"] = df_1h["close"].ewm(span=20, adjust=False).mean()
    df_1h["ema50"] = df_1h["close"].ewm(span=50, adjust=False).mean()
    df_1h["rsi"] = compute_rsi(df_1h["close"], 14)

    h1 = df_1h.iloc[-2]
    h1_bull = h1["ema20"] > h1["ema50"] and h1["close"] > h1["ema20"] and 50 <= h1["rsi"] <= 72
    h1_bear = h1["ema20"] < h1["ema50"] and h1["close"] < h1["ema20"] and 28 <= h1["rsi"] <= 50

    if not (h1_bull or h1_bear):
        return None

    # 30M Momentum & Pullback-Continuation Trigger
    df_30m["ema9"] = df_30m["close"].ewm(span=9, adjust=False).mean()
    df_30m["ema21"] = df_30m["close"].ewm(span=21, adjust=False).mean()
    df_30m["rsi"] = compute_rsi(df_30m["close"], 14)
    df_30m["atr"] = compute_atr(df_30m, 14)
    df_30m["vol_ma"] = df_30m["volume"].rolling(20).mean()

    c = df_30m.iloc[-2]   # Last closed 30m candle
    prev = df_30m.iloc[-3]
    live_price = df_30m.iloc[-1]["close"]

    if pd.isna(c["vol_ma"]) or c["vol_ma"] == 0 or pd.isna(c["atr"]) or c["atr"] == 0:
        return None

    vol_ratio = c["volume"] / c["vol_ma"]
    if vol_ratio < 1.35:  # Require real momentum volume surge
        return None

    candle_range = c["high"] - c["low"]
    if candle_range == 0:
        return None
    body_ratio = abs(c["close"] - c["open"]) / candle_range
    if body_ratio < 0.45:  # Reject weak doji/wick traps
        return None

    atr = c["atr"]
    score = 0

    if h1_bull and c["ema9"] > c["ema21"] and c["close"] > c["open"] and c["close"] > prev["high"]:
        if not (48 <= c["rsi"] <= 69):
            return None
        side = "LONG"
        # Maker Limit Entry placed slightly below live price for 0% / lowest maker fee fill
        entry = round(min(live_price, c["close"]) - (0.12 * atr), 6)
        sl = round(entry - (1.25 * atr), 6)
        tp = round(entry + (1.25 * atr * RR_TARGET), 6)
        score = vol_ratio * 10 + pct_chg + (c["rsi"] - 45) * 0.2

    elif h1_bear and c["ema9"] < c["ema21"] and c["close"] < c["open"] and c["close"] < prev["low"]:
        if not (31 <= c["rsi"] <= 52):
            return None
        side = "SHORT"
        # Maker Limit Entry placed slightly above live price for 0% / lowest maker fee fill
        entry = round(max(live_price, c["close"]) + (0.12 * atr), 6)
        sl = round(entry + (1.25 * atr), 6)
        tp = round(entry - (1.25 * atr * RR_TARGET), 6)
        score = vol_ratio * 10 + pct_chg + (55 - c["rsi"]) * 0.2
    else:
        return None

    fee_tag = "0% MAKER FEE (USDC/U)" if (symbol.endswith("USDC") or symbol.endswith("U")) else "LOW MAKER FEE (LIMIT)"
    if symbol.endswith("USDC") or symbol.endswith("U"):
        score += 5  # Bonus priority for 0% maker fee pairs

    return {
        "symbol": symbol,
        "side": side,
        "entry": entry,
        "sl": sl,
        "tp": tp,
        "vol_ratio": round(vol_ratio, 2),
        "rsi_30m": round(c["rsi"], 1),
        "pct_24h": round(pct_chg, 1),
        "fee_tag": fee_tag,
        "score": round(score, 2),
    }


def main():
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    print(f"[{now_utc}] Starting ZUBI Binance Futures 30m/1h Scan...")

    symbols = get_top_symbols()
    setups = []

    for sym, q_vol, pct_chg in symbols:
        try:
            res = analyze_symbol(sym, q_vol, pct_chg)
            if res:
                setups.append(res)
            time.sleep(0.08)  # Respect public rate limits
        except Exception as e:
            print(f"Error on {sym}: {e}")

    setups.sort(key=lambda x: x["score"], reverse=True)
    top_setups = setups[:MAX_SIGNALS_PER_SCAN]

    print(f"Scanned {len(symbols)} pairs | Found {len(setups)} valid setups.")

    if not top_setups:
        return  # Stay silent when market is choppy so you only get clean alerts

    lines = [
        f"⚡ <b>ZUBI BINANCE SNIPER (30M/1H)</b>",
        f"🕒 <code>{now_utc}</code> | Scanned: {len(symbols)} pairs\n",
    ]

    for idx, s in enumerate(top_setups, 1):
        icon = "🟢" if s["side"] == "LONG" else "🔴"
        lines.append(
            f"{idx}. {icon} <b>{s['symbol']} — {s['side']}</b>\n"
            f"   🏷 <i>{s['fee_tag']}</i>\n"
            f"   🎯 <b>Limit Entry:</b> <code>{s['entry']}</code>\n"
            f"   ✅ <b>Take Profit (1.3R):</b> <code>{s['tp']}</code>\n"
            f"   🛑 <b>Stop Loss:</b> <code>{s['sl']}</code>\n"
            f"   📊 Vol Surge: <b>{s['vol_ratio']}x</b> | 30m RSI: <b>{s['rsi_30m']}</b> | 24h Move: <b>{s['pct_24h']}%</b>\n"
        )

    lines.append("💡 <i>Use Post-Only / Limit order at Entry for 0% or lowest maker fee. No API link to Binance.</i>")
    send_telegram("\n".join(lines))


if __name__ == "__main__":
    main()
