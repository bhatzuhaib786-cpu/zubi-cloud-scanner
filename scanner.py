import os
import json
import time
import requests
import numpy as np
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")

BASE_URL = "https://contract.mexc.com/api/v1/contract"
HEADERS = {"User-Agent": "Mozilla/5.0 (ZubiSniperCloud/7.0)"}
STATE_FILE = "alert_cache.json"

SL_ATR_MULT = 1.4
TP1_RR = 1.5
TP2_RR = 2.5
MIN_SL_PCT = 0.65
COOLDOWN_SECONDS = 7200


def send_telegram(text: str):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram credentials missing.\n", text)
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    try:
        requests.post(url, json=payload, timeout=10)
    except Exception as e:
        print(f"Telegram error: {e}")


def load_cache() -> dict:
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_cache(cache: dict):
    now = time.time()
    cleaned = {k: v for k, v in cache.items() if now - v < COOLDOWN_SECONDS}
    with open(STATE_FILE, "w") as f:
        json.dump(cleaned, f)


def get_contracts_and_tickers():
    c_resp = requests.get(f"{BASE_URL}/detail", headers=HEADERS, timeout=12).json()
    contracts = {}
    for item in c_resp.get("data", []):
        sym = item.get("symbol", "")
        if not sym.endswith("_USDT") or item.get("state") != 0:
            continue
        if "STOCK" in sym.upper():
            continue
        maker = float(item.get("makerFeeRate", 0.0002))
        taker = float(item.get("takerFeeRate", 0.0006))
        max_lev = int(item.get("maxLeverage", 0))
        contracts[sym] = {
            "zero_fee": (maker == 0.0 or taker == 0.0),
            "max_lev": max_lev,
        }

    t_resp = requests.get(f"{BASE_URL}/ticker", headers=HEADERS, timeout=12).json()
    tickers = {}
    for t in t_resp.get("data", []):
        sym = t.get("symbol", "")
        if sym in contracts:
            tickers[sym] = {
                "last": float(t.get("lastPrice", 0)),
                "rise_fall": float(t.get("riseFallRate", 0)) * 100,
                "amount24": float(t.get("amount24", 0)),
                "zero_fee": contracts[sym]["zero_fee"],
                "max_lev": contracts[sym]["max_lev"],
            }
    return tickers


def fetch_klines(symbol: str, interval: str, limit: int = 80):
    url = f"{BASE_URL}/kline/{symbol}"
    params = {"interval": interval, "limit": limit}
    r = requests.get(url, params=params, headers=HEADERS, timeout=8)
    data = r.json().get("data", {})
    if not data or "close" not in data or len(data["close"]) < 55:
        return None
    return {
        "open": np.array(data["open"], dtype=float),
        "high": np.array(data["high"], dtype=float),
        "low": np.array(data["low"], dtype=float),
        "close": np.array(data["close"], dtype=float),
        "vol": np.array(data["vol"], dtype=float),
    }


def ema(arr: np.ndarray, period: int) -> np.ndarray:
    alpha = 2.0 / (period + 1)
    out = np.zeros_like(arr)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + (1 - alpha) * out[i - 1]
    return out


def rsi(arr: np.ndarray, period: int = 14) -> float:
    deltas = np.diff(arr)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = np.mean(gains[-period:])
    avg_loss = np.mean(losses[-period:])
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> float:
    tr = np.maximum(
        high[1:] - low[1:],
        np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1])),
    )
    return float(np.mean(tr[-period:]))


def analyze_symbol(sym: str, meta: dict):
    try:
        k5 = fetch_klines(sym, "Min5", 70)
        k60 = fetch_klines(sym, "Min60", 60)
        if not k5 or not k60:
            return None

        c5, h5, l5, o5, v5 = k5["close"], k5["high"], k5["low"], k5["open"], k5["vol"]
        c60 = k60["close"]

        ema50_1h = ema(c60, 50)[-1]
        trend_1h = "UP" if c60[-1] > ema50_1h else "DOWN"

        ema21_5m = ema(c5, 21)
        ema50_5m = ema(c5, 50)
        curr_rsi = rsi(c5, 14)
        curr_atr = atr(h5, l5, c5, 14)

        price = c5[-1]
        prev_close = c5[-2]
        vol_ratio = v5[-1] / (np.mean(v5[-20:-1]) + 1e-9)

        if curr_atr <= 0 or price <= 0:
            return None

        direction = None
        score = 0

        if trend_1h == "UP" and ema21_5m[-1] > ema50_5m[-1] and price > ema50_5m[-1]:
            pulled_back = min(l5[-3:]) <= ema21_5m[-1] * 1.003
            bouncing = price > prev_close and c5[-1] > o5[-1]
            if pulled_back and bouncing and 42 <= curr_rsi <= 62 and vol_ratio >= 1.15:
                direction = "LONG"
                score = 80 + min(15, int(vol_ratio * 5))

        elif trend_1h == "DOWN" and ema21_5m[-1] < ema50_5m[-1] and price < ema50_5m[-1]:
            pulled_back = max(h5[-3:]) >= ema21_5m[-1] * 0.997
            rejecting = price < prev_close and c5[-1] < o5[-1]
            if pulled_back and rejecting and 38 <= curr_rsi <= 58 and vol_ratio >= 1.15:
                direction = "SHORT"
                score = 80 + min(15, int(vol_ratio * 5))

        if not direction:
            return None

        sl_dist = curr_atr * SL_ATR_MULT
        sl_pct = (sl_dist / price) * 100
        if sl_pct < MIN_SL_PCT:
            return None

        if direction == "LONG":
            sl = price - sl_dist
            tp1 = price + (sl_dist * TP1_RR)
            tp2 = price + (sl_dist * TP2_RR)
        else:
            sl = price + sl_dist
            tp1 = price - (sl_dist * TP1_RR)
            tp2 = price - (sl_dist * TP2_RR)

        is_high_vol = abs(meta["rise_fall"]) >= 6.0 or vol_ratio >= 2.0
        mode = "MODE_B_VOL" if (is_high_vol and not meta["zero_fee"]) else "MODE_A_ZERO"

        return {
            "symbol": sym,
            "direction": direction,
            "mode": mode,
            "zero_fee": meta["zero_fee"],
            "max_lev": meta["max_lev"],
            "change_24h": meta["rise_fall"],
            "price": price,
            "sl": sl,
            "tp1": tp1,
            "tp2": tp2,
            "rsi": curr_rsi,
            "vol_ratio": vol_ratio,
            "score": score,
        }
    except Exception:
        return None


def main():
    start_ts = time.time()
    tickers = get_contracts_and_tickers()
    cache = load_cache()

    zero_fee_pool = [
        (s, m) for s, m in tickers.items()
        if m["zero_fee"] and m["amount24"] >= 2_000_000
    ]
    zero_fee_pool.sort(key=lambda x: x[1]["amount24"], reverse=True)

    vol_pool = [
        (s, m) for s, m in tickers.items()
        if abs(m["rise_fall"]) >= 5.0 and m["amount24"] >= 3_000_000
    ]
    vol_pool.sort(key=lambda x: abs(x[1]["rise_fall"]), reverse=True)

    candidates = {}
    for s, m in zero_fee_pool[:45] + vol_pool[:25]:
        candidates[s] = m

    results = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = {pool.submit(analyze_symbol, s, m): s for s, m in candidates.items()}
        for fut in as_completed(futures):
            res = fut.result()
            if res:
                cache_key = f"{res['symbol']}_{res['direction']}"
                if cache_key not in cache:
                    results.append(res)

    results.sort(key=lambda x: (x["score"], x["vol_ratio"]), reverse=True)
    top_signals = results[:4]

    elapsed = round(time.time() - start_ts, 1)
    now_utc = datetime.now(timezone.utc).strftime("%H:%M UTC")

    if not top_signals:
        print(f"[{now_utc}] Scanned {len(candidates)} pairs in {elapsed}s — No new clean setups.")
        save_cache(cache)
        return

    for sig in top_signals:
        cache[f"{sig['symbol']}_{sig['direction']}"] = time.time()

        if sig["mode"] == "MODE_A_ZERO":
            header = "🟦 <b>MODE A: ZERO-FEE SNIPER</b>"
        else:
            header = "🔥 <b>MODE B: HIGH-VOLATILITY MOVER</b>"

        dir_badge = "🟢 <b>LONG (UP)</b>" if sig["direction"] == "LONG" else "🔴 <b>SHORT (DOWN)</b>"
        fee_tag = "✅ 0% FEE" if sig["zero_fee"] else f"⚡ {sig['change_24h']:+.1f}% 24h"
        dec = 6 if sig["price"] < 0.1 else (4 if sig["price"] < 10 else 2)

        msg = (
            f"{header}\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"🪙 <b>{sig['symbol']}</b> | {dir_badge}\n"
            f"🏷 {fee_tag} | Max Lev: {sig['max_lev']}x | Score: {sig['score']}/100\n\n"
            f"🎯 <b>Entry Zone:</b> <code>{sig['price']:.{dec}f}</code>\n"
            f"🛑 <b>Stop Loss:</b> <code>{sig['sl']:.{dec}f}</code>\n"
            f"💰 <b>TP 1 (1.5R):</b> <code>{sig['tp1']:.{dec}f}</code>\n"
            f"🚀 <b>TP 2 (2.5R):</b> <code>{sig['tp2']:.{dec}f}</code>\n\n"
            f"📊 RSI(14): {sig['rsi']:.1f} | Vol Surge: {sig['vol_ratio']:.1f}x\n"
            f"⏱ Scanned {len(candidates)} pairs in {elapsed}s ({now_utc})"
        )
        send_telegram(msg)
        print(f"Sent alert: {sig['symbol']} {sig['direction']}")

    save_cache(cache)


if __name__ == "__main__":
    main()
