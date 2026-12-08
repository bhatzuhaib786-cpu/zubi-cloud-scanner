import os
import json
import time
import urllib.request
from datetime import datetime, timezone

TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "").strip()

STATE_FILE = "cooldown_state.json"
COOLDOWN_SEC = 1800            # 30 min cooldown per coin
MIN_24H_QUOTE_VOL = 3_000_000  # $3M+ 24h volume (catches active low-caps & mid-caps)
MAX_PAIRS_TO_SCAN = 120        # Top 120 most volatile/active USDT pairs
VOL_SPIKE_MULT = 3.0           # Current 5m volume >= 3.0x average of previous 12 5m candles
MIN_CANDLE_MOVE_PCT = 0.75     # Minimum 0.75% 5m impulse move
MAX_CANDLE_MOVE_PCT = 3.20     # Skip if already moved >3.2% (prevents chasing late wicks)
TP1_PCT = 0.020                # +2.0% TP1 (close 50% & move SL to entry)
TP2_PCT = 0.030                # +3.0% TP2
SL_PCT = 0.015                 # -1.5% Stop Loss

# Official Binance public market data mirror (bypasses US GitHub runner HTTP 451)
BINANCE_DATA_API = "https://data-api.binance.vision"


def fetch_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=12) as resp:
        return json.loads(resp.read().decode("utf-8"))


def send_telegram(text):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("Missing Telegram credentials.")
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = json.dumps({
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=12) as resp:
        resp.read()


def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f)


def get_active_symbols():
    tickers = fetch_json(f"{BINANCE_DATA_API}/api/v3/ticker/24hr")
    excluded_bases = ("USDC", "FDUSD", "TUSD", "BUSD", "USDP", "DAI", "EUR", "AEUR", "PAXG", "WBTC")
    candidates = []

    for t in tickers:
        sym = t.get("symbol", "")
        if not sym.endswith("USDT"):
            continue
        base = sym[:-4]
        if base in excluded_bases or base.endswith(("UP", "DOWN", "BULL", "BEAR")):
            continue

        qvol = float(t.get("quoteVolume", 0))
        pct = abs(float(t.get("priceChangePercent", 0)))
        if qvol >= MIN_24H_QUOTE_VOL:
            score = pct * (qvol ** 0.25)
            candidates.append((score, sym))

    candidates.sort(reverse=True)
    return [sym for _, sym in candidates[:MAX_PAIRS_TO_SCAN]]


def check_symbol(symbol):
    klines = fetch_json(f"{BINANCE_DATA_API}/api/v3/klines?symbol={symbol}&interval=5m&limit=20")
    if len(klines) < 16:
        return None

    prev_candles = klines[-14:-2]
    closed_c = klines[-2]
    live_c = klines[-1]

    avg_vol = sum(float(c[7]) for c in prev_candles) / len(prev_candles)
    if avg_vol <= 0:
        return None

    c = live_c if float(live_c[7]) > float(closed_c[7]) else closed_c
    o = float(c[1])
    h = float(c[2])
    l = float(c[3])
    close = float(c[4])
    qvol = float(c[7])

    vol_ratio = qvol / avg_vol
    if vol_ratio < VOL_SPIKE_MULT:
        return None

    move_pct = ((close - o) / o) * 100.0
    abs_move = abs(move_pct)
    if abs_move < MIN_CANDLE_MOVE_PCT or abs_move > MAX_CANDLE_MOVE_PCT:
        return None

    range_high = max(float(x[2]) for x in prev_candles)
    range_low = min(float(x[3]) for x in prev_candles)

    candle_range = h - l
    if candle_range <= 0:
        return None

    if move_pct > 0 and close > range_high and ((close - l) / candle_range) >= 0.70:
        tp1 = close * (1 + TP1_PCT)
        tp2 = close * (1 + TP2_PCT)
        sl = close * (1 - SL_PCT)
        return ("LONG", close, tp1, tp2, sl, vol_ratio, move_pct)

    if move_pct < 0 and close < range_low and ((h - close) / candle_range) >= 0.70:
        tp1 = close * (1 - TP1_PCT)
        tp2 = close * (1 - TP2_PCT)
        sl = close * (1 + SL_PCT)
        return ("SHORT", close, tp1, tp2, sl, vol_ratio, move_pct)

    return None


def fmt_price(p):
    if p >= 100:
        return f"{p:.2f}"
    if p >= 1:
        return f"{p:.4f}"
    if p >= 0.01:
        return f"{p:.5f}"
    return f"{p:.6f}"


def main():
    now_ts = int(time.time())
    state = load_state()
    state = {k: v for k, v in state.items() if now_ts - v < COOLDOWN_SEC}

    symbols = get_active_symbols()
    signals_sent = 0

    for sym in symbols:
        if sym in state:
            continue
        try:
            res = check_symbol(sym)
        except Exception:
            continue

        if res:
            side, entry, tp1, tp2, sl, vol_ratio, move_pct = res
            icon = "🟢" if side == "LONG" else "🔴"
            sign = "+" if side == "LONG" else "-"
            msg = (
                f"{icon} <b>{side} {sym}</b> (ZUBI v9.0 Impulse)\n\n"
                f"📍 <b>Entry (Market):</b> <code>{fmt_price(entry)}</code>\n"
                f"🎯 <b>TP1 ({sign}2.0%):</b> <code>{fmt_price(tp1)}</code>\n"
                f"🎯 <b>TP2 ({sign}3.0%):</b> <code>{fmt_price(tp2)}</code>\n"
                f"🛑 <b>SL (1.5%):</b> <code>{fmt_price(sl)}</code>\n\n"
                f"⚡ <b>5m Vol Spike:</b> {vol_ratio:.1f}x | <b>Move:</b> {move_pct:+.2f}%\n"
                f"🛡 <i>At TP1: close 50% &amp; move SL to entry. Exit if stalled 15m.</i>"
            )
            send_telegram(msg)
            state[sym] = now_ts
            signals_sent += 1
            if signals_sent >= 3:
                break
        time.sleep(0.05)

    save_state(state)
    utc_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    print(f"[{utc_str}] Scanned {len(symbols)} active pairs | Signals sent: {signals_sent}")


if __name__ == "__main__":
    main()
