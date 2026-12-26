import os
import time
import requests
from datetime import datetime, timezone

TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")

BASE_URLS = [
    "https://fapi.binance.com",
    "https://fapi1.binance.com",
    "https://fapi2.binance.com",
]

MIN_24H_QUOTE_VOL = 15_000_000   # $15M minimum liquidity
MIN_24H_RANGE_PCT = 6.0          # At least 6% 24h high-low swing
MAX_ALERTS_PER_RUN = 2           # Top 2 strongest setups per run


def get_working_base_url():
    for base in BASE_URLS:
        try:
            r = requests.get(f"{base}/fapi/v1/time", timeout=8)
            if r.status_code == 200:
                return base
        except Exception:
            pass
    return None


def send_telegram(text):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print(text)
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    requests.post(
        url,
        json={
            "chat_id": TELEGRAM_CHAT_ID,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        },
        timeout=10,
    )


def ema(values, period):
    k = 2 / (period + 1)
    out = [values[0]]
    for v in values[1:]:
        out.append(v * k + out[-1] * (1 - k))
    return out


def rsi(closes, period=14):
    gains, losses = [], []
    for i in range(1, len(closes)):
        d = closes[i] - closes[i - 1]
        gains.append(max(d, 0.0))
        losses.append(max(-d, 0.0))
    avg_g = sum(gains[:period]) / period
    avg_l = sum(losses[:period]) / period
    for i in range(period, len(gains)):
        avg_g = (avg_g * (period - 1) + gains[i]) / period
        avg_l = (avg_l * (period - 1) + losses[i]) / period
    if avg_l == 0:
        return 100.0
    return 100.0 - (100.0 / (1.0 + avg_g / avg_l))


def atr(highs, lows, closes, period=14):
    trs = [
        max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )
        for i in range(1, len(closes))
    ]
    return sum(trs[-period:]) / period


def fmt_price(p):
    if p >= 100:
        return f"{p:.2f}"
    if p >= 1:
        return f"{p:.4f}"
    return f"{p:.6f}"


def main():
    base = get_working_base_url()
    if not base:
        send_telegram("⚠️ <b>Scanner Alert:</b> Binance blocked this runner IP (HTTP 451). Re-run or trigger via cron-job.org.")
        return

    tickers = requests.get(f"{base}/fapi/v1/ticker/24hr", timeout=15).json()
    hot = []
    for t in tickers:
        sym = t.get("symbol", "")
        if not sym.endswith("USDT") or sym in ("USDCUSDT", "FDUSDUSDT"):
            continue
        qvol = float(t.get("quoteVolume", 0))
        hi = float(t.get("highPrice", 0))
        lo = float(t.get("lowPrice", 0))
        if lo <= 0 or qvol < MIN_24H_QUOTE_VOL:
            continue
        rng = ((hi - lo) / lo) * 100.0
        if rng >= MIN_24H_RANGE_PCT:
            hot.append((sym, rng, float(t.get("priceChangePercent", 0)), qvol))

    hot.sort(key=lambda x: x[1], reverse=True)
    candidates = []

    for sym, rng, chg, qvol in hot[:40]:
        try:
            kl = requests.get(
                f"{base}/fapi/v1/klines",
                params={"symbol": sym, "interval": "15m", "limit": 60},
                timeout=10,
            ).json()
            if not isinstance(kl, list) or len(kl) < 35:
                continue

            closed = kl[:-1]
            opens = [float(c[1]) for c in closed]
            highs = [float(c[2]) for c in closed]
            lows = [float(c[3]) for c in closed]
            closes = [float(c[4]) for c in closed]
            vols = [float(c[5]) for c in closed]

            price = closes[-1]
            prev_close = closes[-2]
            e9 = ema(closes, 9)[-1]
            e21 = ema(closes, 21)[-1]
            e50 = ema(closes, 50)[-1]
            cur_rsi = rsi(closes, 14)
            cur_atr = atr(highs, lows, closes, 14)
            atr_pct = (cur_atr / price) * 100.0
            vol_ratio = vols[-1] / (sum(vols[-21:-1]) / 20.0) if sum(vols[-21:-1]) > 0 else 1.0

            side = None
            dist_to_e21 = abs(price - e21) / price * 100.0

            if e9 > e21 > e50 and 45 <= cur_rsi <= 65 and dist_to_e21 <= 1.8 and price > opens[-1] and price > prev_close:
                side = "LONG"
                sl = price - 1.5 * cur_atr
                tp1 = price + 2.0 * cur_atr
                tp2 = price + 3.2 * cur_atr
            elif e9 < e21 < e50 and 35 <= cur_rsi <= 55 and dist_to_e21 <= 1.8 and price < opens[-1] and price < prev_close:
                side = "SHORT"
                sl = price + 1.5 * cur_atr
                tp1 = price - 2.0 * cur_atr
                tp2 = price - 3.2 * cur_atr

            if side:
                score = (rng * 0.5) + (atr_pct * 4.0) + (vol_ratio * 2.0)
                candidates.append({
                    "sym": sym, "side": side, "price": price,
                    "sl": sl, "tp1": tp1, "tp2": tp2,
                    "rng": rng, "chg": chg, "atr_pct": atr_pct,
                    "rsi": cur_rsi, "vol_ratio": vol_ratio, "score": score,
                })
            time.sleep(0.08)
        except Exception:
            continue

    now_utc = datetime.now(timezone.utc).strftime("%H:%M UTC")
    if not candidates:
        send_telegram(f"⏳ <b>ZUBI Scanner ({now_utc}):</b> Active & scanning {len(hot[:40])} high-volatility coins — no clean pullback entry yet.")
        return

    candidates.sort(key=lambda x: x["score"], reverse=True)
    for s in candidates[:MAX_ALERTS_PER_RUN]:
        emoji = "🟢" if s["side"] == "LONG" else "🔴"
        msg = (
            f"⚡ <b>HIGH-VOL {s['side']} (15m Pullback)</b> {emoji}\n"
            f"<b>#{s['sym']}</b>\n"
            f"━━━━━━━━━━━━━━\n"
            f"🎯 Entry: <code>{fmt_price(s['price'])}</code>\n"
            f"🛑 SL: <code>{fmt_price(s['sl'])}</code>\n"
            f"✅ TP1: <code>{fmt_price(s['tp1'])}</code>\n"
            f"🚀 TP2: <code>{fmt_price(s['tp2'])}</code>\n"
            f"━━━━━━━━━━━━━━\n"
            f"📊 24h Swing: <b>{s['rng']:.1f}%</b> ({s['chg']:+.1f}%)\n"
            f"🔥 ATR: <b>{s['atr_pct']:.2f}%</b> | Vol: <b>{s['vol_ratio']:.1f}x</b>\n"
            f"📈 RSI(14): <b>{s['rsi']:.1f}</b> | {now_utc}"
        )
        send_telegram(msg)
        time.sleep(0.4)


if __name__ == "__main__":
    main()
