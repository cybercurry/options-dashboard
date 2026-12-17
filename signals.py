"""
Signals engine — a headless, Streamlit-free scan that finds wheel-strategy premium-selling
opportunities across the watchlist and ranks them. Used by BOTH:
  • build_json.py  (the cron-job.org-driven GitHub Actions build → writes site/data/signals.json
    and publishes to the `data` branch; this is the LIVE optionintel.app pipeline), and
  • the Signals tab in app.py (the kept-as-backup Streamlit app; a live "Scan now" button).

Design (per Jay, watchlist-only mode — no IBKR portfolio):
  • Universe  = watchlist.json (the established names of interest).
  • Core      = cash-secured PUTs (CSP) for cashflow; covered CALLs (CC) as an "if you hold it"
                secondary list. LEAP is a long buy, not premium, so it's out of scope here.
  • Real data = Tradier chains with vendor greeks (delta/IV) + Tradier daily history for the
                median gate. yfinance only for sector + earnings date (context, not the trade).
  • Per-trade premium %% = CSP: put-mid / strike ; CC: call-mid / spot. Floor 1.2%, strong ≥1.5%.
  • Gates (the SAME rules as the rest of the app): Δ≈0.30, 21-45 DTE, median rule (CSP below the
    20-day median, CC above), liquidity (OI + tight spread), earnings blackout before expiry.
  • Capital-independent: this module ranks opportunities. Position sizing to real capital happens
    in the UI, so the cron never needs to know account balances.

Everything degrades quietly: one bad ticker never aborts the scan.
"""

import datetime
import math
import statistics

import tradier

# ── tunable parameters (one place) ───────────────────────────────────────────────
P = {
    # CSP / CC (the wheel)
    "dte_lo": 21, "dte_hi": 45, "dte_opt": 30,
    "delta_opt": 0.30, "delta_lo": 0.20, "delta_hi": 0.45,   # CSP target ~0.30; window matches Screener
    "cc_delta_opt": 0.20,        # CC sells ~10Δ FURTHER OTM than the CSP (0.30) — lower delta, room in an uptrend
    "min_premium": 0.015,        # 1.5% per-trade floor — premium ÷ basis (CSP: strike, CC: spot)
    "strong_premium": 0.020,     # 2.0%+ = flagged strong (kept above the 1.5% floor)
    "min_oi": 100,
    "max_spread_pct": 0.15,      # (ask-bid)/mid
    "earnings_blackout": True,   # no new position within `earnings_blackout_days` of earnings
    "earnings_blackout_days": 7, # Jay's rule: skip only in the 7 days BEFORE an earnings call
    "iv_anchor": 0.30, "iv_high": 0.60,   # vol buckets: <30 anchor · 30-60 med · ≥60 high
    "max_per_sector": 2,         # shortlist diversification
    "shortlist_n": 10,
    "median_lo": 0.30, "median_hi": 0.70,   # graded %B median-placement bands (0–3); ≥2 = right side for a green
    # mean-reversion timing (criteria doc §10) — lookback windows
    "mr_bb_lookback": 3,         # BB %B peak/trough within the last 3 sessions
    "mr_rsi_lookback": 5,        # RSI >70 / <30 rollover within the last 5 sessions
    "mr_candle_lookback": 3,     # candle-reversal search window (Jay: "3 days trading")
    # LEAP (growth + PMCC basis) — long-dated DEEP-ITM call. Floor Δ 0.78, but TARGET deeper (0.85):
    # lower delta = more time value, and the whole point is to minimise rented-time burn. Deep ITM.
    "leap_dte_lo": 180, "leap_dte_hi": 900, "leap_dte_opt": 542,
    "leap_delta_opt": 0.85, "leap_delta_lo": 0.78, "leap_delta_hi": 0.92,
    "leap_backstop_ext_share": 0.45,  # HARD GATE: reject time value > 45% of premium (TARGET ≤40%; deep-ITM)
    "leap_max_spread_pct": 0.08,      # HARD GATE: reject a LEAP whose bid/ask spread > 8% of mid (illiquid)
    # Below the gate, extrinsic (≤25→4·≤33→3·≤40→2·≤45→1) and carry (≤8→3·≤12→2·≤16→1) are SCORE points,
    # not gates (Jay 27 Aug). Trend gate = price>200MA AND 50>200 only — below the 50-MA is fine
    # (a pullback inside the uptrend, criteria §2). Score is graded 0-11; a LEAP never reads red.
}


# ── small helpers ────────────────────────────────────────────────────────────────
def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _mid(bid, ask):
    b, a = _f(bid), _f(ask)
    if b is None or a is None or a <= 0:
        return None
    if b <= 0:
        return a / 2.0        # no bid → half the ask as a conservative mark
    return (a + b) / 2.0


def _spread_pct(bid, ask):
    b, a = _f(bid), _f(ask)
    m = _mid(bid, ask)
    if b is None or a is None or not m:
        return None
    return (a - b) / m if m else None


def pick_expiry(exps, today):
    """Wheel expiry. ROUND UP to the nearest expiry AT OR ABOVE the ~30-DTE target (so a 35- or 38-day
    beats a 28-day), staying inside the 21–45 window. If nothing in the window sits at/above the target,
    take the longest-dated one in the window (closest from below). Falls back to the nearest future
    expiry when the window is empty."""
    dated = []
    for e in exps:
        try:
            d = (datetime.date.fromisoformat(e) - today).days
        except Exception:
            continue
        dated.append((d, e))
    if not dated:
        return None, None
    inwin = [(d, e) for d, e in dated if P["dte_lo"] <= d <= P["dte_hi"]]
    pool = inwin or [(d, e) for d, e in dated if d > 0]
    if not pool:
        return None, None
    at_or_above = [(d, e) for d, e in pool if d >= P["dte_opt"]]
    if at_or_above:
        d, e = min(at_or_above, key=lambda t: t[0])    # nearest expiry ≥ target — round up (35 over 28)
    else:
        d, e = max(pool, key=lambda t: t[0])           # none ≥ target → longest available (closest below)
    return e, d


def vol_bucket(iv):
    if iv is None:
        return "—"
    if iv < P["iv_anchor"]:
        return "anchor"
    if iv <= P["iv_high"]:
        return "med"
    return "high"


def _sma20_pctb(closes):
    """20-day SMA (the 'median' midline the whole app gates on) and Bollinger %B for context.
    Returns (sma20, pct_b) or (None, None)."""
    c = [x for x in closes if x is not None]
    if len(c) < 20:
        return None, None
    window = c[-20:]
    sma = sum(window) / 20.0
    sd = statistics.pstdev(window)
    if sd == 0:
        return sma, 0.5
    lower = sma - 2 * sd
    pctb = (c[-1] - lower) / (4 * sd)
    return sma, pctb


# ── technicals for the §10 mean-reversion timing signal ──────────────────────────
# Plain-Python ports of app.py's calc_rsi / calc_bb_pctb / _candle_reversal /
# _mean_reversion_score, so the SAME rules drive the Signals tab, Overview, Screener
# AND the static site — one engine, one source of truth (criteria doc §10).
_IND_CACHE = {}   # ticker -> indicator bundle, cleared at the start of every scan()

# Carry-forward indicators: when a ticker's daily-history fetch misses this cycle (Tradier rate-limit
# starvation under a large watchlist), reuse its last-good RSI/%B/HV/trend from the previous scan so the
# Overview never blanks the whole row for a transient miss. RSI/%B/HV move slowly day to day, so a one-
# cycle-old read is accurate enough as a fallback. Seeded by build_json from the last signals.json.
_IND_PREV = {}
_IND_KEYS = ("pctb", "pctb_prev", "pctb_3", "rsi", "rsi_prev", "rsi_2ago", "rsi_5", "rsi_5ago",
             "sma20", "ma50", "ma200", "hv20", "hvpct", "pct_chg",
             "walking_lower", "walking_upper", "above_50", "above_200")


def _compact_ind(b):
    """Scalar/small-array subset of an indicator bundle to persist (drops the big ohlc/closes arrays)."""
    return {k: b.get(k) for k in _IND_KEYS}


def load_indicators(raw):
    """Seed the carry-forward cache from the last signals.json ({ticker: compact-bundle})."""
    _IND_PREV.clear()
    for t, v in (raw or {}).items():
        if isinstance(v, dict):
            _IND_PREV[str(t).upper()] = v


def export_indicators():
    """Compact snapshots of every usable indicator bundle this scan (fresh OR carried) — persisted so a
    ticker that misses several cycles in a row keeps its last-good values instead of eventually blanking."""
    return {t: _compact_ind(b) for t, b in _IND_CACHE.items() if b.get("ok")}


def _carry(ticker):
    """Fallback bundle from the previous scan when this cycle's history fetch fails. ok=True so scoring
    still runs; ohlc/closes empty (candle patterns just score 0); stale flag marks it as carried."""
    prev = _IND_PREV.get(str(ticker).upper())
    if prev:
        b = dict(prev)
        b["ok"] = True
        b["stale"] = True
        b["ohlc"] = []
        b["closes"] = []
        return b
    return {"ok": False}


def _sma(vals, n):
    v = [x for x in vals if x is not None]
    return sum(v[-n:]) / n if len(v) >= n else None


def _rsi_series(closes, period=14):
    """Wilder's RSI, aligned to `closes` (None during warm-up)."""
    n = len(closes)
    out = [None] * n
    if n < period + 1:
        return out
    gains = [max(closes[i] - closes[i - 1], 0.0) for i in range(1, n)]
    losses = [max(closes[i - 1] - closes[i], 0.0) for i in range(1, n)]
    avg_g = sum(gains[:period]) / period
    avg_l = sum(losses[:period]) / period

    def _rsi(g, l):
        if l == 0:
            return 100.0
        rs = g / l
        return 100.0 - 100.0 / (1.0 + rs)

    out[period] = _rsi(avg_g, avg_l)
    for i in range(period + 1, n):
        avg_g = (avg_g * (period - 1) + gains[i - 1]) / period
        avg_l = (avg_l * (period - 1) + losses[i - 1]) / period
        out[i] = _rsi(avg_g, avg_l)
    return out


def _pctb_series(closes, window=20):
    """Bollinger %B per day (None during warm-up). 0.5 = the 20-day midline (the 'median')."""
    n = len(closes)
    out = [None] * n
    for i in range(window - 1, n):
        w = closes[i - window + 1:i + 1]
        sma = sum(w) / window
        sd = statistics.pstdev(w)
        if sd == 0:
            out[i] = 0.5
            continue
        lower = sma - 2 * sd
        out[i] = (closes[i] - lower) / (4 * sd)
    return out


def _hv20(closes):
    """Annualised 20-day realised (historical) volatility, as a decimal."""
    c = [x for x in closes if x]
    if len(c) < 21:
        return None
    rets = [math.log(c[i] / c[i - 1]) for i in range(len(c) - 20, len(c)) if c[i - 1] > 0]
    if len(rets) < 2:
        return None
    return statistics.pstdev(rets) * math.sqrt(252)


def _hv_percentile(closes, window=20, lookback=252):
    """Percentile rank (0-100) of today's 20-day HV within the last ~year of daily 20-day HVs.
    Mirrors app.py's HV%ile column."""
    c = [x for x in closes if x]
    if len(c) < window + 3:
        return None
    hvs = []
    for i in range(window, len(c)):
        seg = c[i - window:i + 1]
        rets = [math.log(seg[j] / seg[j - 1]) for j in range(1, len(seg)) if seg[j - 1] > 0]
        if len(rets) >= 2:
            hvs.append(statistics.pstdev(rets) * math.sqrt(252))
    if len(hvs) < 3:
        return None
    tail = hvs[-lookback:]
    cur = tail[-1]
    return sum(1 for v in tail if v <= cur) / len(tail) * 100.0


# Chain cache — keeps Tradier calls sane when scan_ticker, scan_leap_ticker AND the Overview
# row all want the same expiry's chain. Cleared at the start of every scan().
_CHAIN_CACHE = {}


def _get_chain(ticker, expiry):
    key = (ticker, expiry)
    if key not in _CHAIN_CACHE:
        try:
            _CHAIN_CACHE[key] = tradier.get_option_chain(ticker, expiry, greeks=True) or []
        except Exception:
            _CHAIN_CACHE[key] = []
    return _CHAIN_CACHE[key]


# Quote + expiration caches — the same inefficiency _CHAIN_CACHE fixes for chains. scan_ticker,
# scan_leap_ticker AND the Overview row each need the ticker's spot quote and its expiration list;
# before this they re-fetched BOTH three times per name (quotes ×3 + expirations ×3), ~6 wasted
# Tradier calls/ticker. Quotes are PRIMED once per scan in one batched call per 100 names
# (_prime_quotes); expirations are memoised on first touch. Both cleared at the start of scan().
_QUOTE_CACHE = {}   # ticker -> quote dict (one Tradier /quotes row); {} primes to empty
_EXP_CACHE = {}     # ticker -> expiration list


def _prime_quotes(tickers, chunk=100):
    """Batch-fetch spot quotes for the whole universe up front. get_quotes takes up to 100 symbols
    per call, so N names cost ⌈N/100⌉ calls instead of N (×3 passes). A batch is a single market
    snapshot, so every name is priced as-of the same instant — fresher and more consistent than the
    old per-ticker calls smeared across the scan. A failed chunk just leaves misses for the lazy
    fallback in _get_quote; it never aborts the scan."""
    names = list(dict.fromkeys(t for t in tickers if t))
    for i in range(0, len(names), chunk):
        batch = names[i:i + chunk]
        try:
            for q in (tradier.get_quotes(batch) or []):
                sym = (q.get("symbol") or "").upper()
                if sym:
                    _QUOTE_CACHE[sym] = q
        except Exception:
            pass


def _get_quote(ticker):
    """Cached spot-quote row for one ticker (dict or None). Reads the primed batch cache; on a miss
    (name not primed, or its chunk failed) fetches it once individually and caches it."""
    if ticker not in _QUOTE_CACHE:
        try:
            q = tradier.get_quotes(ticker)
            _QUOTE_CACHE[ticker] = q[0] if q else None
        except Exception:
            _QUOTE_CACHE[ticker] = None
    return _QUOTE_CACHE[ticker]


def _get_expirations(ticker):
    """Cached expiration list for one ticker — the full list serves the near (CSP/CC, Overview) and
    long (LEAP) windows alike, so one fetch per name covers all three passes."""
    if ticker not in _EXP_CACHE:
        try:
            _EXP_CACHE[ticker] = tradier.get_expirations(ticker) or []
        except Exception:
            _EXP_CACHE[ticker] = []
    return _EXP_CACHE[ticker]


def _candle_reversal(ohlc, direction, lookback=3):
    """Port of app.py _candle_reversal — any one bullish/bearish 2-3 day pattern fires (OR logic)."""
    n = len(ohlc)
    if n < 4:
        return False, None
    for off in range(lookback):
        t = n - 1 - off; t1 = t - 1; t2 = t - 2
        if t1 < 0:
            continue
        o_t, h_t, l_t, c_t = ohlc[t]["o"], ohlc[t]["h"], ohlc[t]["l"], ohlc[t]["c"]
        o1, h1, l1, c1 = ohlc[t1]["o"], ohlc[t1]["h"], ohlc[t1]["l"], ohlc[t1]["c"]
        body_t = abs(c_t - o_t); body1 = abs(c1 - o1); rng1 = max(h1 - l1, 1e-9)
        uw1 = h1 - max(o1, c1); lw1 = min(o1, c1) - l1
        if direction == "bearish":
            if c1 > o1 and c_t < o_t and o_t >= c1 and c_t <= o1 and body_t > body1 * 0.9:
                return True, "Bearish engulfing"
            mid1 = (o1 + c1) / 2
            if c1 > o1 and o_t > c1 and c_t < o_t and o1 < c_t < mid1:
                return True, "Dark cloud cover"
            if abs(h_t - h1) / rng1 < 0.015 and c_t < o_t:
                return True, "Tweezer top"
            if uw1 >= 2 * body1 and lw1 <= body1 * 0.3 and c_t < o_t and c_t < c1:
                return True, "Shooting star + confirmation"
            if t2 >= 0:
                o2, c2 = ohlc[t2]["o"], ohlc[t2]["c"]
                body2 = abs(c2 - o2); rngt = max(h_t - l_t, 1e-9)
                if c2 > o2 and body2 > rngt * 0.5 and body1 < rng1 * 0.3 and c_t < o_t and c_t < (o2 + c2) / 2:
                    return True, "Evening star"
        else:
            if c1 < o1 and c_t > o_t and o_t <= c1 and c_t >= o1 and body_t > body1 * 0.9:
                return True, "Bullish engulfing"
            mid1 = (o1 + c1) / 2
            if c1 < o1 and o_t < c1 and c_t > o_t and mid1 < c_t < o1:
                return True, "Piercing line"
            if abs(l_t - l1) / rng1 < 0.015 and c_t > o_t:
                return True, "Tweezer bottom"
            if lw1 >= 2 * body1 and uw1 <= body1 * 0.3 and c_t > o_t and c_t > c1:
                return True, "Hammer + confirmation"
            if t2 >= 0:
                o2, c2 = ohlc[t2]["o"], ohlc[t2]["c"]
                body2 = abs(c2 - o2); rngt = max(h_t - l_t, 1e-9)
                if c2 < o2 and body2 > rngt * 0.5 and body1 < rng1 * 0.3 and c_t > o_t and c_t > (o2 + c2) / 2:
                    return True, "Morning star"
    return False, None


def _indicators(ticker):
    """One daily-history fetch per ticker → every technical the signal rules need. Cached per
    scan() run so scan_ticker (CSP/CC) and scan_leap_ticker (LEAP) share identical numbers."""
    if ticker in _IND_CACHE:
        return _IND_CACHE[ticker]
    bundle = {"ok": False}
    try:
        today = datetime.date.today()
        start = (today - datetime.timedelta(days=420)).isoformat()   # ~290 trading days → 200-MA
        hist = tradier.get_history(ticker, interval="daily", start=start, end=today.isoformat())
        rows = []
        for d in (hist or []):
            c = _f(d.get("close")); o = _f(d.get("open")); h = _f(d.get("high")); l = _f(d.get("low"))
            if c is None:
                continue
            rows.append({"o": o if o is not None else c, "h": h if h is not None else c,
                         "l": l if l is not None else c, "c": c})
        closes = [r["c"] for r in rows]
        if len(closes) < 20:
            bundle = _carry(ticker)          # history came back too short → reuse last-good
            _IND_CACHE[ticker] = bundle
            return bundle
        pctb = _pctb_series(closes, 20)
        rsi = _rsi_series(closes, 14)
        pctb_c = [x for x in pctb if x is not None]
        rsi_c = [x for x in rsi if x is not None]
        spot = closes[-1]
        ma50 = _sma(closes, 50); ma200 = _sma(closes, 200)
        bundle = {
            "ok": True, "ohlc": rows, "closes": closes,
            "pctb": pctb_c[-1] if pctb_c else None,
            "pctb_prev": pctb_c[-2] if len(pctb_c) >= 2 else None,
            "pctb_3": pctb_c[-3:] if len(pctb_c) >= 3 else pctb_c,
            "rsi": rsi_c[-1] if rsi_c else None,
            "rsi_prev": rsi_c[-2] if len(rsi_c) >= 2 else None,
            "rsi_2ago": rsi_c[-3] if len(rsi_c) >= 3 else (rsi_c[0] if rsi_c else None),
            "rsi_5": rsi_c[-5:] if len(rsi_c) >= 5 else rsi_c,
            "rsi_5ago": rsi_c[-6] if len(rsi_c) >= 6 else (rsi_c[0] if rsi_c else None),
            "sma20": _sma(closes, 20), "ma50": ma50, "ma200": ma200, "hv20": _hv20(closes),
            "hvpct": _hv_percentile(closes),
            "pct_chg": ((closes[-1] / closes[-2]) - 1) * 100 if (len(closes) >= 2 and closes[-2]) else None,
            "walking_lower": bool(len(pctb_c) >= 2 and pctb_c[-1] <= 0.2 and pctb_c[-2] <= 0.2),
            "walking_upper": bool(len(pctb_c) >= 2 and pctb_c[-1] >= 0.8 and pctb_c[-2] >= 0.8),
            "above_50": bool(ma50 is not None and spot > ma50),
            "above_200": bool(ma200 is not None and spot > ma200),
        }
    except Exception:
        bundle = _carry(ticker)              # history fetch failed (rate-limit / timeout) → reuse last-good
    _IND_CACHE[ticker] = bundle
    return bundle


def _weak_candle(ohlc, direction, lb):
    """Softer than a full reversal pattern (worth +1): a down-day off a fresh higher high
    (bearish) / an up-day off a fresh lower low (bullish) over the lookback window."""
    if len(ohlc) < lb + 1:
        return False
    last = ohlc[-1]
    prior = ohlc[-lb - 1:-1] or ohlc[:-1]
    if direction == "bearish":
        return last["c"] < last["o"] and last["h"] >= max(r["h"] for r in prior)
    return last["c"] > last["o"] and last["l"] <= min(r["l"] for r in prior)


def _mr_score(ind, direction):
    """Laddered mean-reversion score (max 12 before the IV add-on) — fade a top (cc) / fade a
    bottom (csp). Every point has its own trigger; see the Rules tab §3. (score, reasons, pattern)."""
    pctb = ind.get("pctb"); pctb_prev = ind.get("pctb_prev")
    pctb_3 = ind.get("pctb_3") or []
    rsi = ind.get("rsi"); rsi_prev = ind.get("rsi_prev")
    rsi_5 = ind.get("rsi_5") or []
    if (pctb is None or pctb_prev is None or len(pctb_3) < 3
            or rsi is None or rsi_prev is None or len(rsi_5) < 5):
        return 0, ["Insufficient history for mean-reversion read"], None
    score = 0; reasons = []
    lb = P["mr_candle_lookback"]
    if direction == "cc":
        fired, pattern = _candle_reversal(ind["ohlc"], "bearish", lb)
        # A · stretch to the upper band (%B)
        if pctb >= 0.90:   score += 3; reasons.append("At/through the upper band (%%B %.2f) +3" % pctb)
        elif pctb >= 0.80: score += 2; reasons.append("Near the upper band (%%B %.2f) +2" % pctb)
        elif pctb >= 0.70: score += 1; reasons.append("Upper third (%%B %.2f) +1" % pctb)
        # B · rolling over
        if max(pctb_3) >= 0.95 and pctb < pctb_prev: score += 2; reasons.append("Spiked to a 3-day high then turned down +2")
        elif pctb > 0.60 and pctb < pctb_prev:       score += 1; reasons.append("Turning down from elevated +1")
        # C · RSI exhaustion
        if rsi >= 70 and rsi < rsi_prev:   score += 3; reasons.append("RSI %.0f >70 and turning down +3" % rsi)
        elif rsi >= 63 and rsi < rsi_prev: score += 2; reasons.append("RSI %.0f >63 and turning down +2" % rsi)
        elif rsi >= 58:                    score += 1; reasons.append("RSI %.0f elevated +1" % rsi)
        # D · bearish candle
        if fired:                                      score += 2; reasons.append(pattern + " +2")
        elif _weak_candle(ind["ohlc"], "bearish", lb): score += 1; reasons.append("Down-day off a higher high +1")
    else:
        fired, pattern = _candle_reversal(ind["ohlc"], "bullish", lb)
        if pctb <= 0.10:   score += 3; reasons.append("At/through the lower band (%%B %.2f) +3" % pctb)
        elif pctb <= 0.20: score += 2; reasons.append("Near the lower band (%%B %.2f) +2" % pctb)
        elif pctb <= 0.30: score += 1; reasons.append("Lower third (%%B %.2f) +1" % pctb)
        if min(pctb_3) <= 0.05 and pctb > pctb_prev: score += 2; reasons.append("Dropped to a 3-day low then bounced +2")
        elif pctb < 0.40 and pctb > pctb_prev:       score += 1; reasons.append("Turning up from depressed +1")
        if rsi <= 30 and rsi > rsi_prev:   score += 3; reasons.append("RSI %.0f <30 and turning up +3" % rsi)
        elif rsi <= 37 and rsi > rsi_prev: score += 2; reasons.append("RSI %.0f <37 and turning up +2" % rsi)
        elif rsi <= 42:                    score += 1; reasons.append("RSI %.0f depressed +1" % rsi)
        if fired:                                      score += 2; reasons.append(pattern + " +2")
        elif _weak_candle(ind["ohlc"], "bullish", lb): score += 1; reasons.append("Up-day off a lower low +1")
    return score, reasons, (pattern if fired else None)


def _median_score(pctb, strat):
    """Graded 20-day-median placement, 0–3 (refines the old below/above-0.5 binary). CSP enters into
    WEAKNESS (below the midline is good), CC writes into STRENGTH (above is good), so the bands invert:
        well-favoured 3 · just-favoured 2 · just-against 1 · well-against 0.
    A score of ≥2 is the 'right side' (equivalent to the old median_ok). `median_lo`/`median_hi` tune it."""
    if pctb is None:
        return None
    lo, hi = P["median_lo"], P["median_hi"]
    if strat == "cc":                                       # above the median is good for a covered call
        return 3 if pctb >= hi else 2 if pctb >= 0.5 else 1 if pctb >= lo else 0
    return 3 if pctb < lo else 2 if pctb < 0.5 else 1 if pctb < hi else 0   # CSP: below the median is good


def _setup_label(score, kind, blocked=False):
    # bands on the 0–12 laddered score: full ≥8 · partial ≥4 · none <4
    tier = "full" if score >= 8 else "partial" if score >= 4 else "none"
    if blocked and tier in ("full", "partial"):
        return "🟡 Timing ok — wrong side of median"
    verb = "write now" if kind == "cc" else "sell put"
    return {"full": "🟢 FULL SETUP — " + verb, "partial": "🟡 PARTIAL SETUP",
            "none": "🔴 NO SETUP"}[tier]


def _cc_income_score(ind, iv_ratio):
    """CC is the wheel's INCOME leg — you write calls on shares you already hold, so it must fire
    OFTEN, not only at rare overbought tops (revised 27 Aug, Jay). Income-first ladder (max 12):
    A premium (IV vs realized — the income), B write-safety (a short call is comfortable when the
    stock isn't running up through the strike), C top-fade bonus (the A+ write into an exhausted
    top), D strike quality (at/above the median). Returns (score, reasons, pattern)."""
    pctb = ind.get("pctb"); pctb_prev = ind.get("pctb_prev"); rsi = ind.get("rsi"); rsi_prev = ind.get("rsi_prev")
    if pctb is None or rsi is None:
        return 0, ["Insufficient history for the income read"], None
    score = 0; reasons = []
    # A · Premium — the income driver (IV vs realized HV20)
    if iv_ratio is not None:
        if iv_ratio >= 1.25:   score += 4; reasons.append("IV rich vs realized — fat premium +4")
        elif iv_ratio >= 1.10: score += 3; reasons.append("IV above realized — good premium +3")
        elif iv_ratio >= 1.00: score += 2; reasons.append("IV fair vs realized +2")
        elif iv_ratio >= 0.85: score += 1; reasons.append("IV a touch below realized +1")
        else:                  reasons.append("IV below realized — thin premium +0")
    # B · Write safety — a short call is safe when the stock isn't running away up through the
    # strike. The one thing to avoid: a runaway uptrend that hasn't turned (conditional veto).
    turning_down = (pctb_prev is not None and pctb < pctb_prev) or (rsi_prev is not None and rsi < rsi_prev)
    if ind.get("walking_upper") and not turning_down:
        reasons.append("Runaway uptrend (walking the band, no turn) — unsafe to write +0")
    elif rsi <= 45: score += 4; reasons.append("RSI %.0f weak/neutral — safe to write +4" % rsi)
    elif rsi <= 55: score += 3; reasons.append("RSI %.0f neutral — safe to write +3" % rsi)
    elif rsi <= 65: score += 2; reasons.append("RSI %.0f mildly up +2" % rsi)
    elif rsi <= 70: score += 1; reasons.append("RSI %.0f extended +1" % rsi)
    else:           reasons.append("RSI %.0f hot — risky to write +0" % rsi)
    # C · Top-fade bonus — the A+ income moment: writing into an exhausted top
    fired, pattern = _candle_reversal(ind["ohlc"], "bearish", P["mr_candle_lookback"])
    turning = turning_down or (rsi >= 70 and rsi_prev is not None and rsi < rsi_prev) or fired
    if pctb >= 0.80 and turning:   score += 3; reasons.append("Exhausted top (%%B %.2f, turning) +3" % pctb)
    elif pctb >= 0.65 and turning: score += 2; reasons.append("Upper range, turning (%%B %.2f) +2" % pctb)
    elif pctb >= 0.70:             score += 1; reasons.append("Stretched to the upper band (%%B %.2f) +1" % pctb)
    # D · Strike quality — at/above the 20-day median is a better call to write
    if pctb >= 0.5: score += 1; reasons.append("At/above the 20-day median — good strike +1")
    return score, reasons, (pattern if fired else None)


def _timing(ind, iv_ratio, direction):
    """CC → income-first score (write income on held shares). CSP → fade-a-bottom (enter cheap)
    with the IV add-on + a CONDITIONAL band-walking veto (only a breakdown that hasn't bounced)."""
    if direction == "cc":
        score, reasons, _ = _cc_income_score(ind, iv_ratio)   # median is a bonus, not a block; no −4 veto
        return _setup_label(score, "cc", False), score, reasons
    score, reasons, _ = _mr_score(ind, direction)
    if iv_ratio is not None:            # E · premium edge — seller wants RICH premium (IV > realized)
        if iv_ratio >= 1.25: score += 2; reasons.append("IV rich vs realized — premium fat +2")
        elif iv_ratio >= 1.0: score += 1; reasons.append("IV fair vs realized +1")
        else: reasons.append("IV below realized — thin premium +0")
    pctb = ind.get("pctb"); pctb_prev = ind.get("pctb_prev")
    # Conditional veto (Jay 27 Aug): only a true breakdown — still walking the lower band AND not
    # bouncing — vetoes. A band-walk that's turning up keeps its score (it's the setup, not a veto).
    if ind.get("walking_lower") and not (pctb_prev is not None and pctb > pctb_prev):
        score = max(0, score - 4); reasons.append("Still walking the lower band, no bounce — breakdown, veto −4")
    blocked = pctb is not None and pctb > 0.5      # CSP needs BELOW median
    if blocked: reasons.append("⛔ Above median (%%B %.2f) — CSP needs below" % pctb)
    return _setup_label(score, "csp", blocked), score, reasons


# ─── Context cache: sector + next-earnings-date ────────────────────────────────────────────────
# Sector and the earnings date are CONTEXT, not the trade. They come from Yahoo (yfinance), which
# rate-limits/stalls for minutes at a time. They used to be fetched INSIDE this scan, per ticker —
# so a slow Yahoo stalled the whole Tradier trade scan and nothing published (the 2026-11-17 freeze
# and the days of stale data after it).
#
# They are now fully SEPARATED from the trade scan:
#   • the scan reads them from an in-memory cache (_CTX) — zero network, so it ALWAYS finishes fast;
#   • build_json injects that cache from the last publish and, AFTER the Tradier core is published,
#     calls refresh_context() to top the cache up from Yahoo for the next cycle.
# A slow/throttled Yahoo can now only make context go stale ("—"/None for a cycle) — it can NEVER
# block a trade or a publish again.
import concurrent.futures as _cf
_YF_FAILS = {"n": 0}
_YF_BREAK = 4            # consecutive failures after which Yahoo is skipped for the rest of the top-up
_YF_TIMEOUT = 6          # hard seconds-per-call ceiling (used ONLY by the post-publish top-up)

_CTX = {}                # ticker -> {"sector": str, "earnings": datetime.date | None}  (read by the scan)

def load_context(raw):
    """Load the in-scan cache from the dict carried in the last signals.json
    (raw: {ticker: {"sector": str, "earnings": ISO-str|None, "asof": ISO-str}}). Earnings is parsed
    back to a date. Tolerates missing/garbage input (cold start → empty cache → context degrades to
    '—'/None, never an error)."""
    _CTX.clear()
    for t, v in (raw or {}).items():
        if not isinstance(v, dict):
            continue
        ed = v.get("earnings")
        if isinstance(ed, str) and ed:
            try:
                ed = datetime.date.fromisoformat(ed[:10])
            except Exception:
                ed = None
        elif not hasattr(ed, "year"):
            ed = None
        _CTX[str(t).upper()] = {"sector": v.get("sector") or "—", "earnings": ed}


def _sector(ticker):
    """Sector from the context cache (no network). '—' until the ticker has been cached."""
    return (_CTX.get(str(ticker).upper()) or {}).get("sector") or "—"


def _earnings_date(ticker):
    """Next earnings date (a date) from the context cache, or None (no network)."""
    return (_CTX.get(str(ticker).upper()) or {}).get("earnings")


def _yf_bounded(fn, fallback):
    """Run a Yahoo call with a hard per-call timeout + a short-circuit breaker. Used ONLY by the
    post-publish context top-up — never on the trade path."""
    if _YF_FAILS["n"] >= _YF_BREAK:
        return fallback
    ex = _cf.ThreadPoolExecutor(max_workers=1)
    try:
        v = ex.submit(fn).result(timeout=_YF_TIMEOUT)
        _YF_FAILS["n"] = 0
        return v
    except Exception:
        _YF_FAILS["n"] += 1
        return fallback
    finally:
        ex.shutdown(wait=False)   # abandon any slow straggler; the headless runner os._exit()s at the end


def _yahoo_sector(ticker):
    def _go():
        import yfinance as yf
        return (yf.Ticker(ticker).info or {}).get("sector") or "—"
    return _yf_bounded(_go, "—")


def _yahoo_earnings(ticker):
    """Next earnings date (a date) or None, via Yahoo's calendar. None on any failure/timeout or when
    Yahoo has no confirmed date (fail-open — we don't block or warn on data we don't have)."""
    def _go():
        import yfinance as yf
        cal = yf.Ticker(ticker).calendar
        dt = None
        if isinstance(cal, dict):
            ed = cal.get("Earnings Date")
            if isinstance(ed, (list, tuple)) and ed:
                dt = ed[0]
            else:
                dt = ed
        if dt is None:
            return None
        if hasattr(dt, "date"):
            dt = dt.date()
        return dt
    return _yf_bounded(_go, None)


def refresh_context(tickers, raw, budget_s=75, max_age_h=20):
    """Best-effort top-up of the context cache from Yahoo, for the NEXT cycle. Runs AFTER the Tradier
    core has been published, so it can never block a trade. Only (re)fetches tickers that are missing
    or older than max_age_h, and stops when the wall-clock budget runs out — so a slow Yahoo just
    means some tickers refresh on a later cycle. Returns the updated raw dict to publish. Never raises."""
    import time as _time
    out = dict(raw or {})
    now = datetime.datetime.now(datetime.timezone.utc)
    nowiso = now.isoformat(timespec="seconds")
    deadline = _time.time() + max(0, budget_s)

    def _stale(entry):
        if not isinstance(entry, dict):
            return True
        asof = entry.get("asof")
        if not isinstance(asof, str):
            return True
        try:
            return (now - datetime.datetime.fromisoformat(asof)).total_seconds() >= max_age_h * 3600
        except Exception:
            return True

    for t in [str(x).upper() for x in (tickers or [])]:
        if _time.time() >= deadline:
            break
        if not _stale(out.get(t)):
            continue
        try:
            sec = _yahoo_sector(t)
            ed = _yahoo_earnings(t)
            out[t] = {"sector": sec or "—",
                      "earnings": ed.isoformat() if hasattr(ed, "isoformat") else None,
                      "asof": nowiso}
        except Exception:
            continue
    return out


def _nearest_delta(options, opt_type, target=0.30):
    """Pick the contract whose |delta| is closest to target, within [delta_lo, delta_hi]."""
    best, best_gap = None, 1e9
    for o in options:
        if o.get("option_type") != opt_type:
            continue
        g = (o.get("greeks") or {})
        dl = _f(g.get("delta"))
        if dl is None:
            continue
        ad = abs(dl)
        if not (P["delta_lo"] <= ad <= P["delta_hi"]):
            continue
        gap = abs(ad - target)
        if gap < best_gap:
            best, best_gap = o, gap
    return best


def _build(ticker, strat, o, spot, expiry, dte, sector, iv_atm, earn_soon, earn_window):
    """Assemble one signal dict from a chosen option contract, or None if it fails filters.
    `earn_soon` (earnings ≤7d out) EXCLUDES the trade; `earn_window` (earnings before expiry but
    further out) only sets a warning flag — the trade still shows."""
    strike = _f(o.get("strike"))
    g = o.get("greeks") or {}
    delta = _f(g.get("delta"))
    iv = _f(g.get("mid_iv")) or _f(g.get("smv_vol"))
    mid = _mid(o.get("bid"), o.get("ask"))
    oi = o.get("open_interest") or 0
    spr = _spread_pct(o.get("bid"), o.get("ask"))
    if strike is None or mid is None or not strike or not spot:
        return None
    # Return basis per strategy: a CSP is cash-secured by the STRIKE, a CC is covered by shares at
    # SPOT. So CSP = premium ÷ strike, CC = premium ÷ spot (corrected — was ÷spot for both).
    prem_pct = (mid / strike) if strat == "CSP" else (mid / spot)
    pop = (1 - abs(delta)) if delta is not None else None    # ≈ prob of expiring OTM
    # Structural gates are no longer a drop-filter: we still build the nearest ~30Δ contract even
    # when one fails, so the TA tile can grey the face yet disclose the full pass/fail scorecard
    # in its popup. `qualifies` = passes ALL structural gates (used to keep it out of the
    # shortlist / Sell-now / Options-Chain lists).
    g_prem = prem_pct >= P["min_premium"]
    g_oi = oi >= P["min_oi"]
    g_spread = (spr is None) or (spr <= P["max_spread_pct"])
    g_earn = not (P["earnings_blackout"] and earn_soon)
    qualifies = bool(g_prem and g_oi and g_spread and g_earn)
    return {
        "ticker": ticker, "strategy": strat, "spot": round(spot, 2),
        "expiry": expiry, "dte": dte, "strike": strike,
        "delta": round(delta, 3) if delta is not None else None,
        "mid": round(mid, 2), "premium_pct": round(prem_pct * 100, 2),
        "pop": round(pop * 100, 1) if pop is not None else None,
        "iv": round(iv * 100, 1) if iv is not None else None,
        "iv_atm": round(iv_atm * 100, 1) if iv_atm is not None else None,
        "sector": sector, "vol_bucket": vol_bucket(iv_atm),
        "oi": int(oi), "spread_pct": round(spr * 100, 1) if spr is not None else None,
        "earnings_soon": bool(earn_soon),
        "earnings_in_window": bool(earn_window),
        "strong": prem_pct >= P["strong_premium"],
        "qualifies": qualifies,
    }


def _leg_gates(s, iv_ratio):
    """Full pass/fail scorecard for a CSP/CC leg — one node per gate, so the TA-tile web can
    show every parameter (passed or failed), not just the timing reasons. 's': ok/no/warn."""
    d = abs(s.get("delta") or 0)
    dte = s.get("dte") or 0
    prem = s.get("premium_pct")           # already ×100 (percent)
    oi = s.get("oi") or 0
    spr = s.get("spread_pct")             # already ×100 (percent)
    mo = s.get("median_ok")
    msc = s.get("median_score")
    ts = s.get("timing_score")
    # Only the three HARD NOs can show a red node (earnings / thin premium / no liquidity), so the
    # scorecard's weakest link still equals the light. Fit and side (delta/DTE/median) cap at amber.
    g = [
        {"l": "Δ %.2f" % d,        "s": "ok" if P["delta_lo"] <= d <= P["delta_hi"] else "warn"},
        {"l": "DTE %d" % dte,           "s": "ok" if P["dte_lo"] <= dte <= P["dte_hi"] else "warn"},
        {"l": "prem %.1f%%" % (prem or 0), "s": "ok" if (prem or 0) >= P["min_premium"] * 100 else "no"},
        {"l": "OI %d" % oi,             "s": "ok" if oi >= P["min_oi"] else "no"},
        {"l": "bid/ask %.0f%%" % (spr or 0), "s": "ok" if (spr is not None and spr <= P["max_spread_pct"] * 100) else "no"},
        {"l": "earnings",               "s": "no" if s.get("earnings_soon") else ("warn" if s.get("earnings_in_window") else "ok")},
    ]
    # Entry score = the timing points + the §2 median placement (0–3), rolled into one 0–15 number
    # (same idea as the LEAP entry score). The single graded quality gate; it never reds the light —
    # FULL (≥10/15) → green · else amber. The full breakdown lives in the Rules tab.
    es = s.get("entry_score")
    if es is None:
        g.append({"l": "entry", "s": "warn"})
    else:
        g.append({"l": "entry %d/15" % es, "s": "ok" if es >= 10 else "warn"})
    return g


def _leg_verdict(s):
    """Aggregate traffic light for a CSP/CC leg — the scorecard rollup.
    HARD NO (red) only on a reason not to place THIS trade at all (Jay 27 Aug): earnings inside
    the trade (event risk), thin premium (< min — not worth writing), or no liquidity (OI/spread
    — can't get a fair fill). Everything else — delta/DTE fit, the median side, a weak timing
    score — caps at 'caution' (analyze), never red. Green ('go') still needs a clean, well-timed
    setup on the right side of the median. Returns (verdict, why). Mirrors _leg_gates."""
    d = abs(s.get("delta") or 0)
    dte = s.get("dte") or 0
    prem = s.get("premium_pct") or 0          # already ×100
    oi = s.get("oi") or 0
    spr = s.get("spread_pct")                  # already ×100
    # Layer 1 — hard NOs (untradeable / not worth it / event risk) → red
    for ok, why in (
        (not s.get("earnings_soon"), "earnings within 7 days"),
        (prem >= P["min_premium"] * 100, "premium thin"),
        (oi >= P["min_oi"], "low open interest"),
        (spr is None or spr <= P["max_spread_pct"] * 100, "spread too wide"),
    ):
        if not ok:
            return "avoid", why
    # Layer 2 — the survivors are all tradeable; green only for a clean, well-timed setup on the
    # right side of the median, everything else is 'analyze' (amber) — never red.
    es = s.get("entry_score")
    d_ok = P["delta_lo"] <= d <= P["delta_hi"]
    dte_ok = P["dte_lo"] <= dte <= P["dte_hi"]
    if es is None:
        return "caution", "setup unconfirmed"
    # Green: a strong, well-placed entry. Median placement is folded into the 0–15 entry score, so a
    # leg on the wrong side of the median simply can't score high enough to green — no separate gate.
    if es >= 10 and d_ok and dte_ok:
        return "go", "entry %d/15" % es
    if es < 5:
        return "caution", "no setup yet (%d/15) — analyze" % es
    return "caution", "entry %d/15 — analyze" % es


def scan_ticker(ticker):
    """Best qualifying CSP and CC for one ticker. Returns a list (0-2 signals)."""
    out = []
    try:
        today = datetime.date.today()
        q = _get_quote(ticker)
        spot = _f(q.get("last")) if q else None
        if not spot:
            return out
        exps = _get_expirations(ticker)
        expiry, dte = pick_expiry(exps, today)
        if not expiry:
            return out
        chain = _get_chain(ticker, expiry)
        if not chain:
            return out
        # ATM IV (nearest strike, avg call/put mid_iv) → vol bucket
        atm = min(chain, key=lambda o: abs((_f(o.get("strike")) or 1e9) - spot), default=None)
        atm_strike = _f(atm.get("strike")) if atm else None
        atm_ivs = [_f((o.get("greeks") or {}).get("mid_iv")) for o in chain
                   if _f(o.get("strike")) == atm_strike]
        atm_ivs = [v for v in atm_ivs if v]
        iv_atm = (sum(atm_ivs) / len(atm_ivs)) if atm_ivs else None

        # Technicals: median gate + §10 mean-reversion timing, from one shared bundle so the
        # Signals tab, Overview, Screener and the static site all read identical numbers.
        ind = _indicators(ticker)
        pctb = ind.get("pctb")
        below_median = (pctb < 0.5) if pctb is not None else None   # CSP wants below, CC above
        hv20 = ind.get("hv20")
        iv_ratio = (iv_atm / hv20) if (iv_atm and hv20) else None   # ATM IV vs realized (richness)

        sector = _sector(ticker)
        # Earnings: within 7 days → exclude (entry blackout); before expiry but further out →
        # warn only. One calendar lookup, two flags.
        edate = _earnings_date(ticker)
        exp_date = datetime.date.fromisoformat(expiry)
        earn_soon = bool(edate and today <= edate <= today + datetime.timedelta(days=P["earnings_blackout_days"]))
        earn_window = bool(edate and today <= edate <= exp_date)

        # CSP — needs price BELOW the median to go on the shortlist (else flagged)
        put = _nearest_delta(chain, "put", P["delta_opt"])
        if put:
            s = _build(ticker, "CSP", put, spot, expiry, dte, sector, iv_atm, earn_soon, earn_window)
            if s:
                _msc = _median_score(pctb, "csp")
                s["median_score"] = _msc
                s["median_ok"] = (_msc >= 2) if _msc is not None else None
                s["pct_b"] = round(pctb, 2) if pctb is not None else None
                s["rsi"] = round(ind["rsi"], 1) if ind.get("rsi") is not None else None
                s["above_200ma"] = bool(ind.get("above_200"))
                if ind.get("ok"):
                    lbl, sc, rs = _timing(ind, iv_ratio, "csp")
                    s["timing_label"], s["timing_score"], s["timing_reasons"] = lbl, sc, rs
                s["entry_score"] = (s["timing_score"] + (_msc or 0)) if s.get("timing_score") is not None else None
                s["entry_max"] = 15
                s["earnings_date"] = edate.isoformat() if edate else None
                s["gates"] = _leg_gates(s, iv_ratio)
                s["verdict"], s["verdict_why"] = _leg_verdict(s)
                out.append(s)
        # CC — needs price ABOVE the median
        call = _nearest_delta(chain, "call", P["cc_delta_opt"])
        if call:
            s = _build(ticker, "CC", call, spot, expiry, dte, sector, iv_atm, earn_soon, earn_window)
            if s:
                _msc = _median_score(pctb, "cc")
                s["median_score"] = _msc
                s["median_ok"] = (_msc >= 2) if _msc is not None else None
                s["pct_b"] = round(pctb, 2) if pctb is not None else None
                s["rsi"] = round(ind["rsi"], 1) if ind.get("rsi") is not None else None
                s["above_200ma"] = bool(ind.get("above_200"))
                if ind.get("ok"):
                    lbl, sc, rs = _timing(ind, iv_ratio, "cc")
                    s["timing_label"], s["timing_score"], s["timing_reasons"] = lbl, sc, rs
                s["entry_score"] = (s["timing_score"] + (_msc or 0)) if s.get("timing_score") is not None else None
                s["entry_max"] = 15
                s["earnings_date"] = edate.isoformat() if edate else None
                s["gates"] = _leg_gates(s, iv_ratio)
                s["verdict"], s["verdict_why"] = _leg_verdict(s)
                out.append(s)
    except Exception:
        return out
    return out


def _shortlist(signals):
    """Diversified shortlist: qualifying CSPs ranked by ENTRY SCORE (median placement is folded in),
    then premium %, spread across sectors (≤ max_per_sector) and one per ticker."""
    cands = [s for s in signals if s["strategy"] == "CSP" and s.get("qualifies", True)
             and (s.get("entry_score") or 0) >= 8]
    cands.sort(key=lambda s: (s.get("entry_score") or 0, s["premium_pct"]), reverse=True)
    picked, per_sector, seen = [], {}, set()
    for s in cands:
        sec = s.get("sector") or "—"
        if s["ticker"] in seen:
            continue
        if per_sector.get(sec, 0) >= P["max_per_sector"]:
            continue
        picked.append(s); seen.add(s["ticker"]); per_sector[sec] = per_sector.get(sec, 0) + 1
        if len(picked) >= P["shortlist_n"]:
            break
    keys = {(s["ticker"], s["strategy"]) for s in picked}
    for s in signals:
        s["shortlist"] = (s["ticker"], s["strategy"]) in keys
    return picked


def scan_leap_ticker(ticker):
    """Best long-dated deep-ITM call = a LEAP for growth AND a PMCC basis. A BUY, not premium —
    ranked by low extrinsic (time value) so it's an efficient PMCC base. Returns 0-1 dict."""
    try:
        today = datetime.date.today()
        q = _get_quote(ticker)
        spot = _f(q.get("last")) if q else None
        if not spot:
            return None
        exps = _get_expirations(ticker)
        dated = []
        for e in exps:
            try:
                d = (datetime.date.fromisoformat(e) - today).days
            except Exception:
                continue
            if P["leap_dte_lo"] <= d <= P["leap_dte_hi"]:
                dated.append((d, e))
        if not dated:
            return None
        dte, expiry = min(dated, key=lambda t: abs(t[0] - P["leap_dte_opt"]))
        chain = _get_chain(ticker, expiry)
        if not chain:
            return None
        call = None; best = 1e9
        for o in chain:
            if o.get("option_type") != "call":
                continue
            dl = _f((o.get("greeks") or {}).get("delta"))
            if dl is None or not (P["leap_delta_lo"] <= dl <= P["leap_delta_hi"]):
                continue
            ob = _f(o.get("bid")); oa = _f(o.get("ask")); om = _mid(o.get("bid"), o.get("ask"))
            if om is None or om <= 0 or ob is None or oa is None:
                continue
            if (oa - ob) / om > P["leap_max_spread_pct"]:     # HARD liquidity gate — skip a wide bid/ask
                continue
            gap = abs(dl - P["leap_delta_opt"])
            if gap < best:
                call, best = o, gap
        if not call:
            return None
        strike = _f(call.get("strike"))
        bid = _f(call.get("bid")); ask = _f(call.get("ask"))
        mid = _mid(call.get("bid"), call.get("ask"))
        spread_pct = round((ask - bid) / mid * 100, 1) if (bid is not None and ask is not None and mid) else None
        dl = _f((call.get("greeks") or {}).get("delta"))
        iv = _f((call.get("greeks") or {}).get("mid_iv"))
        if strike is None or mid is None:
            return None
        intrinsic = max(0.0, spot - strike)
        extrinsic = max(0.0, mid - intrinsic)
        ext_share = (extrinsic / mid) if mid else None                          # Gate A basis
        carry = (extrinsic / spot) * (365.0 / dte) if (spot and dte) else None  # Gate C: annualised carry
        # ── Trend gate (hard) — revised 27 Aug (Jay). A LEAP is an accumulation buy inside a
        # confirmed long-term uptrend, and its ONE structural requirement is: price above the
        # 200-MA AND the 50-MA above the 200-MA (a golden alignment). Being BELOW the 50-MA is
        # explicitly fine — that's buying a pullback within the uptrend (criteria §2), not a
        # disqualifier. (The prior "above 50 + RSI≥50 & rising + no bearish candle" gate was too
        # tight — it red-flagged the entire watchlist, GOOG included, and contradicted §2's own
        # "RSI rising through 33–52" dip-accumulation rule.)
        ind = _indicators(ticker)
        above_200 = bool(ind.get("above_200")); above_50 = bool(ind.get("above_50"))
        ma50 = ind.get("ma50"); ma200 = ind.get("ma200")
        aligned = bool(ma50 is not None and ma200 is not None and ma50 >= ma200)
        trend_ok = bool(above_200 and aligned)
        # ── Contract backstop (hard, reject-only) — reject if time value > 45% of premium. TARGET is
        # ≤40% (full score): a LEAP should be mostly intrinsic, not rented time; deep-ITM keeps it
        # there. 55%→45% hard gate, ≤40% target (Jay, Nov). Carry only costs score points, not a gate.
        ext_ok = bool(ext_share is not None and ext_share <= P["leap_backstop_ext_share"])
        qualifies = bool(trend_ok and ext_ok)
        rsi_now = ind.get("rsi"); rsi_5ago = ind.get("rsi_5ago")
        rsi_rising = bool(rsi_now is not None and rsi_5ago is not None and rsi_now > rsi_5ago)
        # Component F · dip-reversal timing — INDEPENDENT of the 200/50-MA trend gate. Reward a pullback
        # below the 20-day BB median (%B < 0.5) that is turning up (RSI rising over the last 2 sessions).
        pctb = ind.get("pctb")                                        # Bollinger %B (0.5 = the 20-day median)
        rsi_2ago = ind.get("rsi_2ago")
        below_median = bool(pctb is not None and pctb < 0.5)          # price under the 20-day midline
        dip_rising = bool(below_median and rsi_now is not None and rsi_2ago is not None and rsi_now > rsi_2ago)
        hv20 = ind.get("hv20")
        iv_ratio = (iv / hv20) if (iv and hv20) else None       # IV cheap-vs-realized = buy timing
        # ── Entry-quality score (0-16 laddered, every point has a criterion; nothing scores
        # negative, so a LEAP never reads red). Cheap IV + §2 RSI accumulation zone + contract
        # quality (extrinsic/carry) + long-trend confirmed.
        tscore = 0
        if iv_ratio is not None:                                     # cheap premium = better buy
            tscore += 3 if iv_ratio < 1.0 else 2 if iv_ratio < 1.25 else 0
        if rsi_now is not None:                                      # §2 dip-accumulation zone
            tscore += (3 if 45 <= rsi_now <= 55 else 2 if 33 <= rsi_now < 45
                       else 1 if 55 < rsi_now <= 65 else 0)
        if ext_share is not None:                                    # contract quality (time value) — 0–4
            tscore += (4 if ext_share <= 0.25 else 3 if ext_share <= 0.33
                       else 2 if ext_share <= 0.40 else 1 if ext_share <= 0.45 else 0)
        if carry is not None:                                        # cost of the rented time — 0–3
            tscore += (3 if carry <= 0.08 else 2 if carry <= 0.12 else 1 if carry <= 0.16 else 0)
        if trend_ok:                                                 # long-term trend confirmed
            tscore += 1
        if dip_rising:                                               # F · dip-reversal timing (0 or 2)
            tscore += 2
        # bands out of 16 — no red: worst is ⚪ neutral / 🟠 marginal
        tlabel = ("🟢 STRONG ENTRY" if tscore >= 11 else "🟡 DECENT ENTRY" if tscore >= 7
                  else "🟠 MARGINAL" if tscore >= 3 else "⚪ NEUTRAL")
        return {
            "ticker": ticker, "strategy": "LEAP", "spot": round(spot, 2),
            "expiry": expiry, "dte": dte, "strike": strike,
            "delta": round(dl, 3) if dl is not None else None,
            "mid": round(mid, 2), "cost": round(mid * 100, 0), "spread_pct": spread_pct,
            "intrinsic": round(intrinsic, 2), "extrinsic": round(extrinsic, 2),
            "extrinsic_pct": round(ext_share * 100, 1) if ext_share is not None else None,
            "carry_pct": round(carry * 100, 2) if carry is not None else None,
            "iv": round(iv * 100, 1) if iv is not None else None,
            "iv_ratio": round(iv_ratio, 2) if iv_ratio is not None else None,
            "above_200ma": bool(above_200), "above_50ma": bool(above_50), "ma_aligned": aligned,
            "rsi": round(rsi_now, 1) if rsi_now is not None else None,
            "rsi_rising": rsi_rising,
            "pctb": round(pctb, 3) if pctb is not None else None,     # Bollinger %B (0.5 = 20-day median)
            "dip_timing": 2 if dip_rising else 0,                     # F · below median + RSI rising (2 sessions)
            "ext_ok": ext_ok, "trend_ok": trend_ok,
            "qualifies": qualifies,
            # Traffic light: qualify (uptrend + contract backstop) then the graded score splits
            # green/amber; a non-qualifier is 'neutral' (grey, OFF-TREND), never red.
            "verdict": ("neutral" if not qualifies else ("go" if tscore >= 11 else "caution")),
            "timing_label": tlabel, "timing_score": tscore, "score_max": 16,
            "sector": _sector(ticker),
            "good_pmcc": qualifies,   # back-compat alias for any UI still reading good_pmcc
        }
    except Exception:
        return None


_OVERVIEW = {}   # ticker -> Watchlist-Overview row, rebuilt each scan()


def _iv_richness(c_iv, p_iv, hv):
    """app.py's 'IV vs HV' column: is the premium rich/fair/cheap vs realized vol?"""
    ivs = [v for v in (c_iv, p_iv) if v]
    if not ivs or not hv or hv <= 0:
        return "—"
    ratio = (sum(ivs) / len(ivs)) / hv
    return "rich" if ratio >= 1.25 else "fair" if ratio >= 1.0 else "cheap"


def overview_row(ticker):
    """One Watchlist-Overview row per ticker (the app's tab_dash table), computed headless:
    price/chg, HV%ile, HV20, ATM IV C/P, IV-vs-HV, RSI, 200-MA, PCR, median (%B), CC/CSP timing."""
    try:
        today = datetime.date.today()
        ind = _indicators(ticker)
        q = _get_quote(ticker)
        spot = _f(q.get("last")) if q else (ind.get("closes")[-1] if ind.get("ok") else None)
        c_iv = p_iv = pcr = None
        try:
            expiry, _dte = pick_expiry(_get_expirations(ticker), today)
            chain = _get_chain(ticker, expiry) if expiry else []
            if chain and spot:
                ats = _f(min(chain, key=lambda o: abs((_f(o.get("strike")) or 1e9) - spot)).get("strike"))
                c_iv = next((_f((o.get("greeks") or {}).get("mid_iv")) for o in chain
                             if _f(o.get("strike")) == ats and o.get("option_type") == "call"
                             and _f((o.get("greeks") or {}).get("mid_iv"))), None)
                p_iv = next((_f((o.get("greeks") or {}).get("mid_iv")) for o in chain
                             if _f(o.get("strike")) == ats and o.get("option_type") == "put"
                             and _f((o.get("greeks") or {}).get("mid_iv"))), None)
                cvol = sum((o.get("volume") or 0) for o in chain if o.get("option_type") == "call")
                pvol = sum((o.get("volume") or 0) for o in chain if o.get("option_type") == "put")
                pcr = (pvol / cvol) if cvol else None
        except Exception:
            pass
        hv = ind.get("hv20")
        iv_ratio = (((c_iv + p_iv) / 2) / hv) if (c_iv and p_iv and hv) else None
        csp_tl = cc_tl = None
        if ind.get("ok"):
            csp_tl = _timing(ind, iv_ratio, "csp")[0]
            cc_tl = _timing(ind, iv_ratio, "cc")[0]
        pctb = ind.get("pctb")
        _OVERVIEW[ticker] = {
            "ticker": ticker, "sector": _sector(ticker),
            "price": round(spot, 2) if spot else None,
            "pct": round(ind.get("pct_chg"), 1) if ind.get("pct_chg") is not None else None,
            "hv20": round(hv * 100, 1) if hv else None,
            "hvpct": round(ind["hvpct"]) if ind.get("hvpct") is not None else None,
            "c_iv": round(c_iv * 100) if c_iv else None, "p_iv": round(p_iv * 100) if p_iv else None,
            "iv_vs_hv": _iv_richness(c_iv, p_iv, hv),
            "rsi": round(ind["rsi"]) if ind.get("rsi") is not None else None,
            "above_200": bool(ind.get("above_200")),
            "pcr": round(pcr, 2) if pcr is not None else None,
            "pctb": round(pctb, 2) if pctb is not None else None,
            "csp_timing": csp_tl, "cc_timing": cc_tl,
        }
    except Exception:
        _OVERVIEW[ticker] = {"ticker": ticker}
    return _OVERVIEW[ticker]


def scan(universe):
    """Full scan → dict ready to serialise. Never raises.

    `universe` is a dict {"wheel": [...], "growth": [...]}. Wheel names → CSP/CC premium
    signals; wheel ∪ growth → LEAP (growth + PMCC basis) ideas. A plain list is treated as the
    wheel list with no growth names (back-compat)."""
    if isinstance(universe, dict):
        wheel = [str(t).strip().upper() for t in (universe.get("wheel") or []) if str(t).strip()]
        growth = [str(t).strip().upper() for t in (universe.get("growth") or []) if str(t).strip()]
    else:
        wheel = [str(t).strip().upper() for t in universe if str(t).strip()]
        growth = []

    _IND_CACHE.clear(); _CHAIN_CACHE.clear(); _OVERVIEW.clear()   # fresh per scan
    _QUOTE_CACHE.clear(); _EXP_CACHE.clear()
    all_names = list(dict.fromkeys(wheel + growth))

    # The per-ticker work is independent and I/O-bound (each ticker is its own Tradier round-trips),
    # so the three passes run CONCURRENTLY over a bounded pool instead of one ticker at a time. This is
    # the headroom that keeps the core scan well under the 300s deadline even when Tradier latency rises
    # at the open (serial was ~1.4s/ticker ⇒ 122s for 89 names, with no slack; the 2026-11-17/18 freeze).
    # Safety: tradier._get is rate-limit aware (won't drop a ticker under load); the per-ticker caches are
    # keyed per ticker/expiry so concurrent writes don't collide (worst case a duplicate fetch); and each
    # worker is wrapped so one ticker's error can never abort the scan. Order is restored by the sorts /
    # the ticker-keyed _OVERVIEW read below, so results are identical to the serial version.
    import time as _t, os as _os
    try:
        _WORKERS = max(1, min(16, int(_os.environ.get("TRADIER_SCAN_WORKERS", "8"))))
    except Exception:
        _WORKERS = 8

    def _safe(fn, default):
        def _w(tk):
            try:
                return fn(tk)
            except Exception:
                return default
        return _w

    # Prime all spot quotes up front in batched calls (⌈N/100⌉ instead of N×3). The three passes
    # then read quotes from cache; only chains/history/expirations are fetched inside the passes.
    _p = _t.time()
    _prime_quotes(all_names)
    print("  [scan] quote prime: {} names in {:.1f}s".format(len(all_names), _t.time() - _p), flush=True)

    _p = _t.time()
    all_sigs = []
    with _cf.ThreadPoolExecutor(max_workers=_WORKERS) as _ex:   # CSP/CC for every name
        for sigs in _ex.map(_safe(scan_ticker, []), all_names):
            all_sigs.extend(sigs or [])
    print("  [scan] signals pass: {} names in {:.1f}s ({} workers)".format(
        len(all_names), _t.time() - _p, _WORKERS), flush=True)
    _shortlist(all_sigs)
    all_sigs.sort(key=lambda s: (s["strategy"] != "CSP", -(s["premium_pct"] or 0)))

    _p = _t.time()
    _leap_names = list(dict.fromkeys(growth + wheel))          # growth first, deduped
    leaps = []
    with _cf.ThreadPoolExecutor(max_workers=_WORKERS) as _ex:
        for lp in _ex.map(_safe(scan_leap_ticker, None), _leap_names):
            if lp:
                leaps.append(lp)
    print("  [scan] leap pass: {} names in {:.1f}s".format(len(_leap_names), _t.time() - _p), flush=True)
    leaps.sort(key=lambda s: (not s.get("qualifies"),
                              s.get("carry_pct") if s.get("carry_pct") is not None else 999))

    # Watchlist-Overview rows for EVERY name (the app analyses all of them, not just the wheel).
    _p = _t.time()
    with _cf.ThreadPoolExecutor(max_workers=_WORKERS) as _ex:
        list(_ex.map(_safe(overview_row, None), all_names))
    print("  [scan] overview pass: {} names in {:.1f}s".format(len(all_names), _t.time() - _p), flush=True)
    leap_tl = {lp["ticker"]: lp.get("timing_label") for lp in leaps}
    # Per-leg verdicts computed once (on the leg signals) → copied onto the overview rows, so the
    # watchlist shows the SAME traffic light as the TA/Signals tabs. One engine, one light.
    csp_v = {s["ticker"]: s.get("verdict") for s in all_sigs if s["strategy"] == "CSP"}
    cc_v = {s["ticker"]: s.get("verdict") for s in all_sigs if s["strategy"] == "CC"}
    leap_v = {lp["ticker"]: lp.get("verdict") for lp in leaps}
    overview = []
    for t in all_names:
        row = _OVERVIEW.get(t)
        if row:
            row["leap_timing"] = leap_tl.get(t)
            row["csp_verdict"] = csp_v.get(t)
            row["cc_verdict"] = cc_v.get(t)
            row["leap_verdict"] = leap_v.get(t)
            row["is_wheel"] = t in wheel
            overview.append(row)

    return {
        "signals": all_sigs,
        "leaps": leaps,
        "overview": overview,
        "params": {"min_premium_pct": P["min_premium"] * 100,
                   "strong_premium_pct": P["strong_premium"] * 100,
                   "dte": [P["dte_lo"], P["dte_hi"]], "delta_opt": P["delta_opt"],
                   "premium_basis": "premium ÷ spot",
                   "iv_buckets": [P["iv_anchor"] * 100, P["iv_high"] * 100],
                   "earnings_blackout": P["earnings_blackout"],
                   "earnings_blackout_days": P["earnings_blackout_days"]},
        "count": len(all_sigs), "leap_count": len(leaps),
        "indicators": export_indicators(),   # carry-forward snapshots for next cycle's history-miss fallback
    }
