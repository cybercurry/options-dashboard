#!/usr/bin/env python3
"""build_json.py — headless engine runner for the optionintel.app static site.

Reuses the SAME engine as the Streamlit app (signals.py → tradier.py); no logic
rewrite. Meant to run on a schedule (GitHub Actions) with TRADIER_TOKEN in the
environment, or locally with the Streamlit secret. Writes site/data/signals.json,
which the static site fetches. Public/anonymous — watchlist only, never IBKR data.
"""
import json
import datetime
import pathlib

import math
import statistics

import requests

import os
import sys
import socket
import threading

import macro
import signals
import sheets

# yfinance accepts no per-call timeout, so a Yahoo hang would otherwise be unbounded and could stall
# the whole build. A process-wide socket default bounds it. The requests.get calls all set their own
# explicit (tighter) timeouts, which override this per-request, so they are unaffected.
socket.setdefaulttimeout(30)

HERE = pathlib.Path(__file__).parent
OUT = HERE / "site" / "data"

# ── Hard engine deadline ──────────────────────────────────────────────────────────────────────
# The trade-critical scan (signals + overview + tiles) finishes in ~75s; the heavy best-effort
# enrichment (Yahoo fundamentals, Tradier option chains) can hang when an upstream is degraded
# (the 2026-11-17 open: yfinance throttled AND Tradier chains stalled → the run blew its timeout and
# the site froze). This watchdog guarantees the refresh ALWAYS publishes the core scan by a fixed
# wall-clock deadline, with whatever enrichment finished in time. One mechanism bounds EVERY
# downstream call — nothing can ever hang the publish again.
_PENDING = {"data": None}            # latest publishable snapshot (set once the core scan is complete)
_DONE = threading.Event()            # main() sets this when it finishes in time → watchdog stands down

def _deadline_watchdog(deadline_s):
    # A plain timer thread, NOT a signal handler: it fires no matter what the main thread is blocked
    # on (a SIGALRM can be swallowed by a worker thread while the main thread sits in a socket read —
    # which is exactly why the first attempt at this never fired). On timeout it publishes the core
    # scan and hard-exits the whole process.
    if _DONE.wait(deadline_s):
        return                       # main thread finished in time
    d = _PENDING["data"]
    if d and d.get("overview"):      # core is ready → publish it; enrichment stays partial
        try:
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / "signals.json").write_text(json.dumps(d, indent=2, default=str))
            print("DEADLINE reached — published core scan ({} signals, {} overview rows); "
                  "fundamentals/chains left partial this cycle".format(
                      len(d.get("signals", [])), len(d.get("overview", []))))
        except Exception as e:
            print("DEADLINE publish failed:", e); sys.stdout.flush(); os._exit(1)
        sys.stdout.flush(); os._exit(0)
    # Core scan didn't finish in time (an upstream — usually Tradier — is degraded/slow). This is the
    # DESIGNED graceful-degradation outcome, not a crash: we deliberately keep the last-good data
    # branch untouched. Exit 75 (EX_TEMPFAIL) is the sentinel the refresh workflow reads to treat this
    # as a non-failing "kept last-good" cycle (yellow warning, no "all jobs failed" email), while a
    # real crash (any other non-zero code) still fails the job loudly.
    print("DEADLINE reached before the core scan was ready — not publishing (last good data kept)")
    sys.stdout.flush(); os._exit(75)

# Registered users' private watchlists live in Supabase (per-user, row-level-security). The
# public site is anonymous, but the cron folds the *deduped union* of every user's tickers into
# the scan so their custom picks have real data in signals.json — the front-end then filters each
# tab to whichever universe (default vs. the signed-in user's own list) is active. This never
# exposes who owns which ticker (the union is unattributed) and never touches the default list.
SUPABASE_URL = os.environ.get("SUPABASE_URL", "https://asxwbjrripzbkcxbkect.supabase.co")
USER_TICKER_CAP = 360  # safety ceiling on extra scan load beyond the default universe (40->60->120->360;
                       # the union of users' list tickers kept saturating the cap and silently dropping the
                       # most-recently-added names — e.g. ORCL at 40, then ISRG/ONON at 60, then CDRO at 120.
                       # The 2026-12 single-pass refactor (batched quotes + cached expirations, signals.py)
                       # cut Tradier calls/ticker ~9->~4, so this ~3x headroom fits the same time budget.


def load_universe():
    """Same source as the app: published-sheet CSV (tickers only), falling back to
    the committed wheel_universe.json so a Google hiccup never blanks the scan."""
    cfg = {}
    try:
        cfg = json.loads((HERE / "wheel_universe.json").read_text())
    except Exception:
        pass
    live = sheets.fetch_universe(cfg.get("source_url")) if cfg.get("source_url") else {}
    if live.get("wheel"):
        return {"wheel": live.get("wheel", []), "growth": live.get("growth", []), "_source": "sheet"}
    return {"wheel": cfg.get("wheel", []), "growth": cfg.get("growth", []), "_source": "fallback"}


def _user_tickers():
    """Deduped union of every registered user's private watchlist tickers, read with the Supabase
    service_role key (env SUPABASE_SERVICE_KEY) which bypasses row-level security. Unattributed —
    we never learn or store who owns what, only the set of symbols to make sure they get scanned.
    Returns [] on any missing-key / network / parse error so the build never breaks.

    Ordered NEWEST-ADDED FIRST (created_at desc). The caller truncates this union at USER_TICKER_CAP,
    so the order decides which tickers get dropped when the pool exceeds the cap. Newest-first means a
    name someone JUST added always makes the cut (the common 'I added X and it shows no data' case),
    and only the oldest, longest-untouched picks fall off the tail. The timestamp is used only to rank
    symbols for scanning — it is never stored or attributed to a user."""
    # .strip(): a key pasted into a GitHub secret often carries a trailing newline, which requests
    # rejects as an invalid header character — that would silently break the read (and, before this,
    # returned an empty list that looked like "no users").
    key = (os.environ.get("SUPABASE_SERVICE_KEY") or "").strip()
    if not key:
        return []
    try:
        # PostgREST silently caps an unbounded GET at db-max-rows (default 1000) — with many users
        # and overlapping picks the raw-row count exceeds that long before the DISTINCT ticker set
        # does, so a single read returned only the 1000 newest rows and dropped the OLDEST picks
        # before dedup (newest-first order). A ticker added days ago and never re-touched (e.g. CDRO)
        # fell off that invisible tail and never reached the scan, no matter how high USER_TICKER_CAP
        # was. Fix: page through the whole table in explicit ranges so the union is TRUE and complete.
        PAGE = 1000
        rows, offset = [], 0
        while True:
            r = requests.get(SUPABASE_URL + "/rest/v1/watchlist",
                             params={"select": "ticker,created_at", "order": "created_at.desc",
                                     "limit": PAGE, "offset": offset},
                             headers={"apikey": key, "Authorization": "Bearer " + key},
                             timeout=15)
            r.raise_for_status()
            page = r.json() or []
            rows.extend(page)
            if len(page) < PAGE:                     # short page → table exhausted
                break
            offset += PAGE
            if offset >= 50000:                      # hard safety stop (50k rows is far beyond any real pool)
                break
        seen, out = set(), []
        for row in rows:                             # already newest-first; dedup keeps first (newest) hit
            t = str(row.get("ticker") or "").strip().upper()
            if t and t not in seen:
                seen.add(t)
                out.append(t)
        print("  [users] watchlist read: {} raw rows → {} distinct tickers".format(len(rows), len(out)), flush=True)
        return out
    except Exception:
        return []


def _fred_last(series):
    """Latest value of a FRED series via the keyless CSV endpoint."""
    try:
        r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=" + series, timeout=15)
        r.raise_for_status()
        for row in reversed(r.text.strip().splitlines()[1:]):
            parts = row.split(",")
            if len(parts) == 2 and parts[1] not in ("", ".", None):
                return float(parts[1])
    except Exception:
        return None
    return None


def _vix():
    try:
        import yfinance as yf
        h = yf.Ticker("^VIX").history(period="5d")
        if not h.empty:
            return round(float(h["Close"].dropna().iloc[-1]), 2)
    except Exception:
        return None
    return None


def _cnn_fng():
    """(current score, rating, ~90-day daily history) — history comes free in the same response."""
    try:
        r = requests.get(
            "https://production.dataviz.cnn.io/index/fearandgreed/graphdata",
            headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                                   "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
                     "Referer": "https://www.cnn.com/markets/fear-and-greed",
                     "Origin": "https://www.cnn.com"}, timeout=15)
        r.raise_for_status()
        j = r.json()
        fg = j.get("fear_and_greed", {})
        hist = []
        for pt in ((j.get("fear_and_greed_historical", {}) or {}).get("data") or []):
            try:
                hist.append(round(float(pt.get("y"))))
            except Exception:
                pass
        return round(float(fg.get("score"))), (fg.get("rating") or "").title(), hist[-90:]
    except Exception:
        return None, None, []


def _btc_fng():
    """(current value, classification, ~90-day daily history). API is newest-first → reversed."""
    try:
        r = requests.get("https://api.alternative.me/fng/?limit=90", timeout=15)
        r.raise_for_status()
        data = r.json().get("data") or []
        if not data:
            return None, None, []
        hist = []
        for d in reversed(data):
            try:
                hist.append(int(d.get("value")))
            except Exception:
                pass
        cur = data[0]
        return int(cur.get("value")), cur.get("value_classification"), hist[-90:]
    except Exception:
        return None, None, []


def _yf_quote(sym):
    """(price, pct-change) from the last two daily closes via yfinance."""
    try:
        import yfinance as yf
        c = yf.Ticker(sym).history(period="5d")["Close"].dropna()
        if len(c) >= 2:
            p, pv = float(c.iloc[-1]), float(c.iloc[-2])
            return p, ((p / pv - 1) * 100 if pv else None)
        if len(c) == 1:
            return float(c.iloc[-1]), None
    except Exception:
        pass
    return None, None


def _yf_last(sym):
    p, _ = _yf_quote(sym)
    return round(p, 2) if p is not None else None


def _cg_quote(cg_id):
    """(price, 24h %-change) for a CoinGecko coin id — covers tokens Yahoo doesn't list (e.g. HYPE)."""
    try:
        r = requests.get("https://api.coingecko.com/api/v3/simple/price",
                         params={"ids": cg_id, "vs_currencies": "usd", "include_24hr_change": "true"},
                         timeout=15)
        r.raise_for_status()
        j = r.json().get(cg_id, {}) or {}
        p, pct = j.get("usd"), j.get("usd_24h_change")
        return (float(p) if p is not None else None,
                float(pct) if pct is not None else None)
    except Exception:
        return None, None


def _cg_hist(cg_id, days=90):
    """~90-day daily close history for a CoinGecko coin id (for the hover sparkline)."""
    try:
        r = requests.get("https://api.coingecko.com/api/v3/coins/%s/market_chart" % cg_id,
                         params={"vs_currency": "usd", "days": days, "interval": "daily"},
                         timeout=20)
        r.raise_for_status()
        prices = r.json().get("prices") or []
        return [float(pt[1]) for pt in prices if pt and pt[1] is not None]
    except Exception:
        return []


# The app's PULSE_TICKERS / SECTOR_TICKERS, verbatim.
# Overview pulse — grouped by asset class in a fixed sequence: Indices → Commodities → Crypto → Forex.
# Line 1 (PULSE) is the index row. Line 2 (PULSE2) carries commodities, then crypto, then forex.
# The 10Y/3M yields live on the Market tab (yield curve) instead, so they're not duplicated here.
PULSE = [("^GSPC", "S&P 500", "", False), ("^NDX", "Nasdaq 100", "", False), ("^DJI", "Dow Jones", "", False),
         ("^RUT", "R2000", "", False), ("^GDAXI", "DAX", "", False), ("^FTSE", "FTSE 100", "", False),
         ("^N225", "Nikkei", "", False), ("^HSI", "Hang Seng", "", False), ("^KS11", "KOSPI", "", False)]
# Second pulse line — commodities, then crypto, then forex (a separate row on desktop; on mobile it
# merges with line 1 into one continuous grid). Both oils sit together; BTC/ETH/HYPE sit together.
# NOTE (2026-12-31): Yahoo gated CME futures (CL=F/BZ=F/GC=F/SI=F) to SIGNED-IN sessions only as of
# 2026-12-29 under new CME licensing, so the anonymous server-side pull returns nothing (the tiles
# went to dashes). Interim fix: use the liquid ETF proxies Yahoo itself now substitutes
# (USO/BNO/GLD/SLV) — keyless, reliable, and ETFs are NOT gated (the sector tiles pull ETFs from
# Yahoo fine). The price shown is the ETF, so the labels name it. TODO (post-New-Year): revisit a
# keyed feed for the real spot/futures number — e.g. Twelve Data (XAU/XAG) + FRED (WTI/Brent) — and
# watch whether more free feeds get locked down before committing.
PULSE2 = [("USO", "Oil · USO", "$", False), ("BNO", "Brent · BNO", "$", False),
          ("GLD", "Gold · GLD", "$", False), ("SLV", "Silver · SLV", "$", False),
          ("BTC-USD", "Bitcoin", "$", False), ("ETH-USD", "Ethereum", "$", False), ("cg:hyperliquid", "HYPE", "$", False),
          ("DX-Y.NYB", "DXY", "", False), ("EURUSD=X", "EUR/USD", "", False)]
SECTORS = [("XLK", "Technology"), ("XLF", "Financials"), ("XLV", "Health Care"), ("XLE", "Energy"),
           ("XLI", "Industrials"), ("XLC", "Comm. Services"), ("XLY", "Consumer Disc."),
           ("XLP", "Consumer Staples"), ("XLU", "Utilities"), ("XLRE", "Real Estate"),
           ("XLB", "Materials"), ("BTC-USD", "Digital Assets")]


def _spark(vals, n=90):
    """Compact a close series into a small ~n-point array for the hover mini-chart."""
    out = []
    for v in vals[-n:]:
        out.append(round(v) if abs(v) >= 100 else round(v, 2))
    return out


def fetch_pulse(lst=PULSE):
    out = []
    for sym, label, prefix, is_yield in lst:
        if sym.startswith("cg:"):                      # CoinGecko-sourced (tokens Yahoo lacks)
            cg_id = sym[3:]
            p, pct = _cg_quote(cg_id)
            hist = _spark(_cg_hist(cg_id, 90))
        else:
            p, pct = _yf_quote(sym)
            hist = _spark(_yf_hist(sym, "3mo"))
        out.append({"label": label, "price": p, "pct": pct, "prefix": prefix,
                    "is_yield": is_yield, "hist": hist})
    return out


def fetch_sectors():
    out = []
    for sym, label in SECTORS:
        p, pct = _yf_quote(sym)
        out.append({"label": label, "ticker": ("BTC" if sym == "BTC-USD" else sym), "pct": pct, "price": p})
    return out


def fetch_market():
    """Keyless market snapshot — VIX + F&G + curve + Fed + the Overview's macro-signal extras.
    Each source degrades to None independently; never aborts the build."""
    vix = _vix()
    fng, fng_lbl, fng_hist = _cnn_fng()
    btc, btc_lbl, btc_hist = _btc_fng()
    vix_hist = [round(v, 1) for v in _yf_hist("^VIX", "3mo")][-90:]
    t10, t2, fed = _fred_last("DGS10"), _fred_last("DGS2"), _fred_last("DFF")
    # Target RANGE (DFEDTARL/DFEDTARU) updates on the FOMC decision day, unlike the effective
    # rate DFF which lags a hike ~1-2 business days. Headline the range; keep DFF as "effective".
    fed_lo, fed_hi = _fred_last("DFEDTARL"), _fred_last("DFEDTARU")
    three_m = _yf_last("^IRX")               # 3M yield (for the 10Y−3M curve on Overview)
    skew = _yf_last("^SKEW")                  # CBOE SKEW (tail risk)
    vix9d = _yf_last("^VIX9D")               # 9-day VIX (vs 30-day → contango/backwardation)
    curve = None
    if t10 is not None and t2 is not None:
        spr = t10 - t2
        curve = "steepening" if spr > 0.5 else "flat" if spr > -0.1 else "inverted"
    vix_lbl = None
    if vix is not None:
        vix_lbl = "calm" if vix < 15 else "normal" if vix < 20 else "elevated" if vix < 30 else "high"
    return {"vix": vix, "vix_label": vix_lbl, "fng": fng, "fng_label": fng_lbl,
            "btc_fng": btc, "btc_fng_label": btc_lbl,
            "fng_hist": fng_hist, "btc_fng_hist": btc_hist, "vix_hist": vix_hist,
            "ten_year": t10, "two_year": t2, "three_month": three_m, "curve": curve, "fed_funds": fed,
            "fed_target_low": fed_lo, "fed_target_high": fed_hi,
            "skew": skew, "vix9d": vix9d}


def fetch_fundamentals_all(names, prices):
    """SEC-filing fundamentals per name (the app's Fundamentals tab), via the same pure
    `fundamentals.analyze()` module. Each ticker degrades to ok:False on its own error.

    Fetched CONCURRENTLY: every name does several independent network round-trips (SEC facts,
    quarter-end prices, yfinance forward-P/E + news), so a serial loop would blow the 10-minute
    refresh budget. A small worker pool keeps the whole batch well under a minute while staying
    within SEC's fair-access rate (≈2 SEC GETs/name × 5 workers ≈ 10 req/s peak). The global
    socket timeout bounds any one hung call without stalling the rest."""
    try:
        import fundamentals
    except Exception:
        return {}
    from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as _FutTimeout

    def one(t):
        try:
            res = fundamentals.analyze(t, prices.get(t))
            try:
                res["news"] = fundamentals.company_news(t)
            except Exception:
                res["news"] = []
            return t, res
        except Exception as e:
            return t, {"ok": False, "error": "%s: %s" % (type(e).__name__, e), "ticker": t}

    # Overall wall-clock ceiling for the WHOLE batch. The 30s socket timeout bounds a SINGLE call,
    # but each name makes several (SEC facts + yfinance forward-P/E + news) and yfinance throttles
    # hard at the open, so without this cap a slow Yahoo pushes the batch past the 10-min refresh
    # timeout — which froze the live site on 2026-11-17 (two runs killed mid-fundamentals). Fundamentals
    # are context, not the trade, so on timeout we return what completed and publish on schedule;
    # the rest render as "—" until the next refresh fills them in. (__main__ force-exits after the
    # write so the ≤5 straggler threads can never delay the publish.)
    FUND_BUDGET_S = 150
    out = {}
    ex = ThreadPoolExecutor(max_workers=5)
    futs = [ex.submit(one, t) for t in names]
    try:
        for fut in as_completed(futs, timeout=FUND_BUDGET_S):
            t, res = fut.result()
            out[t] = res
    except _FutTimeout:
        print("fundamentals: %ds budget hit — %d/%d done; publishing partial (rest degrade to '—')"
              % (FUND_BUDGET_S, len(out), len(names)))
    ex.shutdown(wait=False, cancel_futures=True)
    return out


def _yf_hist(sym, period="1y"):
    try:
        import yfinance as yf
        return [float(x) for x in yf.Ticker(sym).history(period=period)["Close"].dropna()]
    except Exception:
        return []


def _rv20(closes):
    """20-day annualised realised vol (%), for the S&P VRP calc."""
    c = closes[-21:]
    if len(c) < 21:
        return None
    rets = [math.log(c[i] / c[i - 1]) for i in range(1, len(c)) if c[i - 1] > 0]
    return statistics.pstdev(rets) * math.sqrt(252) * 100 if len(rets) >= 2 else None


_BROWSER_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                             "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
               "Accept": "text/html,application/xhtml+xml", "Accept-Language": "en-US,en;q=0.9"}


def _forward_pe_scrape():
    """S&P 500 forward P/E — Yahoo omits forwardPE for index ETFs (it's a per-stock analyst
    field), so scrape Finviz's quote snapshot, which publishes a holdings-weighted Forward P/E
    for the big S&P trackers. Tries SPY → IVV → VOO; first parseable value wins. Never raises."""
    import re
    for sym in ("SPY", "IVV", "VOO"):
        try:
            r = requests.get("https://finviz.com/quote.ashx?t=%s&p=d" % sym,
                             headers=_BROWSER_UA, timeout=15)
            if r.status_code != 200:
                continue
            # snapshot cell: <td ...>Forward P/E</td><td ...><b>22.34</b></td>  ('-' when absent)
            m = re.search(r"Forward P/E\s*</td>\s*<td[^>]*>\s*(?:<b[^>]*>)?\s*(-|[0-9]+(?:\.[0-9]+)?)",
                          r.text, re.IGNORECASE)
            if m and m.group(1) != "-":
                v = float(m.group(1))
                if 3.0 < v < 100.0:   # sanity band for an index forward P/E
                    return v
        except Exception:
            continue
    return None


def _nth_weekday(year, month, weekday, n):
    """The n-th `weekday` (Mon=0) of month; n<0 = last."""
    d = datetime.date(year, month, 1)
    first = d + datetime.timedelta(days=(weekday - d.weekday()) % 7)
    if n > 0:
        return first + datetime.timedelta(weeks=n - 1)
    cand = first
    while (cand + datetime.timedelta(weeks=1)).month == month:
        cand += datetime.timedelta(weeks=1)
    return cand


def _observed(d):
    """NYSE weekend-observance: Sat holiday → Fri, Sun → Mon."""
    if d.weekday() == 5:
        return d - datetime.timedelta(days=1)
    if d.weekday() == 6:
        return d + datetime.timedelta(days=1)
    return d


def _easter(y):
    a = y % 19; b = y // 100; c = y % 100; d = b // 4; e = b % 4; f = (b + 8) // 25
    g = (b - f + 1) // 3; h = (19 * a + b - d - g + 15) % 30; i = c // 4; k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7; m = (a + 11 * h + 22 * l) // 451
    return datetime.date(y, (h + l - 7 * m + 114) // 31, ((h + l - 7 * m + 114) % 31) + 1)


def _us_market_days(year):
    """NYSE/NASDAQ full closures + 1 pm-ET early closes for a year → [(name, date, type)]."""
    closed = [
        ("New Year's Day", _observed(datetime.date(year, 1, 1))),
        ("Martin Luther King Jr. Day", _nth_weekday(year, 1, 0, 3)),
        ("Washington's Birthday", _nth_weekday(year, 2, 0, 3)),
        ("Good Friday", _easter(year) - datetime.timedelta(days=2)),
        ("Memorial Day", _nth_weekday(year, 5, 0, -1)),
        ("Juneteenth", _observed(datetime.date(year, 6, 19))),
        ("Independence Day", _observed(datetime.date(year, 7, 4))),
        ("Labor Day", _nth_weekday(year, 9, 0, 1)),
        ("Thanksgiving Day", _nth_weekday(year, 11, 3, 4)),
        ("Christmas Day", _observed(datetime.date(year, 12, 25))),
    ]
    out = [(n, d, "closed") for n, d in closed]
    tg = _nth_weekday(year, 11, 3, 4)
    out.append(("Day after Thanksgiving", tg + datetime.timedelta(days=1), "early"))
    j3, j4 = datetime.date(year, 7, 3), datetime.date(year, 7, 4)
    if j4.weekday() != 5 and j3.weekday() < 5:          # not the Sat→Fri full-holiday case
        out.append(("Day before Independence Day", j3, "early"))
    xe = datetime.date(year, 12, 24)
    if xe.weekday() < 5 and _observed(datetime.date(year, 12, 25)) != xe:
        out.append(("Christmas Eve", xe, "early"))
    return out


def fetch_market_holidays():
    """Upcoming NYSE/NASDAQ holidays & early closes — computed from fixed rules (no API/key)."""
    today = datetime.date.today()
    rows = []
    for y in (today.year, today.year + 1):
        for name, d, typ in _us_market_days(y):
            if d >= today:
                rows.append({"date": d.isoformat(), "day": d.strftime("%a"), "name": name, "type": typ})
    rows.sort(key=lambda r: r["date"])
    return rows[:12]


def _sp500_forward_pe():
    """S&P 500 12-month-forward P/E. Yahoo/Finviz don't publish it for the index, so use the
    public historyofmarket.com JSON feed (cap-weighted forward consensus, no API key). Returns a
    sanity-banded float or None; never raises."""
    try:
        r = requests.get("https://historyofmarket.com/api/sp500/forward-pe.json",
                         headers=_BROWSER_UA, timeout=20)
        r.raise_for_status()
        v = float((r.json().get("current") or {}).get("forward"))
        if 3.0 < v < 100.0:
            return v
    except Exception:
        return None
    return None


def fetch_market_stats():
    """Everything the app's 📊 Market Stats tab shows — via the pure `macro` module + yfinance."""
    ms = {}
    try:
        yc = macro.yield_curve()
        ms["yield_curve"] = yc
        ms["fed"] = macro.fed_funds_rate()
        # The Market-Stats fed tile expects the same shape as the Overview pulse: FOMC
        # target range (DFEDTARL/DFEDTARU) as the headline, effective DFF as the subtitle.
        # These were only emitted on the `market` block, so the tile read undefined
        # `ms.fed_funds`/`ms.fed_target_*` and fell through to "—". (`fed` kept for back-compat.)
        ms["fed_funds"] = ms["fed"]
        ms["fed_target_low"] = _fred_last("DFEDTARL")
        ms["fed_target_high"] = _fred_last("DFEDTARU")
        ms["spread_2s10s"] = macro.curve_spread_2s10s(yc)
    except Exception:
        pass
    try:
        import yfinance as yf
        # Yahoo drops trailingPE/forwardPE for an S&P ETF intermittently (esp. forwardPE),
        # so walk the big S&P trackers until both are filled — one usually carries the field
        # when another doesn't. Same source, just more reliable.
        for _sym in ("SPY", "IVV", "VOO"):
            if ms.get("pe_trailing") is not None and ms.get("pe_forward") is not None:
                break
            try:
                info = yf.Ticker(_sym).info or {}
            except Exception:
                continue
            if ms.get("pe_trailing") is None and info.get("trailingPE") is not None:
                ms["pe_trailing"] = info.get("trailingPE")
            if ms.get("pe_forward") is None and info.get("forwardPE") is not None:
                ms["pe_forward"] = info.get("forwardPE")
    except Exception:
        pass
    # Yahoo almost never carries forwardPE for the ETFs — scrape the real holdings-weighted
    # figure (Finviz) so the tile isn't perpetually empty.
    if ms.get("pe_forward") is None:
        fp = _sp500_forward_pe()
        if fp is not None:
            ms["pe_forward"] = fp
            ms["pe_forward_src"] = "historyofmarket.com"
        else:
            fp = _forward_pe_scrape()
            if fp is not None:
                ms["pe_forward"] = fp
                ms["pe_forward_src"] = "Finviz"
    vh = _yf_hist("^VIX", "1y")
    if vh:
        now, prev = vh[-1], (vh[-2] if len(vh) > 1 else vh[-1])
        ms.update({"vix": round(now, 1), "vix_chg": round(now - prev, 2),
                   "vix_hi": round(max(vh), 1), "vix_lo": round(min(vh), 1),
                   "vix_avg": round(sum(vh) / len(vh), 1)})
    sh = _yf_hist("SPY", "3mo")
    rv = _rv20(sh) if sh else None
    if rv is not None:
        ms["spy_realized"] = round(rv, 1)
        if ms.get("vix") is not None:
            ms["vrp"] = round(ms["vix"] - rv, 1)
    for key, sym in (("ovx", "^OVX"), ("gvz", "^GVZ"), ("move", "^MOVE")):
        h = _yf_hist(sym, "5d")
        if h:
            now, prev = h[-1], (h[-2] if len(h) > 1 else h[-1])
            ms[key] = round(now, 1); ms[key + "_chg"] = round(now - prev, 2)
    try:
        ms["calendar"] = macro.econ_calendar()
    except Exception:
        ms["calendar"] = []
    return ms


# ── Options-chain embed ──────────────────────────────────────────────────────────
# The static site has no live backend, so the browsable Options Chain must be baked into
# the JSON. Bounded (expiries + strike band) to keep the file light and the scan fast.
CHAIN_WEEKLY_DTE_MAX  = 49   # embed EVERY expiry out to ~7 weeks → a chain tab for each week
CHAIN_FAR_TARGET_DTES = [63, 90]   # plus the nearest expiry to each longer monthly horizon
CHAIN_DTE_MAX      = 120    # only consider expiries within ~4 months
CHAIN_STRIKE_BAND  = 0.25   # strikes within ±25% of spot …
CHAIN_STRIKES_SIDE = 28     # … and at most this many each side of ATM


def _fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def fetch_chains(names, prices):
    """Per name: a bounded set of expiries, each with the calls/puts ladder (strike, delta,
    bid, ask, IV%, OI). Compact keys keep the JSON small. Never raises for one bad name."""
    import tradier
    import datetime as _dt
    import bisect
    if not tradier.is_configured():
        return {}
    today = _dt.date.today()
    out = {}
    for t in names:
        try:
            spot = _fnum(prices.get(t))
            exps = list(dict.fromkeys(tradier.get_expirations(t) or []))
            avail = []
            for e in exps:
                try:
                    d = (_dt.date.fromisoformat(e) - today).days
                except Exception:
                    continue
                if 0 <= d <= CHAIN_DTE_MAX:
                    avail.append((e, d))
            if not avail:
                continue
            # One expiry PER WEEK out to ~7 weeks so the browsable chain has a tab for each
            # week (the old nearest-target snapping left 2-week gaps across the working window
            # CSP/CC trade). Prefer the Friday standard weekly in each 7-day bucket, else the
            # latest DTE — this deliberately skips the daily expiries index ETFs list, which
            # would balloon the JSON. Then add the nearest expiry to each longer monthly
            # horizon. Names without weeklies simply contribute whatever they list.
            weekly = {}
            for e, d in avail:
                if d > CHAIN_WEEKLY_DTE_MAX:
                    continue
                wk = d // 7
                try:
                    is_fri = _dt.date.fromisoformat(e).weekday() == 4
                except Exception:
                    is_fri = False
                cur = weekly.get(wk)
                if cur is None or (is_fri and not cur[2]) or (is_fri == cur[2] and d > cur[1]):
                    weekly[wk] = (e, d, is_fri)
            chosen = {e: d for (e, d, _f) in weekly.values()}
            for tgt in CHAIN_FAR_TARGET_DTES:
                e, d = min(avail, key=lambda x: abs(x[1] - tgt))
                chosen[e] = d
            picked = sorted(chosen.items(), key=lambda x: x[1])
            lo = spot * (1 - CHAIN_STRIKE_BAND) if spot else None
            hi = spot * (1 + CHAIN_STRIKE_BAND) if spot else None
            exp_out = []
            for e, d in picked:
                opts = tradier.get_option_chain(t, e, greeks=True) or []
                calls, puts = [], []
                for o in opts:
                    k = _fnum(o.get("strike"))
                    if k is None or (lo is not None and (k < lo or k > hi)):
                        continue
                    g = o.get("greeks") or {}
                    iv = g.get("mid_iv") or g.get("smv_vol")
                    dv = g.get("delta")
                    row = {"k": k,
                           "d": round(_fnum(dv), 3) if dv is not None else None,
                           "b": _fnum(o.get("bid")), "a": _fnum(o.get("ask")),
                           "iv": round(_fnum(iv) * 100, 1) if iv else None,
                           "oi": int(o.get("open_interest") or 0)}
                    (calls if o.get("option_type") == "call" else puts).append(row)

                def _trim(rows):
                    rows.sort(key=lambda r: r["k"])
                    if spot and len(rows) > 2 * CHAIN_STRIKES_SIDE:
                        i = bisect.bisect_left([r["k"] for r in rows], spot)
                        rows = rows[max(0, i - CHAIN_STRIKES_SIDE): i + CHAIN_STRIKES_SIDE]
                    return rows

                calls, puts = _trim(calls), _trim(puts)
                if calls or puts:
                    exp_out.append({"exp": e, "dte": d, "calls": calls, "puts": puts})
            if exp_out:
                out[t] = {"spot": round(spot, 2) if spot else None, "expiries": exp_out}
        except Exception:
            continue
    return out


def _iv_rank_stats():
    """Per-ticker (low, high, n) of ATM-IV history from data/iv_history.csv, plus the span in weeks.
    This CSV is appended daily by scripts/log_iv.py, so IV Rank widens toward a full year over time."""
    import csv as _csv
    import datetime as _dt
    path = HERE / "data" / "iv_history.csv"
    vals, dates = {}, []
    try:
        with open(path, newline="") as f:
            for r in _csv.DictReader(f):
                try:
                    v = float(r["atm_iv"])
                except (TypeError, ValueError, KeyError):
                    continue
                t = (r.get("ticker") or "").strip().upper()
                if t:
                    vals.setdefault(t, []).append(v)
                if r.get("date"):
                    dates.append(r["date"])
    except FileNotFoundError:
        return {}, 0
    weeks = 0
    if dates:
        try:
            weeks = max((_dt.date.fromisoformat(max(dates)) - _dt.date.fromisoformat(min(dates))).days // 7, 0)
        except Exception:
            weeks = 0
    stats = {t: (min(v), max(v), len(v)) for t, v in vals.items() if len(v) >= 10}
    return stats, weeks


def enrich_overview(data):
    """Add two columns to each Watchlist-Overview row, from data already in hand:
      • earnings_date — the next earnings date the engine already computed per ticker (signals).
      • ivr           — IV Rank of the current avg ATM IV within the logged IV history (0–100)."""
    earn = {}
    for s in data.get("signals", []):
        t, ed = s.get("ticker"), s.get("earnings_date")
        if t and ed and t not in earn:
            earn[t] = ed
    stats, weeks = _iv_rank_stats()
    data["iv_rank_weeks"] = weeks
    for o in data.get("overview", []):
        t = o.get("ticker")
        if t in earn and not o.get("earnings_date"):
            o["earnings_date"] = earn[t]
        c, p = o.get("c_iv"), o.get("p_iv")
        cur = (c + p) / 2 if (c is not None and p is not None) else (c if c is not None else p)
        st = stats.get(t)
        if st and cur is not None and st[1] > st[0]:
            lo, hi, _n = st
            o["ivr"] = round(max(0.0, min(100.0, (cur - lo) / (hi - lo) * 100)))
        else:
            o["ivr"] = None
    return data


def refresh_tiles(data):
    """Refresh ONLY the always-moving, non-Tradier tiles — indices/metals/crypto/FX (pulse),
    the sector heatmap, and the Market-tab stats. These come from yfinance / CoinGecko / FRED,
    so they're safe to run 24/7 and never touch Tradier. Stamps the tiles with their own
    `market_at` so the front-end can tell tile freshness from the Tradier scan age."""
    data["market"] = fetch_market()
    data["pulse"] = fetch_pulse()
    data["pulse2"] = fetch_pulse(PULSE2)            # global/alt second line
    data["sectors"] = fetch_sectors()
    data["market_stats"] = fetch_market_stats()
    data["market_holidays"] = fetch_market_holidays()
    data["market_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    return data


def _load_base():
    """The last published signals.json that a light refresh merges into. The workflow pre-populates
    site/data/signals.json from the `data` branch (the freshest full scan); fall back to fetching it
    from raw if that local copy is missing."""
    try:
        return json.loads((OUT / "signals.json").read_text())
    except Exception:
        pass
    try:
        r = requests.get("https://raw.githubusercontent.com/cybercurry/options-dashboard/data/signals.json",
                         timeout=20)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


def _load_published():
    """The freshest published signals.json from the `data` branch (raw), used to carry the context
    cache (sector + earnings) forward across cycles. One quick GET; {} on any failure (cold start)."""
    try:
        r = requests.get("https://raw.githubusercontent.com/cybercurry/options-dashboard/data/signals.json",
                         timeout=10)
        r.raise_for_status()
        j = r.json()
        return j if isinstance(j, dict) else {}
    except Exception:
        return {}


def _seed_context(published):
    """The context cache to inject into THIS scan. Prefer the published 'context' block; if it's not
    there yet (first run after the split), reconstruct it from the last publish's overview (sector) and
    signals (earnings_date) so the switch-over starts WARM — no cold cycle of blank sectors. asof=now
    marks the carried values current, so the post-publish top-up re-validates them gradually (once/day),
    not all at once."""
    if not isinstance(published, dict):
        return {}
    ctx = published.get("context")
    if isinstance(ctx, dict) and ctx:
        return ctx
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    out = {}
    for o in published.get("overview", []) or []:
        t = str(o.get("ticker") or "").upper()
        if t:
            out[t] = {"sector": o.get("sector") or "—", "earnings": o.get("earnings_date"), "asof": now}
    for s in published.get("signals", []) or []:
        t = str(s.get("ticker") or "").upper()
        ed = s.get("earnings_date")
        if t and ed and t in out and not out[t].get("earnings"):
            out[t]["earnings"] = ed
    return out


def light_refresh():
    """Tiles-only refresh (24/7). Keeps the last full scan's Tradier data — signals, overview,
    chains, fundamentals, universe — exactly as-is, so the Signals tab still shows the last
    market-hours read to plan the open, and re-pulls ONLY the market tiles. Deliberately preserves
    `generated_at` (the Tradier-scan age) so stale stock data never looks fresh."""
    data = _load_base()
    if data is None:
        raise SystemExit("light refresh: no base signals.json to merge into — nothing written")
    refresh_tiles(data)
    data.setdefault("generated_at", data["market_at"])   # keep the Tradier-scan age; seed only if absent
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "signals.json").write_text(json.dumps(data, indent=2, default=str))
    print("light refresh — tiles updated; {} signals / {} overview rows preserved (generated_at={})".format(
        len(data.get("signals", [])), len(data.get("overview", [])), data.get("generated_at")))


# ─── Expected-Move hit-rate history ────────────────────────────────────────────────────────────
# The Option-Chain EM strip shows how often the stock has historically stayed within a move the size
# the Expected Move currently implies. The EM itself is computed live in the front-end (1 SD = spot ×
# ATM IV × √(DTE/365)); the only thing that needs history is the stock's OWN realized-move
# distribution, which comes straight from Tradier daily closes — no third party. We store, per ticker,
# the percentiles of |realized move| over a few calendar-day horizons; the front-end looks up where the
# live EM% falls on that curve to get the hit rate. Computed once/day, AFTER the core publishes,
# bounded — so it never blocks the trade scan (same pattern as the sector/earnings context cache).
_EM_Q = [1, 5, 10, 25, 50, 75, 90, 95, 99]     # percentile grid of |realized move| (%)
_EM_BUCKETS = [7, 30, 60]                        # calendar-day horizons; the strip maps a DTE to the nearest
_EM_YEARS = 2                                     # history window

def _pctiles(vals, qs):
    """Linear-interpolated percentiles of `vals` at the percent levels `qs` (0–100). Pure-python."""
    xs = sorted(v for v in vals if v is not None)
    n = len(xs)
    if n == 0:
        return None
    out = []
    for q in qs:
        if n == 1:
            out.append(round(xs[0], 3)); continue
        pos = (q / 100.0) * (n - 1)
        lo = int(pos); hi = min(lo + 1, n - 1); frac = pos - lo
        out.append(round(xs[lo] + (xs[hi] - xs[lo]) * frac, 3))
    return out

def fetch_em_hist(tickers, existing, budget_s=60, max_age_h=20):
    """Per-ticker |realized move| percentiles over a few calendar-day horizons, from ~2yr of Tradier
    daily closes. Feeds the EM strip's historical hit rate. Carries forward; only missing/stale tickers
    are refetched, bounded by a wall-clock budget, so a slow day just means some tickers refresh next
    cycle. Never raises — returns the whole em_hist block to publish."""
    import time as _time
    import tradier
    prev = existing if isinstance(existing, dict) else {}
    out_t = dict(prev.get("t") or {})
    now = datetime.datetime.now(datetime.timezone.utc)
    nowiso = now.isoformat(timespec="seconds")
    deadline = _time.time() + max(0, budget_s)
    start = (now.date() - datetime.timedelta(days=int(_EM_YEARS * 365) + 25)).isoformat()
    end = now.date().isoformat()
    wins = [max(1, round(cal * 252.0 / 365.0)) for cal in _EM_BUCKETS]   # calendar → trading-day windows

    def _stale(entry):
        if not isinstance(entry, dict):
            return True
        a = entry.get("a")
        if not isinstance(a, str):
            return True
        try:
            return (now - datetime.datetime.fromisoformat(a)).total_seconds() >= max_age_h * 3600
        except Exception:
            return True

    for t in [str(x).upper() for x in (tickers or [])]:
        if _time.time() >= deadline:
            break
        if not _stale(out_t.get(t)):
            continue
        try:
            hist = tradier.get_history(t, interval="daily", start=start, end=end)
            closes = [float(d.get("close")) for d in (hist or [])
                      if d.get("close") not in (None, "")]
            if len(closes) < 40:
                continue
            m = []
            for w in wins:
                if len(closes) <= w:
                    m.append([])
                    continue
                moves = [abs(closes[i] / closes[i - w] - 1.0) * 100.0
                         for i in range(w, len(closes)) if closes[i - w]]
                m.append(_pctiles(moves, _EM_Q) or [])
            out_t[t] = {"a": nowiso, "m": m}
        except Exception:
            continue
    return {"q": _EM_Q, "buckets": _EM_BUCKETS, "years": _EM_YEARS, "t": out_t}


def main():
    import time as _time
    _t0 = _time.time()
    def _lap(msg):                   # phase timing → CI log, so we can see exactly where the budget goes
        print("[t+{:6.1f}s] {}".format(_time.time() - _t0, msg), flush=True)
    ENGINE_DEADLINE_S = 450          # hard ceiling for the whole engine. The single-pass refactor
                                     # (batched quotes + cached expirations) roughly halved per-ticker
                                     # Tradier time, so the ~3x-larger universe (cap 120->360) still
                                     # finishes well inside this; the extra room is for a degraded day.
                                     # Sits under the workflow's 480s per-attempt timeout.
    threading.Thread(target=_deadline_watchdog, args=(ENGINE_DEADLINE_S,), daemon=True).start()
    uni = load_universe()
    # Default universe (what every anonymous visitor sees) — captured before we fold in users'
    # picks, so the front-end can always tell the two apart.
    default_wheel = [str(t).upper() for t in uni.get("wheel", [])]
    default_growth = [str(t).upper() for t in uni.get("growth", [])]
    default_set = set(default_wheel) | set(default_growth)
    # Fold registered users' private picks (deduped, capped) into the scan so their tickers get
    # real data. New symbols enter the "wheel" bucket → full CSP/CC/LEAP treatment, which is the
    # richest research view. Each unique symbol is fetched once (Tradier/SEC load stays minimal).
    extra = [t for t in _user_tickers() if t not in default_set][:USER_TICKER_CAP]
    if extra:
        uni["wheel"] = list(uni.get("wheel", [])) + extra
    # Context (sector + earnings) is SEPARATE from the trade scan: carry it forward from the last
    # publish and inject it so the scan reads it from memory — zero Yahoo calls, so the Tradier scan
    # always finishes fast and publishes, no matter what Yahoo is doing. (Topped up after publish, below.)
    _published = _load_published()
    ctx_seed = _seed_context(_published)
    em_prev = (_published.get("em_hist") if isinstance(_published, dict) else None) or {}
    signals.load_context(ctx_seed)
    signals.load_indicators(_published.get("indicators") if isinstance(_published, dict) else None)  # carry-forward TA on a history miss
    _lap("universe={} names (default {} + {} user); context seed={} → starting Tradier scan".format(
        len(uni.get("wheel", [])) + len(uni.get("growth", [])), len(default_set), len(extra), len(ctx_seed)))
    data = signals.scan(uni)                       # {"signals": [...], "leaps": [...], "params": {...}}  (Tradier)
    _lap("Tradier scan DONE: {} signals, {} overview rows, {} leaps".format(
        len(data.get("signals", [])), len(data.get("overview", [])), len(data.get("leaps", []))))
    data["generated_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    # universe payload keeps the DEFAULT list distinct from the user-added extras, so the
    # front-end renders the default watchlist by default and can filter to a signed-in user's own
    # picks (matched client-side against their private Supabase list) without mixing the two.
    data["universe"] = {"wheel": len(default_wheel),
                        "growth": len(default_growth),
                        "source": uni.get("_source"),
                        "wheel_names": default_wheel,
                        "growth_names": default_growth,
                        "user_names": extra}
    # Seed the non-Tradier context (market tiles, chains, fundamentals) from the LAST GOOD publish so the
    # core is COMPLETE and publishable the instant the Tradier scan is done. If the heavy best-effort
    # refresh below is cut by the deadline (a degraded Yahoo/Tradier day), these stay — stale but present
    # and honestly stamped (market_at keeps its old time) — so no tab blanks.
    _base = _load_base() or {}
    for _k in ("market", "pulse", "pulse2", "sectors", "market_stats", "market_holidays", "market_at",
               "chains", "fundamentals"):
        if _k in _base:
            data[_k] = _base[_k]
    data.setdefault("fundamentals", {})
    data.setdefault("chains", {})
    data["context"] = ctx_seed                      # carry the context cache forward (replaced post-publish below)
    data["em_hist"] = em_prev                        # carry EM realized-move history forward (refreshed post-publish)
    # Fresh Tradier signals + overview are ready → register NOW so the watchdog can ship them even if the
    # yfinance-heavy tiles/enrichment below stall (refresh_tiles was the 2026-11-17 open's real blocker).
    _PENDING["data"] = data
    _lap("core REGISTERED (publishable) — best-effort enrichment follows")
    _names = [o.get("ticker") for o in data.get("overview", []) if o.get("ticker")]
    _prices = {o.get("ticker"): o.get("price") for o in data.get("overview", [])}
    enrich_overview(data)                           # best-effort: earnings_date & IV Rank onto overview rows
    _lap("enrich_overview done")
    refresh_tiles(data)                             # best-effort: fresh market/pulse/sectors/market_stats tiles
    _lap("refresh_tiles done (Yahoo/FRED/CoinGecko)")
    data["fundamentals"] = fetch_fundamentals_all(_names, _prices)   # best-effort (Yahoo; batch-bounded)
    _lap("fundamentals done ({} tickers)".format(len(data.get("fundamentals", {}))))
    data["chains"] = fetch_chains(_names, _prices)                   # best-effort (Tradier option chains)
    _lap("chains done ({} tickers)".format(len(data.get("chains", {}))))
    # Top up the context cache from Yahoo for NEXT cycle — LOWEST priority, after everything else, so a
    # slow Yahoo only ever costs some tickers a later refresh. Budget-bounded; refetches only stale/missing.
    data["context"] = signals.refresh_context(_names, ctx_seed, budget_s=60, max_age_h=20)
    _lap("context top-up done ({} cached)".format(len(data.get("context", {}))))
    data["em_hist"] = fetch_em_hist(_names, em_prev, budget_s=60, max_age_h=20)   # EM hit-rate history (once/day)
    _lap("em_hist done ({} tickers)".format(len((data.get("em_hist", {}) or {}).get("t", {}))))
    _DONE.set()                                     # finished in time — stand the watchdog down
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "signals.json").write_text(json.dumps(data, indent=2, default=str))
    _lap("WROTE signals.json — full cycle complete")
    print("wrote {} — {} signals, {} leaps (universe: {})".format(
        OUT / "signals.json", len(data.get("signals", [])), len(data.get("leaps", [])), data["universe"]))


if __name__ == "__main__":
    import sys
    if "--light" in sys.argv[1:]:
        light_refresh()
    else:
        main()
        # signals.json is written and closed inside main(); exit NOW so any still-running
        # fundamentals worker thread (a slow yfinance call) can never delay the publish step.
        sys.stdout.flush()
        os._exit(0)
