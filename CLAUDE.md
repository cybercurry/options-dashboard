# CLAUDE.md — options-dashboard (OI Dashboard)

**READ THIS FIRST. This repo has a hard privacy boundary.**

---

## ⚠️ THIS IS THE PUBLIC APP

This is the **Options Intelligence (OI) Dashboard** — a **PUBLIC** Streamlit app,
deployed to **https://options-dashboard-jay.streamlit.app** (anyone with the link
can view it).

### The one rule that overrides everything

**The OI dashboard must NEVER contain, read, display, or hint at the owner's
IBKR account data** — account numbers, held positions, open trades, share/lot
counts, cost basis, P&L, NLV, free-to-write capacity, or anything derived from
the brokerage account. It is **anonymous** and must stay that way.

If a task would put any of that on this app, **STOP** — it belongs in the private
`~/ibkr-tracker` repo instead. When unsure, treat it as private and ask.

**Incident (2026-08-12):** a prior session added a "📌 Positions" tab that read an
open-positions block from the published sheet and displayed it. Nothing had leaked
(the sheet had no positions block yet), but it was removed as a security fix. **Do
NOT re-add any positions / holdings / trade-management / "import my IBKR" view
here.** That capability lives only in the private tracker.

---

## The two-repo boundary (do not blur these)

| | `~/options-dashboard` (THIS repo) | `~/ibkr-tracker` |
|---|---|---|
| Audience | **PUBLIC** — shareable, anonymous | **PRIVATE** — owner only |
| Purpose | Options research / education on a hand-picked watchlist | Plan & manage the owner's real IBKR portfolio |
| Data in | Tradier + yfinance + a **hand-curated watchlist** (tickers only, committed in the repo) | IBKR Flex (positions, trades, cash) → private Google Sheet |
| Contains IBKR account data? | **NEVER** | Yes, by design |
| Deploy | Streamlit Cloud (public) | Local cron + private Sheet + GitHub Action |

They may share **engine code** (rules + market data), but **never a live data link
and never account data**. The owner jumps between the two from the same machine —
keep them cleanly separated.

- Watchlist tickers are **hand-curated** (watchlist.json / sidebar / wheel_universe.json). They must **never** auto-populate from IBKR
  holdings — that would make the public watchlist equal the portfolio.

---

## What this app is (quick orient)

**The LIVE product is the static site** `site/index.html`, built by **`build_json.py`** (engine
`signals.py` → `tradier.py`) → `site/data/signals.json`, published to the **`data` branch** and
deployed by **Cloudflare Pages** to **optionintel.app**. Refresh is driven **solely by cron-job.org**
(every 10 min, 24/7). See **`WORKLOG.md`** for the full refresh + reliability architecture.

`app.py` is the **old Streamlit app, KEPT as a manual backup** (not the live product). It still
imports `sheets.py` (legacy published-CSV reader — the external sheet source was retired 2026-11-03,
so the committed `wheel_universe.json` lists are always used), so **do not delete `sheets.py`**.

Other key files: `tradier.py` (data) · `signals.py` (wheel engine) · `build_fundamentals.py` +
`fundamentals.py` (SEC/Yahoo fundamentals) · `macro.py` (FRED/calendar) ·
`Selection_Trade_Criteria_v1.md` (rules spec) · `wheel_universe.json` · `watchlist.json`.

- **Data layer:** Tradier-first (real quotes/chains/IV/greeks via `tradier.py`);
  yfinance is the fallback (crypto, `^`-indices, misses). Black-Scholes
  (`_bs_greeks`) survives only as a last-resort greek fallback.
- **Tabs:** Overview · Deep Dive · Options Chain · 📊 Market Stats (yield curve +
  Fed rate via keyless FRED + this-week economic calendar) · 🎯 Signals · 🔬
  Fundamentals.

## Default watchlist — SYNC DAILY from the sheet (standing job, do NOT retire)

The app's **default** universe (`wheel_universe.json`) is owned by **Jay's private Google Sheet**,
not by hand-edits here. Keep them in sync — this is a standing requirement that keeps getting
forgotten; do not "retire" it again.

- **Source:** the `IBKR Wheel Dashboard` sheet on the **JH Google account** (Sheets connector
  labelled *"JH sheets"*), spreadsheet id **`1CYRorcHPFfIjCdmO0s_w84DR_UZQ849W129LxMLcgI8`**,
  tab **`APPROVED`**. Column **A** (under `WHEEL`) → `wheel`; column **F** (under `GROWTH *`) →
  `growth`. Skip the two header rows + blanks, uppercase, dedupe.
- **Read ONLY the APPROVED tab.** That sheet also has `Open Positions`, `Stock Lots`,
  `Covered Calls`, `Income`, etc. — **never read or copy those**; this is the PUBLIC app and the
  privacy boundary above still applies. Tickers only.
- The other APPROVED columns (CC ETFS, PREF INCOME, CRYPTO, COMMODITIES) are **not** in the default.
- **Cadence:** a scheduled task re-reads the tab **daily at ~15:41 Dubai (11:41 UTC)** — after the
  sheet's afternoon refresh, so it captures the full previous US trading day — and, if `wheel` or
  `growth` changed, updates `wheel_universe.json` and pushes (push → CI refresh). The task is
  `trig_018g84aif3hGjq97tkNhWTNr` ("Daily watchlist sync from sheet"); it needs the **Google Sheets
  ("JH sheets")** connector attached in the routine settings to read the sheet. If the scheduled
  task is ever missing, recreate it; if asked to update the default, read the sheet —
  don't hand-edit from memory.

## Security TODO (still open)

The git remote embeds a **plaintext GitHub PAT** (`ghp_…` in `git remote -v`).
Rotate it on GitHub and switch the remote to SSH
(`git@github.com:cybercurry/options-dashboard.git`). Do not echo the token.
