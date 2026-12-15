"""
sync_universe_from_sheet.py — rebuild wheel_universe.json from the private IBKR Wheel
Dashboard sheet, TICKERS ONLY.

PRIVACY (see CLAUDE.md): this reads ONLY the `APPROVED` and `SETTINGS` tabs and emits ONLY
ticker symbols. It must NEVER read, carry, or commit anything from the account tabs
(Open Positions, Stock Lots, Covered Calls, Distributions, CAPITAL, Income, Performance).
wheel_universe.json is tickers-only by construction; keep it that way.

Rule (the owner's spec):
  1. Take the approved tickers from the APPROVED tab's WHEEL and GROWTH* columns.
  2. Drop any ticker whose SETTINGS 'Sleeve' is 'Suspended'.
  -> wheel = APPROVED.WHEEL  - suspended
     growth = APPROVED.GROWTH - suspended

Inputs are the raw JSON returned by the Google Sheets `get_values` tool for each tab, i.e.
an object with a "values" key holding a 2-D array of cell strings. This keeps the transform
deterministic and unit-testable offline — the network read happens in the caller (a Claude
session with the Sheets connector), never here.

Safety: on any parse failure or an implausibly empty result, this writes NOTHING and exits
non-zero, so the caller keeps the last good committed list (same fallback principle as the
retired sheets.py).
"""

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_TICKER = re.compile(r"^[A-Z][A-Z0-9.\-]{0,5}$")      # plausible US ticker
# header/label words that must never be mistaken for a ticker
_SKIP = {
    "WHEEL", "GROWTH", "CC", "ETF", "ETFS", "PREF", "INCOME", "CRYPTO", "COMMODITIES",
    "OWN", "MANAGED", "HARD", "ASSETS", "SPECULATIVE", "TICKER", "SLEEVE", "CLASSIFY",
    "SECTOR", "CATEGORIES", "SUSPENDED", "WHEEL", "NA", "N/A",
}
_SUSPENDED = "SUSPENDED"
_BLANK_RUN_STOP = 4       # this many consecutive blank cells ends a column's list


def _norm(s):
    return (s or "").strip().upper()


def _values(obj):
    """Pull the 2-D 'values' array out of a get_values response (or a bare list)."""
    if isinstance(obj, dict):
        return obj.get("values") or obj.get("content", {}).get("values") or []
    return obj or []


def _find_header(rows, want_exact=None, want_prefix=None, max_scan=4):
    """Return (row_index, col_index) of the first header cell matching want_exact (==) or
    want_prefix (startswith), scanning the first `max_scan` rows. None if not found."""
    for r, row in enumerate(rows[:max_scan]):
        for c, cell in enumerate(row):
            v = _norm(cell)
            if want_exact is not None and v == want_exact:
                return r, c
            if want_prefix is not None and v.startswith(want_prefix):
                return r, c
    return None


def _column_tickers(rows, header_row, col, suspended):
    """Collect valid, non-suspended tickers down `col`, starting below `header_row`,
    stopping after _BLANK_RUN_STOP consecutive blanks. De-duped, order preserved."""
    out, seen, blanks = [], set(), 0
    for row in rows[header_row + 1:]:
        val = _norm(row[col]) if col < len(row) else ""
        if not val:
            blanks += 1
            if blanks >= _BLANK_RUN_STOP:
                break
            continue
        blanks = 0
        if val in _SKIP or not _TICKER.match(val):
            continue
        if val in suspended or val in seen:
            continue
        seen.add(val)
        out.append(val)
    return out


def suspended_set(settings_values):
    """Set of tickers whose SETTINGS 'Sleeve' == 'Suspended'."""
    rows = settings_values
    th = _find_header(rows, want_exact="TICKER")
    sh = _find_header(rows, want_exact="SLEEVE")
    if not th or not sh:
        raise ValueError("SETTINGS: could not locate 'Ticker' and 'Sleeve' header columns")
    tcol, scol = th[1], sh[1]
    header_row = max(th[0], sh[0])
    out = set()
    for row in rows[header_row + 1:]:
        tk = _norm(row[tcol]) if tcol < len(row) else ""
        sl = _norm(row[scol]) if scol < len(row) else ""
        if tk and _TICKER.match(tk) and sl == _SUSPENDED:
            out.add(tk)
    return out


def build_lists(approved_values, settings_values):
    """Return (wheel, growth) applying the owner's rule. Raises on an unusable parse."""
    suspended = suspended_set(settings_values)

    wheel_hdr = _find_header(approved_values, want_exact="WHEEL")
    growth_hdr = _find_header(approved_values, want_prefix="GROWTH")
    if not wheel_hdr or not growth_hdr:
        raise ValueError("APPROVED: could not locate 'WHEEL' and 'GROWTH' header columns")

    wheel = _column_tickers(approved_values, wheel_hdr[0], wheel_hdr[1], suspended)
    growth = _column_tickers(approved_values, growth_hdr[0], growth_hdr[1], suspended)

    if not wheel:
        raise ValueError("APPROVED: WHEEL column parsed empty — refusing to publish a blank list")
    return wheel, growth


_NOTE = ("Signal universe — SYNCED DAILY from the private 'IBKR Wheel Dashboard' sheet "
         "(APPROVED tab WHEEL/GROWTH columns, minus any ticker marked 'Suspended' in SETTINGS). "
         "Tickers only; never account data. Edit the lists IN THE SHEET, not here — local edits "
         "are overwritten by the next sync. Duplicates are deduped at read time.")


def render(wheel, growth):
    return {"note": _NOTE, "wheel": wheel, "growth": growth}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Rebuild wheel_universe.json from the sheet (tickers only).")
    ap.add_argument("--approved", required=True, help="JSON file: get_values response for APPROVED tab")
    ap.add_argument("--settings", required=True, help="JSON file: get_values response for SETTINGS tab")
    ap.add_argument("--out", default=str(HERE / "wheel_universe.json"), help="target wheel_universe.json")
    ap.add_argument("--dry-run", action="store_true", help="print result + diff, write nothing")
    args = ap.parse_args(argv)

    try:
        approved = _values(json.loads(Path(args.approved).read_text()))
        settings = _values(json.loads(Path(args.settings).read_text()))
        wheel, growth = build_lists(approved, settings)
    except Exception as e:
        print(f"SYNC ABORTED (keeping last good list): {e}", file=sys.stderr)
        return 2

    new = render(wheel, growth)

    cur = {}
    try:
        cur = json.loads(Path(args.out).read_text())
    except Exception:
        pass
    cur_w, cur_g = cur.get("wheel", []), cur.get("growth", [])

    def _diff(old, new_):
        added = [t for t in new_ if t not in old]
        removed = [t for t in old if t not in new_]
        return added, removed
    wa, wr = _diff(cur_w, wheel)
    ga, gr = _diff(cur_g, growth)

    print(f"wheel  ({len(wheel)}): {', '.join(wheel)}")
    print(f"growth ({len(growth)}): {', '.join(growth)}")
    print(f"wheel  +{wa or '[]'}  -{wr or '[]'}")
    print(f"growth +{ga or '[]'}  -{gr or '[]'}")

    changed = (wheel != cur_w) or (growth != cur_g)
    if not changed:
        print("No change — lists already match the sheet.")
        return 0
    if args.dry_run:
        print("(dry-run) not written.")
        return 0

    Path(args.out).write_text(json.dumps(new, indent=2) + "\n")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
