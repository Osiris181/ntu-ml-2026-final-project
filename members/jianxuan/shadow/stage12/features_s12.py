"""Stage 12 feature blocks 12B / 12C / 12D (PREREG_STAGE12_ALPHA_v2: v1 §3) and the static US price cache (§3.2).

Every value of row (stock, t) uses stock sessions s <= t-1 and US sessions with us_date <= t-1.

12B reads ^IXIC, ^GSPC and ^VIX from that cache (v2), not from the course global file: in
`data/global/global_data.csv` those columns hold the previous row's close, so US sessions on Taiwan holidays are
absent there. No Stage 12 block reads the global file; BASE is built elsewhere and is unchanged.
"""
import hashlib
import shutil
import subprocess
import tempfile
import textwrap
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from shared.data_loader import KEYS

ROOT = Path(__file__).resolve().parents[4]
CUTOFF = pd.Timestamp("2025-12-31")
OUT = ROOT / "results/jianxuan_shadow/stage12"
EXT = OUT / "data_ext"
STOCK_TICKERS = ("TSM", "NVDA", "AMD", "AAPL")                  # v1 §3.2
INDEX_TICKERS = ("^IXIC", "^GSPC", "^VIX")                      # v2
EXT_TICKERS = STOCK_TICKERS + INDEX_TICKERS
EXT_START, EXT_END_EXCLUSIVE = "2019-11-01", "2026-01-01"      # 2026 rows are never even requested
US_LOCAL = ("^SOX", "XLK", "XLF")
Z_DIMS = ("^SOX", "^IXIC", "^GSPC", "XLK", "XLF", "^VIX", *STOCK_TICKERS)
WINDOW, MIN_OBS, LAM = 250, 120, 1.0                            # registered, never tuned

OPEN, HIGH, LOW, CLOSE = "etl:adj_open", "etl:adj_high", "etl:adj_low", "etl:adj_close"
VOLUME, AMOUNT = "price:成交股數", "price:成交金額"
FOREIGN = "institutional_investors_trading_summary:外陸資買賣超股數(不含外資自營商)"
TRUST = "institutional_investors_trading_summary:投信買賣超股數"
DEALER_SELF = "institutional_investors_trading_summary:自營商買賣超股數(自行買賣)"
DEALER_HEDGE = "institutional_investors_trading_summary:自營商買賣超股數(避險)"

B12 = ("global_exposure", "global_exposure_rank")
C12 = ("peer_return_1d", "peer_return_5d", "relative_strength_5d", "peer_volume_shock", "peer_flow_shock",
       "industry_dispersion", "peer_breadth", "lead_lag_signal")
D12 = ("amihud_20d", "illiquidity_rank", "return_volume_corr_20d", "price_volume_divergence", "range_expansion_1d",
       "flow_disagreement", "retail_inst_conflict", "flow_pressure_5d")
BLOCKS = {"12b": B12, "12c": C12, "12d": D12}
TARGET_SUFFIX = "__tgt"          # 12B only: demeaned / ranked over the 50 target stocks (used for scored rows)


def assert_cutoff(*dates):
    for d in dates:
        s = pd.to_datetime(pd.Series(np.asarray(d)))
        if len(s) and s.max() > CUTOFF:
            raise ValueError(f"Data after {CUTOFF.date()} reached the Stage 12 pipeline: {s.max().date()}")


def truncate(frame, column="date"):
    out = frame[pd.to_datetime(frame[column]) <= CUTOFF].reset_index(drop=True)
    assert_cutoff(out[column])
    return out


def pit_rank(values, dates):
    """2*(rank_t(x)/(N_t+1) - 0.5) from that date's non-missing cross-section only."""
    rank = values.groupby(dates).rank(method="average")
    n = values.groupby(dates).transform("count")
    return 2 * (rank / (n + 1) - 0.5)


def _ratio(a, b):
    return (a / b.where(b != 0)).replace([np.inf, -np.inf], np.nan)


def _sorted(market):
    m = market.sort_values(["stock_id", "date"]).reset_index(drop=True)
    if m.duplicated(KEYS).any():
        raise ValueError("Duplicate stock/date keys")
    return m


def _roll(s, stock, window, how):
    return s.groupby(stock, sort=False).transform(lambda x: getattr(x.rolling(window, min_periods=window), how)())


def _lag(frame_values, stock):
    """Same-session values -> next session of the same stock (row t holds session t-1)."""
    return frame_values.groupby(stock, sort=False).shift(1).replace([np.inf, -np.inf], np.nan)


def _log(s):
    return np.log(s.where(s > 0))


# ─────────────────────────────── external US cache ───────────────────────────────

_FETCH_SCRIPT = textwrap.dedent("""
    import sys, pandas as pd, yfinance as yf
    dest, start, end = sys.argv[1:4]
    for ticker in sys.argv[4:]:
        f = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False, threads=False)
        if f is None or f.empty:
            raise SystemExit(f"no data for {ticker}")
        if isinstance(f.columns, pd.MultiIndex):
            f.columns = f.columns.get_level_values(0)
        f.index = pd.to_datetime(f.index).tz_localize(None).normalize()
        f = f[f.index < pd.Timestamp(end)]
        out = f[["Open", "High", "Low", "Close", "Volume"]].rename(columns=str.lower)
        out.index.name = "us_date"
        out.to_csv(f"{dest}/{ticker}.csv")
    open(f"{dest}/version.txt", "w").write(yf.__version__)
""")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_cached(dest, manifest_rows):
    """Hash and cutoff check of every file the manifest lists."""
    for t, row in manifest_rows.iterrows():
        path = Path(dest) / f"{t}.csv"
        if sha256(path) != row.sha256:
            raise ValueError(f"{path} differs from the hash in manifest.csv")
        assert_cutoff(pd.read_csv(path, parse_dates=["us_date"]).us_date)


def download(tickers):
    """{ticker: frame} through an ephemeral `uv run --with yfinance`; nothing is written into the project."""
    with tempfile.TemporaryDirectory() as work, tempfile.TemporaryDirectory() as got:
        script = Path(work) / "fetch_us.py"
        script.write_text(_FETCH_SCRIPT)
        # --no-project: an ephemeral environment; .venv, pyproject.toml and uv.lock are not touched
        subprocess.run(["uv", "run", "--no-project", "--with", "yfinance", "python", str(script), got,
                        EXT_START, EXT_END_EXCLUSIVE, *tickers], check=True, cwd=work)
        version = (Path(got) / "version.txt").read_text().strip()
        frames = {}
        for t in tickers:
            f = truncate(pd.read_csv(Path(got) / f"{t}.csv", parse_dates=["us_date"]), "us_date")
            if f.us_date.duplicated().any() or not (f.close > 0).all() or len(f) < 1500:
                raise ValueError(f"Unexpected download for {t}: {len(f)} rows")
            frames[t] = f
    return frames, version


def fetch_ext_us_cache(dest=EXT, refetch=False):
    """Download the registered tickers that are not cached yet (all of them with refetch).

    Cached files are verified first and left untouched; every file about to be replaced is backed up.
    """
    dest = Path(dest)
    manifest = dest / "manifest.csv"
    kept = pd.read_csv(manifest).set_index("ticker") if manifest.exists() and not refetch else None
    if kept is not None:
        verify_cached(dest, kept)
    wanted = [t for t in EXT_TICKERS if kept is None or t not in kept.index]
    if not wanted:
        print(f"static cache already present and verified: {manifest} (use --refetch to replace, old files are backed up)")
        return pd.read_csv(manifest)
    frames, version = download(wanted)
    dest.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    old = [p for p in [manifest, *(dest / f"{t}.csv" for t in wanted)] if p.exists()]
    if old:
        backup = dest / "backup" / stamp
        backup.mkdir(parents=True)
        for p in old:
            shutil.copy2(p, backup / p.name)
    rows = [] if kept is None else kept.reset_index().to_dict("records")
    for t, f in frames.items():
        f.to_csv(dest / f"{t}.csv", index=False)
        rows.append(dict(ticker=t, rows=len(f), first=str(f.us_date.min().date()), last=str(f.us_date.max().date()),
                         sha256=sha256(dest / f"{t}.csv"), downloaded_utc=stamp, yfinance_version=version))
    pd.DataFrame(rows).to_csv(manifest, index=False)
    return pd.DataFrame(rows)


def load_ext_cache(dest=EXT):
    """Long table (ticker, us_date, close) from the static cache only; hashes and the cutoff are checked."""
    dest = Path(dest)
    manifest = dest / "manifest.csv"
    if not manifest.exists():
        raise FileNotFoundError(f"{manifest} missing: run `stage12_pipeline fetch-ext` once first")
    m = pd.read_csv(manifest).set_index("ticker")
    if set(m.index) != set(EXT_TICKERS):
        raise ValueError("Cache manifest does not list exactly the registered tickers")
    verify_cached(dest, m)
    parts = []
    for t in EXT_TICKERS:
        f = pd.read_csv(dest / f"{t}.csv", parse_dates=["us_date"])
        parts.append(f[["us_date", "close"]].assign(ticker=t))
    return pd.concat(parts, ignore_index=True)[["ticker", "us_date", "close"]]


# ─────────────────────────────── US series assembly ───────────────────────────────

def check_us_alignment(us):
    """Fail if cached ^GSPC stops agreeing with the independently stored SPY on exchange dates."""
    w = us[us.ticker.isin(["^GSPC", "SPY"])].pivot(index="us_date", columns="ticker", values="close").dropna()
    corr = float(np.log(w["^GSPC"]).diff().corr(np.log(w["SPY"]).diff()))
    if not corr > 0.99:
        raise ValueError(f"Cached ^GSPC dates do not match SPY (corr {corr:.4f}); investigate before use")
    return corr


def us_series(sector, ext):
    """All US closes with exchange dates, cut at CUTOFF. SPY is kept only as the session calendar."""
    local = sector[sector.ticker.isin([*US_LOCAL, "SPY"])][["ticker", "us_date", "close"]]
    us = pd.concat([local, ext], ignore_index=True)
    us = truncate(us.assign(us_date=pd.to_datetime(us.us_date)), "us_date")
    if us.duplicated(["ticker", "us_date"]).any():
        raise ValueError("Duplicate US ticker/date rows")
    return us


def shock_matrix(us, tw_days):
    """z_t per TW session t: sum of one-session log changes over US sessions in [prev_TW(t), t-1].

    A session's change needs its own close and the previous US session's close; if either is unobservable the
    affected dimension is NaN for that t. No US session in the window -> z = 0 and us_closed = 1.
    """
    tw = pd.DatetimeIndex(sorted(pd.unique(pd.DatetimeIndex(tw_days))))
    calendar = pd.DatetimeIndex(sorted(us.us_date[us.ticker.eq("SPY")].unique()))
    wide = us.pivot(index="us_date", columns="ticker", values="close").reindex(calendar)
    ret = np.log(wide[list(Z_DIMS)].where(wide[list(Z_DIMS)] > 0)).diff()
    values = ret.to_numpy(float)
    z = np.full((len(tw), len(Z_DIMS)), np.nan)
    closed = np.zeros(len(tw), int)
    last_used = np.full(len(tw), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    for k in range(1, len(tw)):
        prev, t = tw[k - 1], tw[k]
        lo = calendar.searchsorted(prev, "left")
        hi = calendar.searchsorted(t, "left")                    # strictly before t
        if hi > lo:
            if calendar[hi - 1] >= t:
                raise ValueError(f"US session {calendar[hi - 1].date()} used for TW date {t.date()}")
            z[k] = values[lo:hi].sum(axis=0)                     # NaN propagates
            last_used[k] = calendar[hi - 1].to_datetime64()
        elif len(calendar) and calendar[0] < prev and calendar[-1] >= t:
            z[k], closed[k] = 0.0, 1
    out = pd.DataFrame(z, index=tw, columns=list(Z_DIMS))
    out["us_closed"], out["last_us_date"] = closed, last_used
    out.index.name = "date"
    return out


# ─────────────────────────────── 12B ───────────────────────────────

def intraday_demeaned(market):
    """(dates x stocks) matrix of that session's intraday return minus its cross-sectional mean."""
    r = (market[CLOSE] - market[OPEN]) / market[OPEN]
    w = market[KEYS].assign(r=r.replace([np.inf, -np.inf], np.nan)).pivot(index="date", columns="stock_id", values="r")
    return w.sub(w.mean(axis=1), axis=0).sort_index()


def ridge_exposure(z_window, y_window, z_now, lam=LAM):
    """beta' z~_now for every column of y_window: sklearn Ridge(alpha = lam*n) on window-standardised shocks."""
    mu, sd = z_window.mean(axis=0), z_window.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    model = Ridge(alpha=lam * len(z_window)).fit((z_window - mu) / sd, y_window)
    return np.atleast_1d(model.predict(((z_now - mu) / sd)[None, :])[0] - model.intercept_)


def raw_exposure(market, shocks, dates=None):
    """f_{i,t} for every stock row; beta uses the WINDOW sessions before t (>= MIN_OBS valid ones)."""
    y = intraday_demeaned(market)
    days = y.index
    z = shocks.reindex(days)[list(Z_DIMS)].to_numpy(float)
    Y = y.to_numpy(float)
    z_ok = np.isfinite(z).all(axis=1)
    wanted = range(len(days)) if dates is None else np.flatnonzero(days.isin(pd.DatetimeIndex(dates)))
    f = np.full(Y.shape, np.nan)
    for k in wanted:
        if not z_ok[k]:
            continue
        rows = np.arange(max(0, k - WINDOW), k)                  # sessions s <= t-1
        rows = rows[z_ok[rows]]
        if len(rows) < MIN_OBS:
            continue
        valid = np.isfinite(Y[rows])
        groups = {}
        for i in range(Y.shape[1]):                              # stocks sharing a missing-pattern are fitted together
            groups.setdefault(valid[:, i].tobytes(), []).append(i)
        for cols in groups.values():
            use = rows[valid[:, cols[0]]]
            if len(use) >= MIN_OBS:
                f[k, cols] = ridge_exposure(z[use], Y[np.ix_(use, cols)], z[k])
    wide = pd.DataFrame(f, index=days, columns=y.columns)
    long = wide.stack(future_stack=True).rename("f").reset_index()
    long = long.merge(market[KEYS], on=KEYS, validate="one_to_one")
    return long if dates is None else long[long.date.isin(pd.DatetimeIndex(dates))]


def demeaned_exposure(raw, targets):
    """global_exposure / _rank over all stocks (training rows) and, suffixed, over the target stocks (scored rows)."""
    out = raw[KEYS].copy()
    out["global_exposure"] = raw.f - raw.groupby("date").f.transform("mean")
    out["global_exposure_rank"] = pit_rank(out.global_exposure, out.date)
    t = raw[raw.stock_id.isin(set(map(str, targets)))]
    tgt = t[KEYS].copy()
    tgt["global_exposure" + TARGET_SUFFIX] = t.f - t.groupby("date").f.transform("mean")
    tgt["global_exposure_rank" + TARGET_SUFFIX] = pit_rank(tgt["global_exposure" + TARGET_SUFFIX], tgt.date)
    return out.merge(tgt, on=KEYS, how="left", validate="one_to_one")


def build_12b_global_exposure(market, sector, ext, targets, dates=None):
    market = _sorted(market)
    assert_cutoff(market.date)
    us = us_series(sector, ext)
    check_us_alignment(us)
    shocks = shock_matrix(us, market.date.unique())
    out = demeaned_exposure(raw_exposure(market, shocks, dates), targets)
    return out.sort_values(["date", "stock_id"]).reset_index(drop=True)


# ─────────────────────────────── 12C ───────────────────────────────

def peer_inputs(market):
    """Per-stock values of session t-1 (row t) used to build peer aggregates."""
    m = _sorted(market)
    sid = m.stock_id
    c_prev = m.groupby("stock_id", sort=False)[CLOSE].shift(1)
    logret = _log(m[CLOSE]) - _log(c_prev)
    s = pd.DataFrame(index=m.index)
    s["ret_id"] = m[CLOSE] / m[OPEN] - 1
    s["ret_5d"] = _roll(logret, sid, 5, "sum")
    s["rel_vol"] = _ratio(m[VOLUME], _roll(m[VOLUME], sid, 20, "mean"))
    s["flow"] = _ratio(m[FOREIGN] + m[TRUST], m[VOLUME])
    s["amount_20d"] = _roll(m[AMOUNT], sid, 20, "mean")
    return pd.concat([m[KEYS], _lag(s, sid)], axis=1)


def _mean(x):
    x = x[np.isfinite(x)]
    return x.mean() if len(x) else np.nan


def build_12c_graphlite(market, industry):
    """Peer block: same industry excluding self; a stock with no peer uses all other stocks (peer_is_market=1)."""
    assert_cutoff(market.date)
    x = peer_inputs(market)
    ind = industry.assign(stock_id=industry.stock_id.astype(str)).set_index("stock_id").industry
    missing = sorted(set(x.stock_id) - set(ind.index))
    if missing:
        raise ValueError(f"No industry for: {missing}")
    rows = []
    for date, g in x.groupby("date", sort=True):
        ids = g.stock_id.to_numpy()
        codes = ind.reindex(ids).to_numpy()
        v = {c: g[c].to_numpy(float) for c in ("ret_id", "ret_5d", "rel_vol", "flow", "amount_20d")}
        for i, stock in enumerate(ids):
            peers = np.flatnonzero((codes == codes[i]) & (ids != stock))
            fallback = len(peers) == 0
            if fallback:
                peers = np.flatnonzero(ids != stock)
            ret = v["ret_id"][peers]
            ret_ok = ret[np.isfinite(ret)]
            ranked = peers[np.isfinite(v["amount_20d"][peers])]
            top = ranked[np.argsort(-v["amount_20d"][ranked], kind="stable")][:3]
            five = _mean(v["ret_5d"][peers])
            rows.append((stock, date, _mean(ret), five, v["ret_5d"][i] - five, _mean(v["rel_vol"][peers]),
                         _mean(v["flow"][peers]), ret_ok.std() if len(ret_ok) >= 2 else np.nan,
                         (ret_ok > 0).mean() - .5 if len(ret_ok) else np.nan,
                         _mean(v["ret_id"][top]) - v["ret_id"][i], int(fallback)))
    out = pd.DataFrame(rows, columns=["stock_id", "date", *C12, "peer_is_market"])
    return out.sort_values(["date", "stock_id"]).reset_index(drop=True)


# ─────────────────────────────── 12D ───────────────────────────────

def build_12d_microstructure(market, margin):
    """Liquidity / price-volume / flow-disagreement block, all from session t-1 (and its trailing windows)."""
    assert_cutoff(market.date, margin.date)
    m = _sorted(market)
    mg = margin[KEYS + ["MarginPurchaseTodayBalance", "MarginPurchaseYesterdayBalance"]]
    m = m.merge(mg, on=KEYS, how="left", validate="one_to_one")
    sid = m.stock_id
    c_prev = m.groupby("stock_id", sort=False)[CLOSE].shift(1)
    logret = _log(m[CLOSE]) - _log(c_prev)
    logvol = _log(m[VOLUME])
    s = pd.DataFrame(index=m.index)
    s["amihud_20d"] = _roll(_ratio(logret.abs(), m[AMOUNT]), sid, 20, "mean")
    corr = pd.Series(np.nan, index=m.index)
    for _, ix in m.groupby("stock_id", sort=False).groups.items():
        corr.loc[ix] = logret.loc[ix].rolling(20, min_periods=20).corr(logvol.loc[ix]).to_numpy()
    s["return_volume_corr_20d"] = corr.where(corr.abs() <= 1 + 1e-9)
    s["sum5"] = _roll(logret, sid, 5, "sum")
    s["vol_trend"] = _log(_ratio(_roll(m[VOLUME], sid, 5, "mean"), _roll(m[VOLUME], sid, 20, "mean")))
    spread = _ratio(m[HIGH] - m[LOW], m[CLOSE])
    s["range_expansion_1d"] = _ratio(spread, _roll(spread, sid, 20, "mean"))
    dealer = m[DEALER_SELF] + m[DEALER_HEDGE]
    signs = np.sign(m[FOREIGN]) + np.sign(m[TRUST]) + np.sign(dealer)        # NaN if any is missing
    s["flow_disagreement"] = 1 - signs.abs() / 3
    change = m.MarginPurchaseTodayBalance - m.MarginPurchaseYesterdayBalance
    inst = m[FOREIGN] + m[TRUST]
    s["retail_inst_conflict"] = (np.sign(change) != np.sign(inst)).astype(float).where(change.notna() & inst.notna())
    s["pressure"] = _ratio(_roll(inst + dealer, sid, 5, "sum"), _roll(m[VOLUME], sid, 5, "sum"))
    x = pd.concat([m[KEYS], _lag(s, sid)], axis=1)
    x["illiquidity_rank"] = pit_rank(x.amihud_20d, x.date)
    x["price_volume_divergence"] = pit_rank(x.sum5, x.date) - pit_rank(x.vol_trend, x.date)
    x["flow_pressure_5d"] = pit_rank(x.pressure, x.date)
    return x[KEYS + list(D12)].sort_values(["date", "stock_id"]).reset_index(drop=True)


# ─────────────────────────────── inputs and dispatch ───────────────────────────────

def load_raw(need_ext=False, ext_dir=EXT):
    """Every Stage 12 input, parsed and immediately cut at CUTOFF."""
    from members.jianxuan.stage7.live_period import load_inputs
    market, _, targets = load_inputs(ROOT / "data", ROOT / "data_new")     # global file: not a Stage 12 input
    margin = pd.read_csv(ROOT / "data_finmind/margin.csv", dtype={"stock_id": str}, parse_dates=["date"])
    sector = pd.read_csv(ROOT / "data/processed/us_sector_daily.csv", parse_dates=["us_date"])
    industry = pd.read_csv(ROOT / "data/processed/tw_stock_industry.csv", dtype={"stock_id": str}, encoding="utf-8-sig")
    return dict(market=truncate(market), margin=truncate(margin), sector=truncate(sector, "us_date"),
                industry=industry, targets=[str(t) for t in targets],
                ext=load_ext_cache(ext_dir) if need_ext else None)


def build_block(block, raw, dates=None):
    if block == "12b":
        return build_12b_global_exposure(raw["market"], raw["sector"], raw["ext"], raw["targets"], dates)
    if block == "12c":
        out = build_12c_graphlite(raw["market"], raw["industry"])
    elif block == "12d":
        out = build_12d_microstructure(raw["market"], raw["margin"])
    else:
        raise ValueError(block)
    return out if dates is None else out[out.date.isin(pd.DatetimeIndex(dates))].reset_index(drop=True)


def scored_view(block, table):
    """Feature values for scored (target-stock) rows: 12B swaps in the 50-stock demeaned/ranked columns."""
    cols = list(BLOCKS[block])
    out = table[KEYS + cols].copy()
    if block == "12b":
        for c in cols:
            out[c] = table[c + TARGET_SUFFIX]
    return out


# ─────────────────────────── point-in-time perturbation ───────────────────────────

def perturb(raw, day, part):
    """Scale (x1.37 + 0.11) every numeric raw input dated `day`; part = 'market' or 'external'."""
    out = dict(raw)

    def bump(frame, date_column, skip):
        f = frame.copy()
        cols = [c for c in f.columns if c not in skip and pd.api.types.is_numeric_dtype(f[c])]
        f[cols] = f[cols].astype(float)
        mask = f[date_column].eq(day)
        f.loc[mask, cols] = f.loc[mask, cols] * 1.37 + 0.11
        return f

    if part == "market":
        out["market"] = bump(raw["market"], "date", set(KEYS))
        out["margin"] = bump(raw["margin"], "date", set(KEYS))
    else:
        # US data are perturbed by exchange date
        out["sector"] = bump(raw["sector"], "us_date", {"ticker", "us_date"})
        if raw.get("ext") is not None:
            out["ext"] = bump(raw["ext"], "us_date", {"ticker", "us_date"})
    return out


def pit_audit(block, raw, days):
    """Features on T must not move; features on the next session must. Returns one row per (date, part, feature)."""
    calendar = pd.DatetimeIndex(sorted(raw["market"].date.unique()))
    rows = []
    for d in pd.DatetimeIndex(days):
        nxt = calendar[calendar > d][0]
        probe = [d, nxt]
        base = build_block(block, raw, probe).set_index(KEYS).sort_index()
        parts = ("market", "external") if block == "12b" else ("market",)
        for part in parts:
            moved = build_block(block, perturb(raw, d, part), probe).set_index(KEYS).sort_index().reindex(base.index)
            for c in BLOCKS[block]:
                a, b = base[c].to_numpy(float), moved[c].to_numpy(float)
                same = np.isclose(a, b, rtol=0, atol=1e-12, equal_nan=True)
                on = base.index.get_level_values("date")
                rows.append(dict(block=block, part=part, test_date=d.date(), next_date=nxt.date(), feature=c,
                                 finite_on_T=int(np.isfinite(a[on == d]).sum()),
                                 changed_on_T=int((~same[on == d]).sum()), changed_on_next=int((~same[on == nxt]).sum())))
    return pd.DataFrame(rows)


def pit_verdict(audit):
    leak = audit[audit.changed_on_T > 0]
    if len(leak):
        raise ValueError("Features move when same-day inputs are perturbed:\n" + leak.to_string(index=False))
    reached = audit.groupby(["block", "part", "test_date"]).changed_on_next.sum()
    if (reached == 0).any():
        raise ValueError(f"Perturbation did not reach the next session (vacuous audit):\n{reached[reached == 0]}")
    return reached
