"""Stage 12 unit tests: timing / no-leakage, identities, cutoff. Synthetic data except the marked real-input checks.

    .venv/bin/python -m pytest members/jianxuan/shadow/stage12/test_stage12.py
"""
import numpy as np
import pandas as pd
import pytest

from members.jianxuan.shadow.stage12 import eval_core as core
from members.jianxuan.shadow.stage12 import features_s12 as fs
from members.jianxuan.shadow.stage12 import stage12_pipeline as pipe
from shared.data_loader import KEYS
from shared.splits import E1_SEEDS

STOCKS = [f"{i:04d}" for i in range(1, 9)]
INDUSTRY = pd.DataFrame(dict(stock_id=STOCKS, industry=["a", "a", "a", "a", "a", "b", "b", "solo"]))


def tw_days(n=200):
    days = pd.bdate_range("2023-01-02", periods=n + 10)
    return days.delete([40, 41, 42, 100])[:n]                   # Taiwan holidays on which the US traded


def make_market(n=200, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for s in STOCKS:
        days = tw_days(n)
        close = 100 * np.exp(np.cumsum(rng.normal(0, .02, n)))
        opn = close * np.exp(rng.normal(0, .01, n))
        f = pd.DataFrame(dict(stock_id=s, date=days))
        f[fs.OPEN], f[fs.CLOSE] = opn, close
        f[fs.HIGH], f[fs.LOW] = np.maximum(opn, close) * 1.01, np.minimum(opn, close) * .99
        f[fs.VOLUME] = rng.integers(1_000, 100_000, n).astype(float)
        f[fs.AMOUNT] = f[fs.VOLUME] * close
        for c in (fs.FOREIGN, fs.TRUST, fs.DEALER_SELF, fs.DEALER_HEDGE):
            f[c] = rng.integers(-500, 500, n).astype(float)
        parts.append(f)
    return pd.concat(parts, ignore_index=True)


def make_margin(market, seed=1):
    rng = np.random.default_rng(seed)
    f = market[KEYS].copy()
    f["MarginPurchaseYesterdayBalance"] = 1000.0
    f["MarginPurchaseTodayBalance"] = 1000.0 + rng.integers(-50, 50, len(f))
    return f


def make_us(n=200, seed=2):
    """US calendar = all business days (the US trades on the synthetic Taiwan holidays)."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2022-12-01", tw_days(n)[-1])
    level = {t: pd.Series(100 * np.exp(np.cumsum(rng.normal(0, .01, len(cal)))), index=cal)
             for t in [*fs.Z_DIMS]}
    level["SPY"] = level["^GSPC"] / 10
    long = lambda names: pd.concat([pd.DataFrame(dict(ticker=t, us_date=cal, close=level[t].values)) for t in names],
                                   ignore_index=True)
    return long([*fs.US_LOCAL, "SPY"]), long(fs.EXT_TICKERS), cal, level


def make_raw(n=200):
    market = make_market(n)
    sector, ext, _, _ = make_us(n)
    return dict(market=market, sector=sector, ext=ext, margin=make_margin(market), industry=INDUSTRY,
                targets=STOCKS[:5])


@pytest.fixture(autouse=True)
def small_window(monkeypatch):
    monkeypatch.setattr(fs, "WINDOW", 60)
    monkeypatch.setattr(fs, "MIN_OBS", 30)


# ─── 12B ───

def test_shock_dimensions_come_from_registered_sources_once():
    assert len(fs.Z_DIMS) == len(set(fs.Z_DIMS)) == 10
    assert set(fs.Z_DIMS) == set(fs.US_LOCAL) | set(fs.EXT_TICKERS) and not set(fs.US_LOCAL) & set(fs.EXT_TICKERS)


def test_shocks_use_only_us_sessions_before_t_and_cover_tw_holidays():
    sector, ext, cal, level = make_us()
    days = tw_days()
    z = fs.shock_matrix(fs.us_series(sector, ext), days)
    assert (z.last_us_date.dropna() < z.index[z.last_us_date.notna()]).all()
    k = 40                                                      # first TW session after the 3-day holiday
    window = cal[(cal >= days[k - 1]) & (cal < days[k])]
    assert len(window) == 4
    for dim in ("^SOX", "^IXIC", "^VIX", "TSM"):                # US sessions on TW holidays are accumulated
        want = np.log(level[dim]).diff().reindex(window).sum()
        assert z.loc[days[k], dim] == pytest.approx(want, abs=1e-12)
    assert np.isfinite(z.loc[days[1]:, list(fs.Z_DIMS)].to_numpy(float)).all()


def test_missing_us_close_stays_missing():
    sector, ext, _, _ = make_us()
    t, prev = tw_days()[20], tw_days()[19]
    z = fs.shock_matrix(fs.us_series(sector, ext[~(ext.ticker.eq("^IXIC") & ext.us_date.eq(prev))]), tw_days())
    assert np.isnan(z.loc[t, "^IXIC"]) and np.isfinite(z.loc[t, "^GSPC"])


def test_us_closed_gives_zero_shock():
    sector, ext, _, _ = make_us()
    t, prev = tw_days()[20], tw_days()[19]
    us = fs.us_series(sector, ext)
    z = fs.shock_matrix(us[us.us_date != prev], tw_days())      # no US session in [prev_TW(t), t-1]
    assert z.loc[t, "us_closed"] == 1 and (z.loc[t, list(fs.Z_DIMS)] == 0).all()


def test_ridge_is_sample_size_normalised():
    rng = np.random.default_rng(3)
    z, y, now = rng.normal(size=(250, 10)), rng.normal(size=(250, 3)), rng.normal(size=10)
    zs = (z - z.mean(0)) / z.std(0)
    beta = np.linalg.solve(zs.T @ zs / 250 + fs.LAM * np.eye(10), zs.T @ (y - y.mean(0)) / 250)
    want = ((now - z.mean(0)) / z.std(0)) @ beta
    assert np.allclose(fs.ridge_exposure(z, y, now), want, atol=1e-12)
    one = rng.normal(size=(250, 1))
    one = (one - one.mean()) / one.std()
    got = fs.ridge_exposure(one, one, np.array([1.0]))
    assert got[0] == pytest.approx(1 / (1 + fs.LAM), abs=1e-12)  # shrinkage factor 1/(1+lambda), independent of n


def test_12b_demeaned_in_both_universes_and_blind_to_day_t():
    raw = make_raw()
    f = fs.build_block("12b", raw)
    assert f.global_exposure.notna().sum() > 500
    assert f.groupby("date").global_exposure.mean().abs().max() < 1e-12
    tgt = f[f.stock_id.isin(raw["targets"])]
    assert tgt.groupby("date")["global_exposure__tgt"].mean().abs().max() < 1e-12
    view = fs.scored_view("12b", tgt)
    assert np.allclose(view.global_exposure, tgt["global_exposure__tgt"], equal_nan=True)
    assert not np.allclose(view.global_exposure.dropna(), tgt.global_exposure.dropna())
    assert not any(c in f.columns for c in fs.Z_DIMS)            # the shocks themselves never reach the model
    audit = fs.pit_audit("12b", raw, [tw_days()[150]])
    fs.pit_verdict(audit)
    assert set(audit.part) == {"market", "external"} and (audit.changed_on_T == 0).all()
    assert (audit.groupby("part").changed_on_next.sum() > 0).all()


def test_12b_ignores_day_t_and_later_returns():
    raw = make_raw()
    t = tw_days()[150]
    base = fs.build_block("12b", raw, [t])
    market = raw["market"].copy()
    market.loc[market.date >= t, fs.CLOSE] *= 1 + np.linspace(.1, .9, int((market.date >= t).sum()))
    after = fs.build_block("12b", raw | dict(market=market), [t])
    assert np.allclose(base.global_exposure, after.global_exposure, atol=1e-12)


# ─── 12C ───

def test_12c_excludes_self_and_uses_t_minus_1():
    market = make_market()
    f = fs.build_12c_graphlite(market, INDUSTRY).set_index(["date", "stock_id"])
    days = tw_days()
    t, prev = days[60], days[59]
    r = market[market.date == prev].set_index("stock_id")
    r = r[fs.CLOSE] / r[fs.OPEN] - 1
    peers = ["0002", "0003", "0004", "0005"]
    row = f.loc[(t, "0001")]
    assert row.peer_return_1d == pytest.approx(r[peers].mean(), abs=1e-12)
    assert row.industry_dispersion == pytest.approx(r[peers].std(ddof=0), abs=1e-12)
    assert row.peer_breadth == pytest.approx((r[peers] > 0).mean() - .5, abs=1e-12)
    amount = market[(market.date >= days[40]) & (market.date <= prev)].groupby("stock_id")[fs.AMOUNT].mean()
    top = amount[peers].nlargest(3).index
    assert row.lead_lag_signal == pytest.approx(r[top].mean() - r["0001"], abs=1e-12)
    assert row.peer_is_market == 0
    solo = f.loc[(t, "0008")]
    assert solo.peer_is_market == 1 and solo.peer_return_1d == pytest.approx(r.drop("0008").mean(), abs=1e-12)
    two = f.loc[(t, "0006")]                                     # one peer: dispersion undefined
    assert two.peer_is_market == 0 and np.isnan(two.industry_dispersion)
    assert "peer_is_market" not in fs.C12 and len(fs.C12) == 8


def test_12c_own_history_never_enters_peer_columns():
    market = make_market()
    base = fs.build_12c_graphlite(market, INDUSTRY).set_index(["date", "stock_id"])
    moved = market.copy()
    own = moved.stock_id == "0001"
    for c in (fs.CLOSE, fs.VOLUME, fs.AMOUNT, fs.FOREIGN):
        moved.loc[own, c] = moved.loc[own, c] * np.linspace(1.1, 3.0, own.sum())
    after = fs.build_12c_graphlite(moved, INDUSTRY).set_index(["date", "stock_id"])
    cols = ["peer_return_1d", "peer_return_5d", "peer_volume_shock", "peer_flow_shock", "industry_dispersion",
            "peer_breadth"]
    mine = base.index.get_level_values("stock_id") == "0001"
    assert np.allclose(base.loc[mine, cols], after.loc[mine, cols], atol=1e-12, equal_nan=True)
    assert not np.allclose(base.loc[~mine, cols], after.loc[~mine, cols], equal_nan=True)


@pytest.mark.parametrize("block", ["12c", "12d"])
def test_pit_perturbation_and_future_blindness(block):
    raw = make_raw()
    t = tw_days()[150]
    fs.pit_verdict(fs.pit_audit(block, raw, [t]))
    cols = list(fs.BLOCKS[block])
    full = fs.build_block(block, raw)
    market, margin = raw["market"].copy(), raw["margin"].copy()
    for frame in (market, margin):
        later = frame.date >= t
        numeric = [c for c in frame.columns if c not in KEYS]
        frame[numeric] = frame[numeric].astype(float)
        frame.loc[later, numeric] = frame.loc[later, numeric] * 3 + 7
    moved = fs.build_block(block, raw | dict(market=market, margin=margin))
    keep = full.date <= t
    assert np.allclose(full.loc[keep, cols], moved.loc[moved.date <= t, cols], atol=1e-12, equal_nan=True)


def test_pit_verdict_catches_same_day_use():
    bad = pd.DataFrame([dict(block="x", part="market", test_date=1, feature="f", changed_on_T=1, changed_on_next=1)])
    with pytest.raises(ValueError):
        fs.pit_verdict(bad)
    with pytest.raises(ValueError):
        fs.pit_verdict(bad.assign(changed_on_T=0, changed_on_next=0))


# ─── 12D ───

def test_12d_hand_values_and_registered_columns():
    market = make_market()
    margin = make_margin(market)
    f = fs.build_12d_microstructure(market, margin).set_index(["date", "stock_id"])
    assert list(f.columns) == list(fs.D12) and len(fs.D12) == 8
    days, k = tw_days(), 80
    one = market[market.stock_id == "0002"].set_index("date")
    lr = np.log(one[fs.CLOSE]).diff()
    window = days[k - 20:k]                                      # t-20 .. t-1
    row = f.loc[(days[k], "0002")]
    assert row.amihud_20d == pytest.approx((lr.abs() / one[fs.AMOUNT]).reindex(window).mean(), rel=1e-12)
    assert row.return_volume_corr_20d == pytest.approx(lr.reindex(window).corr(np.log(one[fs.VOLUME]).reindex(window)),
                                                       abs=1e-10)
    spread = (one[fs.HIGH] - one[fs.LOW]) / one[fs.CLOSE]
    assert row.range_expansion_1d == pytest.approx(spread[days[k - 1]] / spread.reindex(window).mean(), rel=1e-12)
    last = one.loc[days[k - 1]]
    signs = np.sign(last[fs.FOREIGN]) + np.sign(last[fs.TRUST]) + np.sign(last[fs.DEALER_SELF] + last[fs.DEALER_HEDGE])
    assert row.flow_disagreement == pytest.approx(1 - abs(signs) / 3)
    mg = margin[margin.stock_id == "0002"].set_index("date").loc[days[k - 1]]
    change = mg.MarginPurchaseTodayBalance - mg.MarginPurchaseYesterdayBalance
    assert row.retail_inst_conflict == float(np.sign(change) != np.sign(last[fs.FOREIGN] + last[fs.TRUST]))


# ─── identities and statistics ───

def make_eval(seed=5):
    rng = np.random.default_rng(seed)
    data = {}
    for year in core.YEARS:
        days = pd.bdate_range(f"{year}-01-02", periods=60)
        frame = pd.DataFrame([(d, s) for d in days for s in STOCKS], columns=["date", "stock_id"])
        frame["r"] = rng.normal(0, .02, len(frame))
        frame["rank_atr"] = rng.random(len(frame))
        frame["bear"] = np.repeat(rng.integers(0, 2, 60), len(STOCKS)).astype(float)
        rf = pd.DataFrame(rng.normal(0, 1, (len(frame), 5)), columns=core.SEED_COLS)
        cand = rf + pd.DataFrame(rng.normal(0, .5, (len(frame), 5)), columns=core.SEED_COLS)
        data[year] = (frame, cand, rf)
    return data


def test_decomposition_matches_official_score():
    frame, cand, _ = make_eval()[2023]
    mean, d = core.deploy_first(cand)
    s = core.decompose(frame.date, d, frame.r)
    p = pd.Series(d).groupby(frame.date).mean()
    m = frame.r.groupby(frame.date).mean()
    alpha = frame.r - frame.date.map(m)
    formula = p * m + pd.Series(d * alpha).groupby(frame.date).mean()
    direct = pd.Series(d * frame.r).groupby(frame.date).mean()
    assert (formula - direct).abs().max() < 1e-12 and (s.S - direct).abs().max() < 1e-12
    assert core.official_score(frame.date, d, frame.r) == pytest.approx((d * frame.r).mean(), abs=1e-12)


def test_deploy_first_averages_scores_before_the_decision():
    wide = pd.DataFrame([[5.0, -1, -1, -1, -1]], columns=core.SEED_COLS)
    assert core.deploy_first(wide)[1][0] == 1                    # a seed-majority vote would say -1


def test_evaluate_identical_candidate_is_zero_and_outputs_both_series():
    data = {y: (f, rf, rf) for y, (f, _, rf) in make_eval().items()}
    res = core.evaluate(data, 200, 152, .0024)
    assert res["facts"]["D_mean"] == 0 and res["facts"]["selection_diff"] == 0
    assert set(res["ci"].series) == {"official", "selection"}
    assert set(res["ci"].method) == {"moving_L10", "moving_L5", "moving_L20", "stationary_L10", "hac_nw_lag10"}
    assert np.allclose(res["ci"].bonf_level, 1 - .05 / 3)
    real = core.evaluate(make_eval(), 200, 152, .0024)
    d = real["daily"]
    assert np.allclose(d.D, d.market_diff + d.selection_diff, atol=1e-12)
    ci = real["ci"]
    assert (ci.lo_bonf <= ci.lo95 + 1e-15).all()


def facts(**kw):
    base = dict(D_mean=1e-4, lo95=1e-5, hi95=2e-4, lo_bonf=1e-6, selection_diff=5e-5, selection_lo95=1e-6,
                gain_all=1.0, gain_bear1=.4, gain_bear0=.6, D_sum_without_top1pct=.01,
                **{f"D_{y}": 1e-4 for y in core.YEARS}, **{f"D_seed{s}": 1e-4 for s in E1_SEEDS})
    return base | kw


def test_judge_gates_and_codes():
    assert core.judge(facts(), facts(), True)["status"] == "PROMOTE"
    assert core.judge(facts(), None, True)["status"] == "incomplete_original_not_run"
    assert core.judge(facts(selection_diff=-1e-5), facts(), True)["codes"] == "E1"
    assert core.judge(facts(D_2024=-1e-4, D_2025=-1e-4), facts(), True)["codes"] == "E2"
    assert core.judge(facts(D_seed64=-1e-6), facts(), True)["codes"] == "E5"
    assert core.judge(facts(D_sum_without_top1pct=-.01), facts(), True)["codes"] == "E6"
    assert core.judge(facts(lo95=-1e-5, lo_bonf=-1e-5), facts(), False)["codes"] == "E4"
    negative = facts(D_mean=-1e-5, lo95=-1e-4, hi95=5e-5, lo_bonf=-2e-4, selection_diff=-1e-6,
                     D_sum_without_top1pct=.01, **{f"D_{y}": -1e-5 for y in core.YEARS},
                     **{f"D_seed{s}": -1e-5 for s in E1_SEEDS})
    verdict = core.judge(negative, facts(), True)
    assert verdict["status"] == "not_promoted" and verdict["all_years_non_positive"]


def test_screen_detects_incremental_signal_and_rejects_other_windows():
    rng = np.random.default_rng(7)
    days = pd.bdate_range("2021-01-04", "2022-12-23")
    p = pd.DataFrame([(d, s) for d in days for s in [f"{i:02d}" for i in range(30)]], columns=["date", "stock_id"])
    p["rf_mean"] = rng.normal(0, .001, len(p))
    new = rng.normal(0, 1, len(p))
    p["r"] = .5 * p.rf_mean + .004 * new + rng.normal(0, .02, len(p))
    feats = p[KEYS].assign(good=new, noise=rng.normal(0, 1, len(p)), copy_of_rf=p.rf_mean)
    out, daily = core.incremental_ic(p, feats, ["good", "noise", "copy_of_rf"])
    out = out.set_index("feature")
    assert out.loc["good", "passes"] and out.loc["good", "positive_years"] == 2 and out.loc["good", "nw_t"] > 5
    assert abs(out.loc["noise", "nw_t"]) < 3 and len(daily) == len(days)
    b, e = core.align_slope(p)
    assert b > 0 and abs(np.sum((p.rf_mean - p.groupby("date").rf_mean.transform("mean")) * e)) < 1e-10
    assert core.align_slope(p.assign(r=-p.r))[0] == 0
    with pytest.raises(ValueError):
        core.incremental_ic(p.assign(date=p.date + pd.DateOffset(years=1)), feats, ["good"])


# ─── cutoff, hash, environment ───

def test_cutoff_is_enforced():
    f = pd.DataFrame(dict(date=pd.to_datetime(["2025-12-31", "2026-01-02", "2026-05-29"])))
    assert fs.truncate(f).date.max() == fs.CUTOFF
    with pytest.raises(ValueError):
        fs.assert_cutoff(f.date)
    market = make_market()
    late = market.assign(date=market.date + pd.DateOffset(years=3))
    for call in (lambda: fs.build_12c_graphlite(late, INDUSTRY),
                 lambda: fs.build_12d_microstructure(late, make_margin(late))):
        with pytest.raises(ValueError):
            call()


def write_cache(dest, tickers, dates):
    rows = []
    for t in tickers:
        pd.DataFrame(dict(us_date=dates, close=[1.0] * len(dates))).to_csv(dest / f"{t}.csv", index=False)
        rows.append(dict(ticker=t, sha256=fs.sha256(dest / f"{t}.csv")))
    pd.DataFrame(rows).to_csv(dest / "manifest.csv", index=False)


def test_ext_cache_rejects_2026_rows_and_edits(tmp_path):
    write_cache(tmp_path, fs.EXT_TICKERS, ["2025-12-31", "2026-01-02"])
    with pytest.raises(ValueError, match="after 2025-12-31"):
        fs.load_ext_cache(tmp_path)
    (tmp_path / "TSM.csv").write_text("us_date,close\n2025-12-31,9\n")
    with pytest.raises(ValueError, match="hash"):
        fs.load_ext_cache(tmp_path)


def test_fetch_adds_only_missing_tickers_and_backs_up_manifest(tmp_path, monkeypatch):
    write_cache(tmp_path, fs.STOCK_TICKERS, ["2025-12-31"])
    before = {t: fs.sha256(tmp_path / f"{t}.csv") for t in fs.STOCK_TICKERS}
    old_manifest = (tmp_path / "manifest.csv").read_bytes()
    asked = []

    def fake(tickers):
        asked.extend(tickers)
        return {t: pd.DataFrame(dict(us_date=pd.to_datetime(["2025-12-31"]), close=[2.0])) for t in tickers}, "x"

    monkeypatch.setattr(fs, "download", fake)
    m = fs.fetch_ext_us_cache(tmp_path)
    assert asked == list(fs.INDEX_TICKERS) and set(m.ticker) == set(fs.EXT_TICKERS)
    assert {t: fs.sha256(tmp_path / f"{t}.csv") for t in fs.STOCK_TICKERS} == before
    assert [p.read_bytes() for p in tmp_path.glob("backup/*/manifest.csv")] == [old_manifest]
    fs.load_ext_cache(tmp_path)
    asked.clear()
    fs.fetch_ext_us_cache(tmp_path)
    assert not asked


def test_real_inputs_are_cut_and_cached_index_dates_match_spy():
    if not (fs.ROOT / "data/processed/us_sector_daily.csv").exists() or not (fs.EXT / "manifest.csv").exists():
        pytest.skip("local data absent")
    raw = fs.load_raw(need_ext=True)
    for key, col in (("market", "date"), ("margin", "date"), ("sector", "us_date"), ("ext", "us_date")):
        assert raw[key][col].max() <= fs.CUTOFF
    assert fs.check_us_alignment(fs.us_series(raw["sector"], raw["ext"])) > .99


def test_prereg_hash_and_blas_guard():
    core.check_prereg()
    with pytest.raises(SystemExit):
        pipe.blas_check(env={v: None for v in pipe.BLAS_VARS})
    pipe.blas_check(env={v: "1" for v in pipe.BLAS_VARS})
    pipe.blas_check(allow=True, env={v: None for v in pipe.BLAS_VARS})
