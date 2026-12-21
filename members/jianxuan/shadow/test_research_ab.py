"""Leakage and consistency tests for research_ab_pipeline (synthetic data; no holdout, no real fits).

    .venv/bin/python -m pytest members/jianxuan/shadow/test_research_ab.py
"""
import numpy as np
import pandas as pd
import pytest

from members.jianxuan.shadow import abcd_inner as inner
from members.jianxuan.shadow import research_ab_pipeline as P
from members.jianxuan.stage9.common9 import BASE
from shared.preprocessing import F0_FEATURES, NUMERIC_FEATURES


def synthetic(n_days=40, n_stocks=12, seed=0, start="2022-01-03"):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    f = pd.DataFrame([(d, f"{1000 + s}") for d in dates for s in range(n_stocks)], columns=["date", "stock_id"])
    for c in [*NUMERIC_FEATURES, *BASE.extra]:
        f[c] = rng.normal(size=len(f))
    f["day_of_week"] = f.date.dt.day_of_week
    f[inner.OPEN] = 100 + rng.normal(size=len(f))
    f[inner.CLOSE] = f[inner.OPEN] * (1 + rng.normal(0, .01, len(f)))
    f["r"] = f[inner.CLOSE] / f[inner.OPEN] - 1
    return f


# ── rank transform ──

def test_pit_rank_formula_and_missing():
    v = pd.Series([3., 1., 2., np.nan, 10., 20.])
    d = pd.Series([1, 1, 1, 1, 2, 2])
    out = P.pit_rank(v, d)
    assert np.allclose(out.iloc[:3], [0.5, -0.5, 0.0]) and np.isnan(out.iloc[3])
    assert np.allclose(out.iloc[4:], [-1 / 3, 1 / 3])           # N=2: 2*(r/3 - .5)


def test_pit_rank_uses_only_same_day():
    f = synthetic()
    base = P.pit_rank(f.relative_volume_20d, f.date)
    g = f.copy()
    later = g.date > g.date.iloc[0]
    g.loc[later, "relative_volume_20d"] = np.random.default_rng(1).normal(size=later.sum()) * 100
    moved = P.pit_rank(g.relative_volume_20d, g.date)
    first = f.date.eq(f.date.iloc[0])
    assert np.array_equal(base[first], moved[first])            # earlier day untouched by other days
    assert not np.allclose(base[~first], moved[~first])


def test_rank_view_excludes_global_and_categorical():
    assert not set(P.STOCK_NUMERIC) & set(P.GLOBAL)
    assert not {"stock_id", "day_of_week"} & set(P.STOCK_NUMERIC)
    f = synthetic()
    view = P.rank_view(f)
    assert all(c.startswith("rk_") for c in view) and not any(g in c for c in view for g in P.GLOBAL)
    assert view.abs().max().max() <= 1


def test_rank_view_ignores_global_columns():
    f = synthetic()
    g = f.copy()
    for c in P.GLOBAL:
        g[c] = 123.0
    assert P.rank_view(f).equals(P.rank_view(g))


# ── cap weights fitted on training rows only ──

def test_cap_weights_train_only():
    rng = np.random.default_rng(0)
    train = rng.normal(0, .01, 5000)
    w, c = P.cap_weights(train)
    assert c == pytest.approx(np.quantile(np.abs(train), .95)) and w.max() <= c + 1e-15
    assert (w == np.minimum(np.abs(train), c)).all()


def test_b_design_depends_only_on_training_rows():
    f = synthetic(n_days=60)
    train, test = f[f.date < f.date.unique()[40]], f[f.date >= f.date.unique()[40]].copy()
    xt1, xe1, w1, c1 = P.b_design(train, test, True, True)
    test2 = test.copy()
    test2["r"] = test2.r * 50 + 0.3                              # wild validation returns
    for col in ("body_ratio", "relative_volume_20d"):
        test2[col] = test2[col] * 10
    xt2, xe2, w2, c2 = P.b_design(train, test2, True, True)
    assert c1 == c2 and np.array_equal(xt1, xt2) and np.array_equal(w1, w2)     # train design and cap unchanged
    assert not np.array_equal(xe1, xe2)                                          # but the test design reflects test features
    assert np.isclose(c1, np.quantile(np.abs(train.r), .95))


def test_b_uncapped_weights_are_one_and_no_inverse_vol():
    f = synthetic(n_days=30)
    _, _, w, c = P.b_design(f, f.iloc[:10], False, False)
    assert (w == 1).all() and np.isnan(c)
    assert not any("inv" in k.lower() for k in dir(P))          # no inverse-volatility sizing anywhere


# ── inner walk-forward is strictly chronological ──

def test_blocked_splits_keep_five_session_gap():
    dates = np.repeat(pd.bdate_range("2021-01-04", periods=90).to_numpy(), 3)
    days = np.array(sorted(set(dates)))
    for train, test in P.blocked_splits(dates):
        assert not (train & test).any()
        tr, te = np.searchsorted(days, dates[train]), np.searchsorted(days, dates[test])
        gap = min(abs(a - b) for a in (tr.min(), tr.max()) for b in (te.min(), te.max())) if len(tr) else 99
        before = tr[tr < te.min()]
        after = tr[tr > te.max()]
        if len(before):
            assert te.min() - before.max() >= P.GAP + 1
        if len(after):
            assert after.min() - te.max() >= P.GAP + 1


def test_inner_blocks_embargo_on_synthetic_calendar():
    days = pd.DatetimeIndex(pd.bdate_range("2020-01-02", "2025-12-31"))
    for label, cutoff, pred in inner.blocks(days):
        assert days[days.get_loc(cutoff) + P.GAP + 1] == pred.min()          # 5 skipped sessions between
        assert cutoff < pred.min() and pred.max() <= days.max()
    ends = inner.outer_ends(days)
    for year, end in ends.items():
        assert days[days.get_loc(end) + P.GAP + 1] == days[days.year == year].min()


def test_check_inner_rejects_lookahead():
    days = pd.DatetimeIndex(pd.bdate_range("2021-01-04", periods=40))
    ok = pd.DataFrame({"date": days[10:20], "train_end": days[0]})
    assert P.check_inner(ok, days) == 10
    bad = pd.DataFrame({"date": days[10:20], "train_end": days[8]})       # trained up to 2 sessions before
    with pytest.raises(ValueError):
        P.check_inner(bad, days)
    leak = pd.DataFrame({"date": days[10:20], "train_end": days[15]})     # trained on its own future
    with pytest.raises(ValueError):
        P.check_inner(leak, days)


def test_fit_predict_ignores_validation_labels_and_future_rows():
    f = synthetic(n_days=130, n_stocks=10, seed=3)
    days = pd.DatetimeIndex(sorted(f.date.unique()))
    cutoff, pred = days[79], days[90:100]
    a, _ = inner.fit_predict(f, cutoff, pred, 42)
    g = f.copy()
    future = g.date > cutoff
    rng = np.random.default_rng(9)
    g.loc[future, inner.OPEN] = rng.uniform(50, 150, future.sum())      # destroy every future label and price
    g.loc[future, inner.CLOSE] = rng.uniform(50, 150, future.sum())
    b, _ = inner.fit_predict(g, cutoff, pred, 42)
    assert np.abs(a.rf.to_numpy() - b.rf.to_numpy()).max() < 1e-12


def test_real_inner_panels_are_chronological_if_present():
    path = inner.OUT / "inner_oof"
    if not (path / "panel_2025.pkl").exists():
        pytest.skip("inner panels not built")
    for year in P.YEARS:
        panel = pd.read_pickle(path / f"panel_{year}.pkl")
        assert (panel.train_end < panel.date).all()
        assert panel.date.max() < pd.Timestamp(f"{year}-01-01") and panel.date.max() <= inner.CUTOFF


# ── method A flip rule and design ──

def test_noop_equals_rf_exactly():
    rng = np.random.default_rng(0)
    d0 = np.where(rng.random(500) > .4, 1., -1.)
    q = rng.normal(size=500)
    assert np.array_equal(P.apply_flip(d0, q, np.inf), d0)
    f = pd.DataFrame({"date": np.repeat(pd.bdate_range("2023-01-02", periods=10), 50), "r": rng.normal(0, .01, 500)})
    table = P.candidate_daily(f, P.apply_flip(d0, q, np.inf), d0)
    assert table.D.abs().max() < 1e-12 and table.flips.sum() == 0
    flipped = P.apply_flip(d0, q, 0.0)
    assert ((flipped != d0) == (q > 0)).all()


def test_decomposition_and_flip_only_identities():
    rng = np.random.default_rng(1)
    n_days, n = 20, 49
    f = pd.DataFrame({"date": np.repeat(pd.bdate_range("2023-01-02", periods=n_days), n), "r": rng.normal(0, .02, n_days * n)})
    d0 = np.where(rng.random(len(f)) > .4, 1., -1.)
    d = np.where(rng.random(len(f)) > .5, d0, -d0)
    t = P.candidate_daily(f, d, d0)                      # raises if any identity fails by > 1e-12
    assert np.allclose(t.D, t.market_diff + t.selection_diff, atol=1e-12)
    assert np.allclose(t.D, t.D_flip, atol=1e-12)


def test_a_design_uses_same_day_cross_section_and_13_features():
    f = synthetic(n_days=10, n_stocks=20)
    f["rf_mean"] = np.random.default_rng(2).normal(size=len(f))
    f["rf_seed_sd"] = np.abs(np.random.default_rng(3).normal(size=len(f)))
    f["d0"] = np.where(f.rf_mean > 0, 1., -1.)
    f["rank_atr"] = np.random.default_rng(4).random(len(f))
    f["bear"] = 1.0
    f["dispersion"], f["breadth"] = 0.01, 0.1
    for c in ("rank_margin_change_ratio", "rank_daytrade_ratio", "taiex_return", "vix_normalized", "intraday_return_1d"):
        if c not in f:
            f[c] = np.random.default_rng(5).normal(size=len(f))
    x = P.a_design(f)
    assert list(x.columns) == P.A_FEATURES and len(P.A_FEATURES) == 13
    g = f.copy()
    other = g.date != g.date.iloc[0]
    g.loc[other, "rf_mean"] = 99.0
    y = P.a_design(g)
    first = ~other
    for c in ("rf_margin", "rf_conf", "rf_seed_instab"):
        assert np.array_equal(x.loc[first, c], y.loc[first, c])


def test_prep_fits_on_train_only():
    rng = np.random.default_rng(0)
    train = pd.DataFrame(rng.normal(size=(100, 3)), columns=list("abc"))
    train.iloc[:5, 0] = np.nan
    p = P.Prep().fit(train)
    test = pd.DataFrame(rng.normal(size=(5, 3)) * 100, columns=list("abc"))
    assert np.allclose(p.transform(train).mean(axis=0), 0, atol=1e-9)
    p2 = P.Prep().fit(train)
    p2.transform(test)
    assert p.med.equals(p2.med) and p.mu.equals(p2.mu)


# ── statistics ──

def years_from(d_by_year):
    return [(np.asarray(d, float).reshape(len(d), -1), np.full(len(d), 50.)) for d in d_by_year]


def test_bootstrap_is_deterministic_and_paired():
    rng = np.random.default_rng(0)
    d = [rng.normal(.001, .01, (120, 2)) for _ in range(3)]
    yrs = [(x, np.full(120, 50.)) for x in d]
    a, b = P.bootstrap(yrs, 10, "moving", 500), P.bootstrap(yrs, 10, "moving", 500)
    assert np.array_equal(a, b)
    both = P.bootstrap([(np.column_stack([x[:, 0], x[:, 0]]), n) for x, n in yrs], 10, "moving", 500)
    assert np.array_equal(both[:, 0], both[:, 1])                       # same dates drawn for every candidate


def test_bootstrap_ci_constant_and_zero_series():
    pos = years_from([np.full(100, .002)] * 3)
    t = P.ci_table(["c"], pos, 400)
    assert (t.lo95 > 0).all() and np.allclose(t["mean"], .002)
    zero = P.ci_table(["z"], years_from([np.zeros(100)] * 3), 400)
    assert np.allclose(zero[["mean", "lo95", "hi95", "lo9833", "hi9833"]].to_numpy(), 0)


def test_stationary_and_moving_indices_in_range():
    rng = np.random.default_rng(0)
    for make in (P.moving_idx, P.stationary_idx):
        idx = make(37, 10, 50, rng)
        assert idx.shape == (50, 37) and idx.min() >= 0 and idx.max() < 37


def test_bonferroni_interval_is_wider_than_95():
    rng = np.random.default_rng(1)
    t = P.ci_table(["c"], years_from([rng.normal(0, .01, 150) for _ in range(3)]), 2000)
    for _, r in t.iterrows():
        assert r.lo9833 <= r.lo95 and r.hi9833 >= r.hi95


def test_hac_se_close_to_iid_se_for_iid_data():
    rng = np.random.default_rng(2)
    d = [rng.normal(0, .01, 2000) for _ in range(3)]
    se = P.hac_se(years_from(d))[0]
    iid = np.sqrt(sum((x.std() ** 2 / len(x)) for x in d)) / 3
    assert 0.8 < se / iid < 1.25


# ── guards and end-to-end plumbing ──

def test_blas_guard(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    with pytest.raises(SystemExit):
        P.blas_check()
    P.blas_check(allow=True)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    P.blas_check()


def test_evaluate_and_judge_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    data = {}
    for year in P.YEARS:
        dates = pd.bdate_range(f"{year}-01-02", periods=60)
        f = pd.DataFrame([(d, f"s{i}") for d in dates for i in range(10)], columns=["date", "stock_id"])
        f["r"] = rng.normal(0, .02, len(f))
        f["d0"] = np.where(rng.random(len(f)) > .4, 1., -1.)
        f["rank_atr"] = rng.random(len(f))
        f["bear"] = np.repeat(rng.integers(0, 2, len(dates)).astype(float), 10)
        better = np.where(rng.random(len(f)) < .1, -f.d0, f.d0)
        data[year] = (f, {"rf": f.d0.to_numpy(), "A_ridge": better, "A_noop": f.d0.to_numpy()})
    facts, ci = P.evaluate(tmp_path / "purged", "purged", data, b=200,
                           random_for=("A_ridge", None, {y: {} for y in data}))
    for name in ("daily", "ci", "diagnostics", "facts", "random"):
        assert (tmp_path / "purged" / f"{name}.csv").exists()
    assert facts.set_index("candidate").loc["A_noop", "D_mean"] == 0
    verdict = P.judge(tmp_path)
    assert verdict.set_index("candidate").loc["A_ridge", "status"] in ("incomplete_original_not_run", "eliminated", "not_promoted")
    assert verdict.set_index("candidate").loc["A_noop", "status"] == "diagnostic_only"
