"""Retrospective 52-day seed-first comparison, independent of configuration selection.

Cached Stage 9 base and Wyckoff predictions are restricted to common dates. Tug uses
the same Aug 31 fit cutoff and hyperparameters, reconstructed from available input
snapshots. Archival source versions may differ; see Stage 10's snapshot audit.
"""
import numpy as np
import pandas as pd

from members.jianxuan.stage9.s9_live import daily_scores
from members.jianxuan.stage10.audit_statistics import KEY, bootstrap, load_saved
from members.jianxuan.stage11.literature.run import CLOSE, DEST, KEYS, OPEN, ROOT, TUG, inputs, make_features, scores

END = pd.Timestamp("2026-08-31")
START_DATE, LAST_DATE = pd.Timestamp("2026-09-01"), pd.Timestamp("2026-11-18")


def series(panel, column):
    frame = panel[KEY + ["r", column]].rename(columns={column: "score"})
    return daily_scores(frame, "natural")[0]


def describe(daily):
    rows = []
    n = len(daily)
    for model in daily.columns:
        diff = daily[model] - daily.rf
        block = bootstrap(diff.to_numpy(), 5, False)
        circular = bootstrap(diff.to_numpy(), 5, True)
        rows.append(dict(method=model, sessions=n, total=daily[model].sum(), daily_sd=daily[model].std(),
                         total_delta_vs_rf=diff.sum(), paired_iid_total_se=np.sqrt(n)*diff.std(),
                         paired_block_total_se=n*block["bootstrap_sd_mean"],
                         paired_block_total_lo95=block["ci95_total_low"],
                         paired_block_total_hi95=block["ci95_total_high"],
                         paired_circular_total_se=n*circular["bootstrap_sd_mean"]))
    return pd.DataFrame(rows)


def run(output=DEST, n_jobs=8):
    market, features, targets = inputs()
    base, wy = (load_saved(name, targets) for name in ("base", "wyckoff"))
    dates = pd.DatetimeIndex(sorted(set(base.date) & set(wy.date)))
    if len(dates) != 52 or dates.min() != START_DATE or dates.max() != LAST_DATE:
        raise ValueError("Stage 9 common date manifest changed")
    keys = pd.MultiIndex.from_product([dates, targets, sorted(base.seed.unique())], names=KEY)
    raw = pd.DataFrame(index=keys)
    raw["rf"] = base.set_index(KEY).score.reindex(keys)
    raw["wyckoff"] = wy.set_index(KEY).score.reindex(keys)
    panel = raw.reset_index().merge(market[KEYS + [OPEN, CLOSE]], on=KEYS, how="left", validate="many_to_one")
    panel["r"] = (panel[CLOSE] - panel[OPEN]) / panel[OPEN]
    panel["two_view"] = (panel.rf + panel.wyckoff) / 2
    if not np.isfinite(panel[["rf", "wyckoff", "r"]]).all().all():
        raise ValueError("Missing base, Wyckoff or realized return")
    daily = pd.DataFrame({name: series(panel, name) for name in ("rf", "two_view")})
    historical = pd.read_csv(ROOT / "results/jianxuan_stage10_audit_stats/daily_paired.csv", parse_dates=["date"])
    historical = historical[historical.estimand.eq("seed_first")].set_index("date").loc[dates]
    np.testing.assert_allclose(daily.loc[dates], historical[["retail", "equal_wyckoff"]], rtol=0, atol=1e-12)

    past = market[market.date.le(LAST_DATE)]
    full = features[features.date.le(LAST_DATE)].merge(make_features(past), on=KEYS, validate="one_to_one")
    train = full.loc[full.date.le(END)].merge(past[KEYS + [OPEN, CLOSE]], on=KEYS, validate="one_to_one")
    train = train.sort_values(["date", "stock_id"])
    valid = full.loc[full.date.isin(dates) & full.stock_id.isin(targets)].sort_values(["date", "stock_id"])
    if train.date.max() != END or len(valid) != 52*50:
        raise ValueError("Invalid historical training cutoff or inference universe")
    tug = scores("tug", TUG, "live_fixed_aug31", train, valid, output, n_jobs)
    panel = panel.merge(tug, on=KEY, how="left", validate="one_to_one")
    if len(tug) != len(keys) or not np.isfinite(panel.tug).all():
        raise ValueError("Incomplete Tug stock/date/seed manifest")
    panel["three_view"] = (panel.rf + panel.wyckoff + panel.tug) / 3
    daily["three_view"] = series(panel, "three_view")
    dest = output / "live_52"
    dest.mkdir(exist_ok=True, parents=True)
    daily.to_csv(dest / "daily.csv", index_label="date")
    summary = describe(daily)
    summary.to_csv(dest / "summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)
    return summary


if __name__ == "__main__":
    run()
