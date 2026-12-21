"""Validate the transferred Stage 11 A/B reports and apply fixed promotion gates locally."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from members.jianxuan.stage1.common import decide
from members.jianxuan.stage11.literature.stats import FAMILIES, GATES, phase_arms
from members.jianxuan.stage11.report import ROOT, YEARS
from shared.splits import E1_SEEDS


# Pinned to the competition template and the actual CV dates/counts inspected before the runs.
REFERENCE = {
    "2023": (239, 11950, "f2eff9e172c12488e389f18f6f947114cae6c0a7953d8ea38a06e7f0aaf5eab4"),
    "2024": (242, 12099, "67abdafb0f887091e9ff5afb8b874c75ca8eef9a47bbac3e6657a438eef0e790"),
    "2025": (243, 12140, "e1a591c770b7ba6634ae92d1f78d895ffd1091e222ab891bea5fe62f68e85a99"),
    "phase1": (84, 4200, "144fd7791ecbbe9498733fe34b52fa2ae5a5eac5c19a0e5bef42a50cb5b53600"),
    "recent": (10, 500, "661e292d28577bd2fd4e899edd1bb740601ca60cd903ce1326a303fd5025e155"),
}


def returned_calendar(out):
    table = pd.read_csv(out/"calendar.csv", dtype={"period":str, "date":str,"n_eval":int})
    if set(table.period) != set(REFERENCE) or table.date.duplicated().any():
        raise ValueError("Unexpected or duplicate calendar periods/dates")
    result = {}
    for period, (sessions, stocks, digest) in REFERENCE.items():
        counts = table.loc[table.period.eq(period)].set_index("date").n_eval.sort_index()
        lines = "".join(f"{day},{n}\n" for day,n in counts.items())
        if (len(counts), counts.sum(), hashlib.sha256(lines.encode()).hexdigest()) != (sessions, stocks, digest):
            raise ValueError(f"Returned calendar differs from the pinned {period} dates/counts")
        result[period] = counts
    return result


def indexed(frame, cols, expected, title):
    indexed_frame = frame.set_index(cols)
    expected = pd.MultiIndex.from_product(expected, names=cols)
    if not indexed_frame.index.is_unique or not expected.difference(indexed_frame.index).empty or len(indexed_frame) != len(expected):
        raise ValueError(f"Incomplete or unexpected {title} records")
    return indexed_frame


def finite(frame, cols, title):
    if not np.isfinite(frame[cols].to_numpy(dtype=float)).all():
        raise ValueError(f"Missing/nonfinite {title}")


def assess(summary, attribution, model):
    cv = summary.xs(model, level="model").loc[FAMILIES]
    # Aggregate the two ATR strata over dates; larger daily universes carry their actual counts.
    low_high = {}
    for protocol in FAMILIES:
        slices = attribution.loc[(protocol, slice(None), ["low_atr", "high_atr"], model), :]
        fractions = slices[["pred_up", "n"]].groupby(level="slice").sum()
        rates = fractions.pred_up / fractions.n
        low_high[protocol] = bool(rates.low_atr > rates.high_atr)
    gates = dict(original_keep=cv.loc["original", "decision"] == "Keep",
                 purged_keep=cv.loc["purged", "decision"] == "Keep",
                 positive_paired_lower=bool(cv.lo95.gt(0).all()),
                 historical_dsr_over_095=bool(cv.dsr.gt(.95).all()),
                 original_low_atr=low_high["original"], purged_low_atr=low_high["purged"],
                 phase1_no_collapse=bool(summary.loc[("phase1", model), "hi95"] >= 0),
                 recent_no_collapse=bool(summary.loc[("recent", model), "hi95"] >= 0))
    return dict(model=model, purged_cv=cv.loc["purged","ensemble_mean"],
                purged_low95=cv.loc["purged","lo95"], purged_high95=cv.loc["purged","hi95"],
                purged_dsr=cv.loc["purged","dsr"], phase1_total=summary.loc[("phase1",model),"total"],
                recent_total=summary.loc[("recent",model),"total"], **gates, passes_all=all(gates.values()))


def compare(out):
    out = Path(out)
    with (out/"diagnostics.json").open() as f:
        diag = json.load(f)
    arms = phase_arms(diag["phase"])
    models = [*arms, "all_zero"]
    protocols = [*FAMILIES, "phase1", "recent"]
    counts = returned_calendar(out)
    cv_n = pd.concat([counts[y] for y in YEARS])
    if list(diag["models"]) != models or set(diag["cv_seeds"]) != set(E1_SEEDS):
        raise ValueError("Diagnostics method/seed schedule does not match the declared phase")
    if diag["atr_cutoffs"] != [.25,.75] or diag["minimum_long_by_model"] != {m:3 if m in GATES else 0 for m in models}:
        raise ValueError("Unexpected ATR or gate policy")
    if diag["fold_embargo_sessions"] != {"original":0,"purged":5} or diag["phase1_train_end"] != "2026-05-31":
        raise ValueError("Unexpected split cutoff")
    if diag["dsr_lower_threshold"] != .95 or diag["paired_ci_lower_threshold"] != 0:
        raise ValueError("Unexpected comparison threshold")
    for key,filename in [("calendar_path","calendar.csv"),("daily_path","daily.csv"),("cumulative_path","cumulative.csv"),("seed_year_path","seed_year.csv")]:
        if diag[key] != filename:
            raise ValueError(f"Unexpected diagnostic path for {key}")
    for field in ("slices", "acf", "residual_regimes", "score_panels"):
        if not diag.get(field):
            raise ValueError(f"Missing diagnostics field {field}")
    if diag["residual_score"] != {a: "rf" if a in GATES else a for a in arms}:
        raise ValueError("Unexpected residual series for market gate")
    if (set(diag["score_panels"]) != {f"scores/{name}.pkl" for name in
            [*(p+"_"+y for p in FAMILIES for y in YEARS), "phase1", *counts["recent"].index]}
            or len(diag["score_panels"]) != 2*len(YEARS)+1+len(counts["recent"])):
        raise ValueError("Incomplete diagnostic list of score panels")
    for key, filename in [("slices","slices.csv"),("acf","residual_acf.csv"),("residual_regimes","residual_regimes.csv")]:
        # Regenerated JSON round-trip tolerates only double-precision serialization.
        saved = pd.read_csv(out/filename)
        embedded = pd.DataFrame(diag[key])
        pd.testing.assert_frame_equal(saved, embedded, check_dtype=False, rtol=1e-11, atol=1e-14)
    daily = pd.read_csv(out/"daily.csv",dtype={"date":str,"period":str})
    totals = pd.read_csv(out/"cumulative.csv",dtype={"date":str,"period":str})
    join = ["protocol","period","date"]
    if daily.duplicated(join).any() or not daily[join].equals(totals[join]):
        raise ValueError("Daily/cumulative report keys mismatch")
    finite(daily, models, "daily scores")
    expected_totals = daily.groupby(["protocol","period"],sort=False)[models].cumsum()
    np.testing.assert_allclose(expected_totals, totals[models], rtol=1e-11, atol=1e-14)
    if set(daily.protocol) != set(protocols):
        raise ValueError("Unexpected daily periods")
    summary = indexed(pd.read_csv(out/"summary.csv"), ["protocol","model"], [protocols,models], "summary")
    # Deployment estimand in Stage 10 phase2_ranking/ranking.csv (base/natural).
    if not np.isclose(summary.loc[("original","rf"),"ensemble_mean"], 0.0009695489349568247,
                      rtol=0, atol=1e-12):
        raise ValueError("RF reference does not reproduce Stage 10 base/natural")
    finite(summary, ["ensemble_mean","ensemble_delta","lo95","hi95","paired_se","total","daily_sd","win_rate"], "summary")
    dsr = indexed(pd.read_csv(out/"dsr.csv"), ["protocol","model","scenario"],
                  [FAMILIES,models,["current","historical_count_proxy"]], "DSR")
    finite(dsr, ["dsr","n_days" if "n_days" in dsr else "n_dates","sr0"], "DSR")
    if not dsr.dsr.between(0,1).all():
        raise ValueError("Out-of-range DSR")
    cells = indexed(pd.read_csv(out/"seed_year.csv",dtype={"fold":str}), ["protocol","fold","seed","model"],
                    [FAMILIES,YEARS,E1_SEEDS,models], "seed/year").reset_index()
    finite(cells,["official_score"],"seed/year scores")
    slices = pd.read_csv(out/"slices.csv",dtype={"period":str})
    if slices.duplicated(["protocol","period","slice","model"]).any():
        raise ValueError("Duplicate slice")
    strata = ["all","above_ema","below_ema","ema_missing","low_atr","high_atr"]
    for protocol in protocols:
        rows = daily[daily.protocol.eq(protocol)]
        n = cv_n if protocol in FAMILIES else counts[protocol]
        dates = rows.set_index("date").sort_index()
        if not dates.index.equals(n.index) or not dates.n_eval.equals(n.rename("n_eval")):
            raise ValueError(f"Daily trading manifest mismatch: {protocol}")
        expected_period = dates.index.str[:4] if protocol in FAMILIES else np.repeat(protocol,len(n))
        if not np.array_equal(dates.period,expected_period) or (summary.loc[protocol].days != len(n)).any():
            raise ValueError(f"Wrong fold labels or number of days: {protocol}")
        meta = diag["periods"][protocol]
        if (meta["start"],meta["end"],meta["n_dates"]) != (n.index[0],n.index[-1],len(n)):
            raise ValueError("Inconsistent diagnostics period")
        panel = summary.loc[protocol].reindex(models)
        expected_mean = sum(np.average(d[models],axis=0,weights=d.n_eval)
                            for _,d in rows.groupby("period"))/rows.period.nunique()
        np.testing.assert_allclose(panel.ensemble_mean,expected_mean,atol=1e-14,rtol=1e-11)
        np.testing.assert_allclose(panel.ensemble_delta,expected_mean-expected_mean[0],atol=1e-14,rtol=1e-11)
        np.testing.assert_allclose(panel.total,dates[models].sum(),atol=1e-14,rtol=1e-11)
        if (panel.lo95 > panel.hi95).any():
            raise ValueError("Invalid paired interval")
        checked = indexed(slices[slices.protocol.eq(protocol)], ["period","slice","model"],
                          [YEARS if protocol in FAMILIES else [protocol],strata,models], "slices")
        counts_by_period = dates.groupby("period").n_eval.sum()
        for period, expected_n in counts_by_period.items():
            stats = checked.loc[period]
            if not stats.loc["all"].n.eq(expected_n).all() or not stats.pred_up.between(0,stats.n).all():
                raise ValueError("Invalid slice denominator or positive count")
            if (stats.loc[["low_atr","high_atr"]].n<=0).any():
                raise ValueError("Missing ATR strata")
        if protocol in FAMILIES:
            cell = cells[cells.protocol.eq(protocol)]
            for m in arms:
                fraction = dsr.loc[(protocol,m,"historical_count_proxy"), "dsr"]
                if not np.isclose(fraction,panel.loc[m,"dsr"],rtol=1e-12,atol=1e-14):
                    raise ValueError("DSR differs between reports")
                if m != "rf":
                    keep, info = decide(cell[cell.model.eq(m)],cell[cell.model.eq("rf")])
                    if keep!=panel.loc[m,"decision"] or info["wins"]!=panel.loc[m,"wins"]:
                        raise ValueError("Mismatch in preregistered Keep decision")
    for name, key, metric, regimes in [
        ("residual_acf.csv","lag","corr",[1,2,3]),
        ("residual_regimes.csv","regime","residual_sd",["all","above_or_equal","below","unknown"])
    ]:
        f = pd.read_csv(out/name,dtype={"fold":str})
        expected_axes = [FAMILIES,arms,regimes]
        cols = ["protocol","model",key]
        if key=="regime":
            cols.append("fold")
            expected_axes.append([*YEARS,"all"])
        r = indexed(f,cols,expected_axes,name)
        finite(r.loc[r.n.gt(1)],[metric],name)
    result = pd.DataFrame([assess(summary, slices.set_index(["protocol","period","slice","model"]).sort_index(),m) for m in arms[1:]])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", type=Path, default=ROOT/"results/jianxuan_stage11_v1")
    args = parser.parse_args()
    decisions = compare(args.out)
    decisions.to_csv(args.out/"comparison_checks.csv",index=False)
    shown = decisions.rename(columns={"model":"方法","purged_cv":"隔離期 CV","purged_low95":"配對下界",
        "purged_high95":"配對上界","purged_dsr":"歷史 DSR","phase1_total":"Phase 1 總分","recent_total":"近期總分",
        "original_keep":"原始 Keep","purged_keep":"隔離 Keep","positive_paired_lower":"兩區間正下界",
        "historical_dsr_over_095":"兩 DSR 過門檻","original_low_atr":"原始低波方向","purged_low_atr":"隔離低波方向",
        "phase1_no_collapse":"Phase 1 無崩潰訊號","recent_no_collapse":"近期無崩潰訊號","passes_all":"通過全部條件"})
    print(shown.to_string(index=False))
    winners = decisions.loc[decisions.passes_all, "model"].tolist()
    print("升級判定：" + ("通過門檻的方法為 " + "、".join(winners) if winners else "維持現用 RF，候選皆未通過全部門檻。"))
