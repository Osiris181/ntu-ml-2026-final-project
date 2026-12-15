"""Compare competition snapshots and independent samples without writing a training dataset."""

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from probe import CACHE, END, HERE, START, STOCKS

ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))

from shared.data_loader import GLOBAL_COLUMNS, KEYS, MARKET_COLUMNS, load_global, load_market, load_metadata, validate_keys
from shared.features import COL, GLOBAL_SERIES, TECHNICAL_COLUMNS, build_f0_dataset, load_f0_dataset
from shared.preprocessing import NUMERIC_FEATURES
from shared.updated_features import load_updated_market

BASE = ROOT / "data"
UPDATES = ROOT / "updated_data_2_Dec/data"
END_2026 = "2026-10-31"
START_SAMPLE = "2025-05-01"
CLOSED = pd.to_datetime(["2026-09-25", "2026-09-28", "2026-10-09", "2026-10-23", "2026-10-26"])
PRICES = [COL[x] for x in ("open", "high", "low", "close")]
NUMERIC_RAW = [*COL.values(), *TECHNICAL_COLUMNS]
EMPTY = tuple(MARKET_COLUMNS[:-1])
PROBE_PRICE_MAP = {"open": COL["open"], "max": COL["high"], "min": COL["low"], "close": COL["close"],
                   "Trading_Volume": COL["volume"], "Trading_money": COL["amount"], "Trading_turnover": COL["trades"]}


def sha(contents):
    return hashlib.sha256(contents).hexdigest()


def clean_stock(data):
    placeholder = data[list(EMPTY)].eq(-1).all(axis=1)
    real = data[PRICES].to_numpy(dtype=float)
    valid = (np.isfinite(real[:, [0, 3]]) & (real[:, [0, 3]] > 0)).all(axis=1)
    invalid_ohlc = ~(np.isfinite(real) & (real > 0)).all(axis=1)
    return placeholder, valid, invalid_ohlc


def intraday(data):
    opened, closed = data[COL["open"]], data[COL["close"]]
    ok = opened.gt(0) & closed.gt(0) & np.isfinite(opened) & np.isfinite(closed)
    return ((closed - opened) / opened).where(ok)


def comparisons(name, expected, other, keys, fields):
    if expected.duplicated(list(keys)).any() or other.duplicated(list(keys)).any():
        raise ValueError(f"Duplicate pairing keys in {name}")
    a = expected.set_index(list(keys))
    b = other.set_index(list(keys)).reindex(a.index)
    found = a.index.isin(other.set_index(list(keys)).index)
    rows = []
    for col in fields:
        x = pd.to_numeric(a[col], errors="raise").replace([np.inf, -np.inf], np.nan)
        y = pd.to_numeric(b[col], errors="raise").replace([np.inf, -np.inf], np.nan)
        paired = x.notna() & y.notna()
        differences = (y[paired] - x[paired]).abs()
        rows.append({"comparison": name, "field": col, "expected_rows": len(a), "source_keys_present": int(found.sum()),
                     "expected_missing": int(x.isna().sum()), "source_missing": int(y.isna().sum()),
                     "missing_mask_changed": int(x.isna().ne(y.isna()).sum()), "paired_values": int(paired.sum()),
                     "atol_1e_10_rtol_1e_9_mismatch": int((~np.isclose(x[paired], y[paired], atol=1e-10, rtol=1e-9)).sum()),
                     "mean_signed_error": (y[paired] - x[paired]).mean(), "mae": differences.mean(),
                     "p95_abs": differences.quantile(.95), "max_abs": differences.max(),
                     "direction_disagreements": int(x[paired].gt(0).ne(y[paired].gt(0)).sum()) if col == "realized_return" else None})
    return rows


def expected_coverage(original, update, original_g, update_g, universe, output):
    stock = pd.concat([original, update], ignore_index=True)
    validate_keys(stock)
    dates = stock.loc[stock.date.between("2026-01-01", END_2026)].copy()
    dates["placeholder"], dates["target_valid"], dates["invalid_ohlc"] = clean_stock(dates)
    daily = dates.groupby("date").agg(stock_rows=("stock_id", "size"), placeholders=("placeholder", "sum"),
                                      valid_targets=("target_valid", "sum"), invalid_ohlc=("invalid_ohlc", "sum"))
    daily["absent_stock_keys"] = len(universe) - daily.stock_rows
    daily["confirmed_market_closure"] = daily.index.isin(CLOSED)
    missing = [
        (day, stock) for day in daily.index[~daily.confirmed_market_closure]
        for stock in sorted(set(universe) - set(dates.loc[dates.date.eq(day) & dates.target_valid, "stock_id"]))
    ]
    pd.DataFrame(missing, columns=["date", "stock_id"]).to_csv(output / "missing_keys_on_observed_trading_dates.csv", index=False)
    globals_ = pd.concat([original_g, update_g], ignore_index=True).set_index("date")
    eligible = globals_.where(~globals_.eq(-1).all(axis=1)).reindex(daily.index)
    daily["same_date_global_row"] = eligible[list(GLOBAL_SERIES.values())].notna().all(axis=1)
    daily.to_csv(output / "coverage_by_session.csv")
    dates["month"] = dates.date.dt.strftime("%Y-%m")
    by_month = dates.groupby("month").agg(sessions=("date", "nunique"), stocks=("stock_id", "nunique"),
        observed_keys=("stock_id", "size"), placeholders=("placeholder", "sum"), valid_targets=("target_valid", "sum"),
        invalid_ohlc=("invalid_ohlc", "sum"))
    by_month["expected_keys_on_observed_dates"] = by_month.sessions * len(universe)
    by_month.to_csv(output / "coverage_by_month.csv")
    by_stock = dates.groupby("stock_id").agg(rows=("date", "size"), valid_targets=("target_valid", "sum"),
                                         placeholders=("placeholder", "sum"), first=("date", "min"), last=("date", "max"))
    by_stock.to_csv(output / "coverage_by_stock.csv")
    observed = pd.DatetimeIndex(daily.index)
    weekdays = pd.bdate_range("2026-01-01", END_2026)
    pd.DataFrame({"date": weekdays.difference(observed)}).to_csv(output / "weekdays_absent_from_stock_panel.csv", index=False)
    return dates, globals_.reset_index()


def read_finmind(folder, name):
    path = folder / name
    if not path.is_file():
        return pd.DataFrame()
    response = json.loads(path.read_text(encoding="utf-8-sig"))
    rows = pd.DataFrame(response.get("data") or [])
    if not rows.empty:
        rows["date"] = pd.to_datetime(rows.date, errors="raise")
        if "stock_id" in rows:
            rows["stock_id"] = rows.stock_id.astype(str)
    return rows


def independent_global(folder):
    frames = []
    vix = folder / "vix.csv"
    if vix.is_file():
        raw = pd.read_csv(vix, usecols=["DATE", "CLOSE"]).rename(columns={"DATE": "date", "CLOSE": "^VIX"})
        raw["date"] = pd.to_datetime(raw.date, format="%m/%d/%Y")
        frames.append(raw.set_index("date"))
    for native, dest in (("NASDAQCOM", "^IXIC"), ("SP500", "^GSPC")):
        path = folder / f"{native}.csv"
        if path.is_file():
            raw = pd.read_csv(path, na_values=".")
            if native in raw and len(raw.columns) == 2:
                raw.columns = ["date", dest]
                raw["date"] = pd.to_datetime(raw.date)
                frames.append(raw.set_index("date"))
    taiex = read_finmind(folder, "taiex.json")
    if not taiex.empty:
        frames.append(taiex.set_index("date")[["close"]].rename(columns={"close": "^TWII"}))
    result = pd.concat(frames, axis=1, sort=True) if frames else pd.DataFrame(index=pd.DatetimeIndex([], name="date"))
    return result.reindex(columns=list(GLOBAL_SERIES.values())).sort_index().reset_index()


def independent_2025(folder, original, global_, rebuilt, output):
    native, category_names, factors = [], [], []
    for stock in STOCKS:
        price = read_finmind(folder, f"{stock}_price.json")
        if price.empty:
            continue
        prices = price[[*KEYS, *PROBE_PRICE_MAP]].rename(columns=PROBE_PRICE_MAP)
        institutional = read_finmind(folder, f"{stock}_institutional.json")
        if not institutional.empty:
            category_names.extend((stock, name) for name in sorted(institutional.name.unique()))
            names = {"Foreign_Investor": COL["foreign"], "Investment_Trust": COL["trust"]}
            selected = institutional.loc[institutional.name.isin(names)].assign(net=lambda x: x.buy - x.sell)
            flow = selected.pivot(index=KEYS, columns="name", values="net").rename(columns=names)
            prices = prices.merge(flow.reset_index(), on=KEYS, how="left", validate="one_to_one")
        holdings = read_finmind(folder, f"{stock}_ownership.json")
        if not holdings.empty and "ForeignInvestmentSharesRatio" in holdings:
            ratios = holdings[[*KEYS, "ForeignInvestmentSharesRatio"]].rename(columns={"ForeignInvestmentSharesRatio": COL["ownership"]})
            prices = prices.merge(ratios, on=KEYS, how="left", validate="one_to_one")
        direct = original.loc[original.stock_id.eq(stock) & original.date.between(START_SAMPLE, END)]
        paired = direct[KEYS + PRICES].merge(prices[KEYS + PRICES], on=KEYS, suffixes=("_adj", "_raw"), validate="one_to_one")
        ratio = pd.DataFrame({col: paired[col + "_adj"].div(paired[col + "_raw"]) for col in PRICES})
        factor = ratio[COL["close"]]
        spread = (ratio.max(axis=1) - ratio.min(axis=1)).abs()
        factors.append({"stock_id": stock, "paired_rows": len(paired), "min_close_factor": factor.min(),
                        "max_close_factor": factor.max(), "max_same_day_factor_spread": spread.max(),
                        "same_day_multiplicative_agreement": int(spread.le(1e-8).sum())})
        native.append(prices)
    pd.DataFrame(category_names, columns=["stock_id", "provider_category"]).to_csv(output / "institutional_category_probe.csv", index=False)
    pd.DataFrame(factors).to_csv(output / "adjustment_diagnostics.csv", index=False)
    globals_ = independent_global(folder)
    sampled_g = global_.loc[global_.date.between(START_SAMPLE, END)]
    global_stats = comparisons("independent_native_global_2025", sampled_g, globals_, ["date"], list(GLOBAL_SERIES.values()))
    prior_globals = sampled_g[["date"]].copy()
    for symbol in list(GLOBAL_SERIES.values()):
        prior = globals_[["date", symbol]].dropna(subset=[symbol])
        mapped = pd.merge_asof(sampled_g[["date"]], prior, on="date", allow_exact_matches=False,
                               tolerance=pd.Timedelta(days=5))
        prior_globals[symbol] = mapped[symbol].to_numpy()
    global_stats += comparisons("independent_previous_native_session_levels_2025", sampled_g, prior_globals,
                                ["date"], list(GLOBAL_SERIES.values()))
    frame = pd.concat(native, ignore_index=True) if native else pd.DataFrame(columns=KEYS)
    schema = [*KEYS, *NUMERIC_RAW]
    frame = frame.reindex(columns=schema)
    expected = original.loc[original.stock_id.isin(STOCKS) & original.date.between(START_SAMPLE, END)]
    raw_comparison = comparisons("independent_market_2025_raw_ohlc_proxy", expected.assign(realized_return=intraday(expected)),
        frame.assign(realized_return=intraday(frame)), KEYS, [*NUMERIC_RAW, "realized_return"])
    expected_f0 = rebuilt.loc[rebuilt.stock_id.isin(STOCKS) & rebuilt.date.between(START_SAMPLE, END)]
    candidate = build_f0_dataset(frame, globals_)
    independent_stats = comparisons("independent_partial_F0_2025", expected_f0, candidate, KEYS, NUMERIC_FEATURES)
    return [*global_stats, *raw_comparison, *independent_stats]


def sampled_2026(folder, expected, output):
    stats, session = [], []
    for stock in STOCKS:
        name = f"{stock}_price_2026.json"
        frame = read_finmind(folder, name)
        if not frame.empty:
            frame = frame.rename(columns=PROBE_PRICE_MAP)
        else:
            frame = pd.DataFrame(columns=[*KEYS, *PROBE_PRICE_MAP.values()])
        baseline = expected.loc[expected.stock_id.eq(stock) & expected.target_valid]
        fields = [COL[key] for key in ("volume", "amount", "trades")]
        stats += comparisons(f"2026_independent_sample_{stock}", baseline.assign(realized_return=intraday(baseline)),
                             frame.assign(realized_return=intraday(frame)), KEYS, [*fields, "realized_return"])
        count = frame.date.eq(pd.Timestamp("2026-10-23")).sum()
        session.append({"stock_id": stock, "sample_dates": frame.date.nunique(), "observed_oct_23": int(count),
                        "min_date": frame.date.min(), "max_date": frame.date.max()})
    pd.DataFrame(session).to_csv(output / "independent_2026_coverage.csv", index=False)
    twse = folder / "twse_2330_202610.json"
    if twse.is_file():
        rows = json.loads(twse.read_text(encoding="utf-8-sig")).get("data", [])
        t = pd.DataFrame(rows, columns=["date", COL["volume"], COL["amount"], *PRICES, "change", COL["trades"], "mark"])
        t["date"] = pd.to_datetime(t.date, format="%Y/%m/%d", errors="raise")
        t["stock_id"] = "2330"
        fields = [COL[key] for key in ("volume", "amount", "trades")]
        for col in [*PRICES, *fields]:
            t[col] = pd.to_numeric(t[col].str.replace(",", ""), errors="raise")
        original = expected.loc[expected.stock_id.eq("2330") & expected.target_valid & expected.date.dt.month.eq(10)]
        stats += comparisons("2026_October_TWSE_2330", original.assign(realized_return=intraday(original)),
                             t.assign(realized_return=intraday(t)), KEYS, [*fields, "realized_return"])
    return stats


def run(output, probe, archive):
    started = perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    hashes, tables = {}, []
    _, universe = load_metadata(BASE)
    if not set(STOCKS).issubset(universe):
        raise ValueError("Probe stocks are outside the team's universe")
    original, original_g = load_market(BASE), load_global(BASE)
    update, update_g = load_updated_market(UPDATES, universe), load_global(UPDATES)
    if update.date.min() <= original.date.max():
        raise ValueError("Updates overlap the original stock observations unexpectedly")
    dates, g_combined = expected_coverage(original, update, original_g, update_g, universe, output)
    rebuilt = build_f0_dataset(original, original_g)
    f0_disk = load_f0_dataset(BASE / "processed/f0.csv")
    in_2025 = rebuilt.date.dt.year.eq(2025)
    tables += comparisons("original_source_positive_control_F0_2025", f0_disk.loc[f0_disk.date.dt.year.eq(2025)],
                          rebuilt.loc[in_2025], KEYS, NUMERIC_FEATURES)
    older = original.loc[original.date.dt.year.eq(2025)].copy()
    engineered = intraday(older)
    label_bad = int(older.y.ne(engineered.gt(0)).sum())
    if label_bad or engineered.isna().any():
        raise ValueError("Original 2025 target verification failed")

    present = update.loc[update.date.le(END_2026)].copy()
    global_overlap = update_g.loc[update_g.date.le(END_2026)]
    snapshots = []
    all_files = [BASE / "info.json", BASE / "processed/f0.csv", BASE / "global/global_data.csv", *sorted((BASE / "market").glob("*.csv"))]
    for folder in sorted(ROOT.glob("updated_data_*/data")):
        if not (folder / "market").is_dir():
            continue
        all_files.extend([folder / "global/global_data.csv", *sorted((folder / "market").glob("*.csv"))])
        stock, globals_ = load_updated_market(folder, universe), load_global(folder)
        name = folder.parent.name
        bad, valid, _ = clean_stock(stock)
        snapshots.append({"bundle": name, "first_stock_date": stock.date.min(), "last_stock_date": stock.date.max(),
                          "stocks": stock.stock_id.nunique(), "stock_rows": len(stock), "valid_target_rows": int(valid.sum()),
                          "complete_sentinel_rows": int(bad.sum()), "global_rows": len(globals_),
                          "global_sentinel_rows": int(globals_[GLOBAL_COLUMNS].eq(-1).all(axis=1).sum()),
                          "keys_in_2025": int(stock.date.dt.year.eq(2025).sum()),
                          "keys_before_september_2026": int(stock.date.lt("2026-09-01").sum())})
        if folder == UPDATES:
            continue
        latest_overlap = present.loc[present.date.between(stock.date.min(), stock.date.max())]
        valid_latest = latest_overlap.loc[clean_stock(latest_overlap)[1]].assign(realized_return=lambda x: intraday(x))
        valid_other = stock.loc[clean_stock(stock)[1]].assign(realized_return=lambda x: intraday(x))
        tables += comparisons(name + " vs Dec2 valid stock overlap", valid_latest, valid_other,
                              KEYS, [*MARKET_COLUMNS[:-1], "realized_return"])
        gg = global_overlap.loc[global_overlap.date.between(globals_.date.min(), globals_.date.max())]
        tables += comparisons(name + " vs Dec2 global overlap", gg, globals_, ["date"], GLOBAL_COLUMNS)
    pd.DataFrame(snapshots).to_csv(output / "snapshot_inventory.csv", index=False)

    # Demonstrate what the current importer does with an all-field sentinel, then
    # compare with a diagnostic mask on the same keys. Neither matrix is exported for fitting.
    stitched = pd.concat([original.drop(columns="y"), present], ignore_index=True)
    combined_g = g_combined.loc[g_combined.date.le(END_2026)]
    as_ingested = build_f0_dataset(stitched, combined_g)
    suspect = clean_stock(stitched)[0]
    stitched.loc[suspect, list(EMPTY)] = np.nan
    combined_g = combined_g.copy()
    combined_g.loc[combined_g[GLOBAL_COLUMNS].eq(-1).all(axis=1), GLOBAL_COLUMNS] = np.nan
    masked = build_f0_dataset(stitched, combined_g)
    # A closure has no stock session. Retain independently dated global rows.
    repaired = build_f0_dataset(stitched.loc[~stitched.date.isin(CLOSED)], combined_g)
    late = as_ingested.date.between("2026-09-01", END_2026)
    tables += comparisons("September_October_current_importer_vs_sentinel_mask", masked.loc[late], as_ingested.loc[late], KEYS, NUMERIC_FEATURES)
    late_valid = late & ~as_ingested.date.isin(CLOSED)
    repaired_late = repaired.loc[repaired.date.between("2026-09-01", END_2026)]
    tables += comparisons("September_October_valid_dates_calendar_filtered_vs_current_importer", repaired_late,
                          as_ingested.loc[late_valid], KEYS, NUMERIC_FEATURES)
    coverage = masked.loc[masked.date.between("2026-01-01", END_2026)].copy()
    coverage["month"] = coverage.date.dt.strftime("%Y-%m")
    coverage.groupby("month")[list(NUMERIC_FEATURES)].agg(lambda s: s.isna().mean()).to_csv(output / "masked_feature_missingness_by_month.csv")
    good = repaired.loc[repaired.date.between("2026-01-01", END_2026)].copy()
    good["month"] = good.date.dt.strftime("%Y-%m")
    good.groupby("month")[list(NUMERIC_FEATURES)].agg(lambda s: s.isna().mean()).to_csv(output / "calendar_filtered_feature_missingness_by_month.csv")
    changes = masked.loc[late, KEYS].copy()
    changes["changed_feature_cells"] = np.sum(~np.isclose(masked.loc[late, NUMERIC_FEATURES], as_ingested.loc[late, NUMERIC_FEATURES],
                                                              rtol=0, atol=0, equal_nan=True), axis=1)
    changes.groupby("date").agg(affected_rows=("changed_feature_cells", lambda s: int(s.gt(0).sum())),
                                affected_values=("changed_feature_cells", "sum")).to_csv(output / "placeholder_feature_impact.csv")

    tables += independent_2025(probe, original, original_g, rebuilt, output)
    tables += sampled_2026(probe, dates, output)
    pd.DataFrame(tables).to_csv(output / "numerical_comparisons.csv", index=False)
    for path in all_files:
        hashes[path.relative_to(ROOT).as_posix()] = sha(path.read_bytes())
    archive_comparison = None
    if archive is not None:
        with zipfile.ZipFile(archive) as source:
            entries = {n for n in source.namelist() if not n.endswith("/")}
            raw = [name for name in hashes if name.startswith("data/") and name != "data/processed/f0.csv"]
            archive_comparison = {"name": archive.name, "sha256": sha(archive.read_bytes()), "entries": len(entries),
                                  "missing_expected_entries": sorted(set(raw) - entries),
                                  "unequal_entries": [n for n in raw if n in entries and sha(source.read(n)) != hashes[n]]}
    probe_meta = probe / "manifest.json"
    meta = {"original_2025_rows": len(older), "original_2025_stocks": older.stock_id.nunique(),
            "original_2025_stock_dates": older.date.nunique(), "original_2025_return_direction_mismatches": label_bad,
            "original_2025_category_match": all(rebuilt.loc[in_2025, c].equals(f0_disk.loc[f0_disk.date.dt.year.eq(2025), c])
                                                 for c in ("stock_id", "day_of_week")),
            "original_zip": archive_comparison, "live_source_probe": str(probe), "input_sha256": hashes,
            "source_probe_manifest_sha256": sha(probe_meta.read_bytes()) if probe_meta.is_file() else None,
            "definition_sha256": {name: sha((ROOT / name).read_bytes()) for name in
                                  ("shared/data_loader.py", "shared/features.py", "shared/updated_features.py")},
            "seconds": perf_counter() - started, "expanded_training_dataset_written": False}
    (output / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Audit tables saved to {output}; {meta['seconds']:.2f} seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "local/audit")
    parser.add_argument("--probe", type=Path, default=CACHE)
    parser.add_argument("--original-zip", type=Path)
    args = parser.parse_args()
    run(args.output, args.probe, args.original_zip)
