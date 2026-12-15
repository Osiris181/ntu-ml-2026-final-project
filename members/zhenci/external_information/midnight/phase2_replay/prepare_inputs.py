"""Build date-specific replay features. This stage fits no models and scores no outcomes."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from acquire_replay import LOCAL, TRACK, mops_queries, tx_archive
from build_mops import COUNT, AVAILABLE, append_sentiment, build_windows, days, resolve_events
from corpus import Acquisition, write_json
from retrospective_features import ROOT, EXTRA, feature_record, index_reports, month_for, pick, plan, preceding
from calendar_data import read_expirations
from collector import PILOT

sys.path.insert(0, str(TRACK / "combined"))
from common import digest, read_json
from experiment import MATRIX
from shared.data_loader import KEYS, load_global, load_metadata
from shared.features import build_f0_dataset
from shared.submission import load_submission_template
from shared.updated_features import load_updated_market

SCHEDULE = (*pd.date_range("2026-11-16", "2026-11-20").strftime("%Y-%m-%d"),
            *pd.date_range("2026-11-23", "2026-11-27").strftime("%Y-%m-%d"), "2026-11-30")
UPDATE = ROOT / "updated_data_29_nov" / "data"
DEFAULT_INPUTS = LOCAL / "inputs"
TEMPLATES = (ROOT / "sample_submission_2026-11-18.csv", *(
    ROOT / f"updated_data_{day}_Nov" / "sample_submission (3).csv" for day in (21, 23, 24)))


def official_keys(target_ids, template_dir=None):
    listed = {}
    extra = sorted(template_dir.glob("*.csv")) if template_dir else []
    for path in (*TEMPLATES, *extra):
        if not path.is_file():
            continue
        ids, dates = load_submission_template(path, target_ids)
        if len(dates) != 1 or dates[0] not in SCHEDULE:
            raise ValueError(f"Unexpected Phase 2 template: {path}")
        if dates[0] in listed and ids != listed[dates[0]][0]:
            raise ValueError(f"Conflicting official order for {dates[0]}")
        listed[dates[0]] = ids, path
    keys, coverage = [], []
    for day in SCHEDULE:
        ids, path = listed.get(day, (target_ids, None))
        keys.extend({"stock_id": stock, "date": pd.Timestamp(day), "template_position": position,
                     "key_basis": "official_template" if path else "roster_proxy"}
                    for position, stock in enumerate(ids))
        coverage.append({"date": day, "key_basis": "official_template" if path else "roster_proxy",
                         "template": str(path.relative_to(ROOT) if path and path.is_relative_to(ROOT) else path or ""),
                         "template_sha256": digest(path) if path else ""})
    return pd.DataFrame(keys), coverage


def f0_as_of(stock, global_data, keys, target, previous_day):
    """Materialize one target date with blank stock rows and a strict-date input slice."""
    target = pd.Timestamp(target)
    key_frame = keys.loc[:, KEYS].reset_index(drop=True)
    history = stock.loc[stock["date"].lt(target)]
    prior_prices = history.loc[history["date"].eq(pd.Timestamp(previous_day)) & history["stock_id"].isin(keys.stock_id),
                               ["etl:adj_open", "etl:adj_close"]].to_numpy()
    if prior_prices.shape != (50, 2) or not (np.isfinite(prior_prices) & (prior_prices > 0)).all():
        raise ValueError(f"Prior stock prices incomplete for {target.date()}")
    globals_before = global_data.loc[global_data["date"].lt(target)]
    features = build_f0_dataset(pd.concat([history, key_frame], ignore_index=True), globals_before)
    values = key_frame.merge(features, on=KEYS, how="left", validate="one_to_one", indicator=True)
    if not values["_merge"].eq("both").all():
        raise ValueError("F0 reconstruction changed daily keys")
    sources = (history.loc[history.stock_id.isin(keys.stock_id), KEYS]
               .sort_values(["stock_id", "date"]).groupby("stock_id").tail(2))
    t1 = sources.groupby("stock_id")["date"].max().rename("stock_t1")
    t2 = sources.groupby("stock_id")["date"].min().rename("stock_t2")
    provenance = key_frame.join(t1, on="stock_id").join(t2, on="stock_id")
    for symbol in ("^VIX", "^IXIC", "^GSPC", "^TWII"):
        candidates = globals_before.loc[globals_before[symbol].notna(), "date"]
        latest = candidates.max()
        provenance[symbol + "_source_date"] = latest if target - latest <= pd.Timedelta(days=5) else pd.NaT
    return values.drop(columns="_merge"), provenance


def tx_features(rows):
    indexed, listings = index_reports(rows)
    calendar = sorted(listings)
    expected = pd.bdate_range("2026-11-11", "2026-11-27").strftime("%Y-%m-%d").tolist()
    if calendar != expected:
        raise ValueError("Dated TX regular-session calendar disagrees with the verified November range")
    expirations = read_expirations(PILOT)
    # December monthly TX remains unexpired for all November selectors.
    expirations["202612"] = "2026-12-16"
    data, prior = [], {}
    for day in SCHEDULE:
        lag = preceding(day, calendar)
        selector = preceding(lag, calendar)
        month = month_for(selector, expirations)
        selection = plan(day, sorted(set(calendar) | {day}), month)
        status, row = pick(indexed[lag], lag, month) if month in listings[selector] else ("unverified_listing", None)
        data.append(feature_record(selection, row, status))
        prior[day] = lag
    return pd.DataFrame(data), prior


def disclosures(keys, ids):
    source = Acquisition(LOCAL / "mops")
    empty_check = read_json(MATRIX / "build_manifest.json")["explicit_empty_query_check"]["calibrated"]
    coverage, events, meta = {}, [], []
    for query in mops_queries(ids):
        result = source.request(query)
        state = result["status"] if result else "not_acquired"
        known = state == "returned" or (state == "source_no_match" and empty_check)
        for day in days(query.start, query.end):
            coverage[query.stock_id, day] = known
        if result:
            events.extend(result["events"])
        meta.append({"stock_id": query.stock_id, "status": state, "complete_proxy": known,
                     "start": query.start, "end": query.end, **{k: result.get(k) if result else None
                     for k in ("response_sha256", "source", "receipt_utc", "rows")}})
    resolved, unresolved, _, _ = resolve_events(events)
    freq, occupied, titles = build_windows(keys[KEYS], coverage, resolved, unresolved)
    sys.path.insert(0, str(TRACK / "n2_mops"))
    from sentiment import Classifier
    classifier = Classifier()
    archival = read_json(MATRIX / "sentiment_manifest.json")
    if classifier.signature != archival["signature"]:
        raise ValueError("Phase 2 sentiment settings differ from training")
    probabilities = classifier.infer(list(titles.values()), TRACK / "n1_mops" / "local" / "sentiment_cache")
    combined, status = append_sentiment(freq, occupied, probabilities)
    return combined, pd.DataFrame(meta), pd.DataFrame(status), classifier.signature


def adjustment_audit(stock, universe, update):
    checks = []
    for folder in sorted(ROOT.glob("updated_data_*")):
        path = folder / "data"
        if path == update or not (path / "market").is_dir():
            continue
        existing = load_updated_market(path, universe)
        cols = ["etl:adj_open", "etl:adj_close"]
        paired = existing[[*KEYS, *cols]].merge(stock[[*KEYS, *cols]], on=KEYS, suffixes=("_earlier", "_replay"))
        for suffix in cols:
            paired[suffix] = ~np.isclose(paired[suffix + "_earlier"], paired[suffix + "_replay"],
                                        atol=1e-10, rtol=1e-12, equal_nan=True)
        checks.append({"bundle": folder.name, "overlap": len(paired),
                       "adjusted_price_changes": int(paired[cols].any(axis=1).sum())})
    return checks


def run(output, update, templates):
    if output.exists():
        raise FileExistsError(output)
    ids, universe = load_metadata(ROOT / "data")
    keys, sessions = official_keys(ids, templates)
    stock = load_updated_market(update, universe)
    global_data = load_global(update)
    archive, tx_meta = tx_archive()
    tx, previous = tx_features(archive)
    frames, provenance = [], []
    for session in sessions:
        day = session["date"]
        f0, source = f0_as_of(stock, global_data, keys.loc[keys["date"].eq(day)], day, previous[day])
        frames.append(f0)
        provenance.append(source)
        session.update(previous_stock_date=previous[day], f0_keys=len(f0),
                       f0_missing_cells=int(f0.isna().sum().sum()))
    mops, sources, sentiment, signature = disclosures(keys, ids)
    for session in sessions:
        day = session["date"]
        one = mops.loc[mops["date"].eq(day)]
        session["tx_available"] = int(tx.loc[tx["date"].eq(day), EXTRA[-1]].item()) == 0
        for count, avail in zip(COUNT, AVAILABLE):
            session[count + "_observed"] = int(one[count].notna().sum())
            session[avail] = int(one[avail].sum())
    output.mkdir(parents=True)
    for name, data in {"f0": pd.concat(frames), "f0_provenance": pd.concat(provenance), "keys": keys, "tx": tx,
                       "mops": mops, "mops_provenance": sources, "sentiment_coverage": sentiment,
                       "session_coverage": pd.DataFrame(sessions)}.items():
        data.to_csv(output / f"{name}.csv", index=False)
    write_json(output / "manifest.json", {
        "availability": "retrospective_date_specific_archive_with_unverified_versions",
        "external_cutoff_taipei": "exclusive 00:00", "sessions": list(SCHEDULE),
        "market_and_global_bundle": str(update),
        "input_hashes": {str(path.relative_to(update)): digest(path)
                         for path in [*sorted((update / "market").glob("*.csv")), update / "global/global_data.csv"]},
        "tx_archive": {k: tx_meta.get(k) for k in ("sha256", "receipt_utc", "url", "parameters", "rows")},
        "sentiment_signature": signature, "sentiment_initial_release": "2023-07-12",
        "released_before_every_replay_date": True, "training_corpus_cutoff_verified": False,
        "overlap_price_checks": adjustment_audit(stock, universe, update),
    })
    print(f"Replay inputs: {len(keys)} keys across {len(SCHEDULE)} fixed dates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_INPUTS)
    parser.add_argument("--update", type=Path, default=UPDATE)
    parser.add_argument("--templates", type=Path, help="Optional folder of additional official dated templates")
    args = parser.parse_args()
    run(args.output, args.update, args.templates)
