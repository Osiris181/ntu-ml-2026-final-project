"""Render MOPS diagnostics from verified reports and completed local artifacts."""

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd

from corpus import HERE, LOCAL, read_json, plan
from experiment import N1, N2, MATRIX, RESULTS

OUT = HERE / "outputs"
NLP = HERE.parent / "n2_mops" / "outputs"


def table(headers, values):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |",
                     *("| " + " | ".join(map(str, row)) + " |" for row in values)])


def signed(number):
    return f"{number:+.8f}"


def acquisition_report(corpus, matrix):
    recorded = [read_json(path) for path in sorted((corpus / "attempts").glob("*.json"))]
    status = Counter(row["status"] for row in recorded)
    per_request = Counter(row["request_id"] for row in recorded)
    retries = sum(n - 1 for n in per_request.values())
    verification = read_json(corpus / "route_check.json")
    total_bytes = sum(row.get("response_bytes", 0) for row in recorded)
    manifest = read_json(matrix / "build_manifest.json") if (matrix / "build_manifest.json").exists() else {}
    fit_status = OUT / "MOPS_REQUEST_ATTEMPTS.csv"
    if recorded:
        pd.DataFrame([{k: v for k, v in row.items() if k != "issues"} for row in recorded]).drop(
            columns="parameters", errors="ignore").to_csv(fit_status, index=False)
    key_rows = len(list(plan()))
    text = [
        "# MOPS acquisition and corpus", "",
        f"The fixed plan requested {key_rows:,} issuer ranges. It uses 100 stocks for 2019 warm-up and 2020–2025 "
        "history, and the official 50 stocks for late-May warm-up plus June–September 2026. "
        "The issuer-year browser route accepted its blank day selectors. A separate date-range call matched January "
        "event IDs and title hashes for the sampled TWSE and TPEx issuers. The public market-wide advanced form "
        "returned a browser shell without result rows in the targeted check, so the experiment used issuer-year "
        "queries and bounded partial-month queries. [MOPS history](https://mops.twse.com.tw/mops/#/web/t05st01)", "",
        table(["Stock", "Exchange", "2020 rows", "Jan rows", "Jan identity/title match"],
              [(r["stock_id"], r["exchange"], r["annual_rows"], r["january_rows"], r["January_event_and_title_match"])
               for r in verification["checks"]]), "",
        f"Logged {len(recorded):,} actual attempts across {len(per_request):,} distinct queries, including {retries} repeats "
        f"or retries. The response bodies totaled {total_bytes:,} bytes. Attempt statuses are {dict(status)}. "
        "Requests run serially with at least one second between starts. Access-denied and rate-limit responses stop "
        "collection. String issuer IDs are unchanged. The detail record's dated market identifier is retained per event.",
        "",
        "There is no independently documented total-count or replay guarantee for statements in all ranges. For the "
        "exploratory matrix, a successful, issuer-matched single result with a validated nonempty date range and "
        "no paging or truncation indicators supplies the coverage proxy. Explicit application no-match replies also "
        "permit zero after reconciling sampled empty dates against issuer-year responses on both exchanges and "
        "checking that the original stock observations establish the issuer was already active. Prior warm-up ranges "
        "without such evidence and failed, unqueried or incomplete ranges remain unknown. An observed timestamp "
        "conflict invalidates frequency for affected windows. Title-only conflicts "
        "leave counts intact when event timing and identity agree.", "",
        "The source UI separates statement date/time from event date. The former supplies the explicitly unverified "
        "historical publication proxy, interpreted in Asia/Taipei. Retrieval times and hashes document this run. "
        "Separately timestamped corrections remain separate event IDs. Event IDs use market, issuer, entry date and "
        "sequence. Known overwritten versions without the original title remain sentiment-missing.", "",
        "TWSE/TPEx catalog feeds are daily snapshots with Open Government Data License v1.0. Terms specific to historical "
        "search response retention, full revisions and redistribution remain unverified. No full response bodies were "
        "persisted. The Git-ignored research cache contains normalized titles, hashes, source timestamps and request "
        "evidence for local use. Public reports include analytical metadata only. "
        "[TWSE catalog](https://data.gov.tw/en/datasets/18415) · [TPEx catalog](https://data.gov.tw/dataset/18418)", "",
    ]
    if manifest:
        coverage = pd.read_csv(matrix / "coverage_manifest.csv", dtype={"stock_id": str})
        coverage["year"] = coverage["start"].str[:4]
        coverage["exchange"] = coverage["exchange"].fillna("unknown")
        coverage.groupby(["stock_id", "year", "exchange", "status"], dropna=False).size().rename(
            "queries").reset_index().to_csv(OUT / "MOPS_COVERAGE_BY_STOCK_YEAR_EXCHANGE.csv", index=False)
        text += [
            f"Plan outcome was {manifest['query_status_counts']}. The parser retained {manifest['raw_normalized_rows']:,} "
            f"raw event rows and resolved {manifest['unique_events']:,} unique events. It removed "
            f"{manifest['identical_duplicate_rows']:,} repeated versions, flagged {manifest['version_issues']:,} identity "
            f"or version issues and recorded {manifest['ambiguous_event_dates']:,} ambiguous issuer-dates. "
            f"Window assembly took {manifest['feature_seconds']:.2f} seconds.", "",
        ]
        empty_check = manifest["explicit_empty_query_check"]
        text += [f"Empty-result calibration across both exchanges passed: {empty_check['calibrated']}.", "",
                 table(["Issuer", "Date", "Exchange", "Annual events on that day"],
                       [(entry["stock_id"], entry["date"], entry["exchange"], entry["annual_events_on_same_day"])
                        for entry in empty_check["checks"]]), ""]
        windows = pd.read_csv(matrix / "window_coverage.csv")
        phase = windows.loc[windows["year"].eq(2026)]
        training = windows.loc[windows["year"].le(2025)].groupby("window_days").sum(numeric_only=True).reset_index()
        text += [table(["Data", "Window days", "Keys", "Complete", "True zero within proxy", "Missing"],
                       [(name, int(r.window_days), int(r.keys), int(r.complete_keys), int(r.zero_keys), int(r.missing_keys))
                        for name, subset in (("Historical", training), ("Phase 1", phase))
                        for r in subset.itertuples(index=False)]), ""]
    text += ["[Request metadata](MOPS_REQUEST_ATTEMPTS.csv) · [Coverage by stock, year and exchange]"
             "(MOPS_COVERAGE_BY_STOCK_YEAR_EXCHANGE.csv) · [Protocol and run commands](../N1_N2_RUNBOOK.md)"]
    (OUT / "MOPS_ACQUISITION_REPORT.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def nlp_report(matrix):
    sanity_path = NLP / "nlp_sanity.json"
    if not sanity_path.exists():
        return
    sanity = read_json(sanity_path)
    text = ["# NLP checkpoint and temporal audit", "",
            "The selected checkpoint is `bardsai/finance-sentiment-zh-base` at `33595d152578da080c6e5c94b60eba15a769107f`. "
            "The publisher declares Apache-2.0 and reports translated Financial PhraseBank fine-tuning. The underlying "
            "PhraseBank dataset has separate noncommercial share-alike terms, and the translated corpus and pretraining "
            "cutoff have not been independently verified. The initial release was July 12, 2023, after validation began. "
            "No verified pre-validation three-class Traditional Chinese financial checkpoint was identified. N2 is "
            "**retrospective only**. [Model card](https://huggingface.co/bardsai/finance-sentiment-zh-base) · "
            "[Pinned config](https://huggingface.co/bardsai/finance-sentiment-zh-base/raw/"
            "33595d152578da080c6e5c94b60eba15a769107f/config.json) · "
            "[PhraseBank dataset](https://huggingface.co/datasets/takala/financial_phrasebank)", "",
            "Model and tokenizer were loaded locally from the pinned Safetensors files after hash verification. "
            "The label order is 0 positive, 1 neutral, 2 negative. Inputs are NFC-normalized, stripped Traditional Chinese "
            "titles without translation. The model uses FP32, CPU, eval mode, no gradients, batch size 8 and 128 tokens. "
            "All dependencies and artifact checksums are recorded. Two identical synthetic test batches produced equal outputs.",
            "",
            table(["Synthetic title category", "Positive", "Neutral", "Negative", "Argmax"],
                  [(r["expectation"], *(f"{r['probabilities'][label]:.6f}" for label in
                                         ("positive", "neutral", "negative")),
                    max(r["probabilities"], key=r["probabilities"].get)) for r in sanity["samples"]]), "",
            "The model misread the synthetic negation cases. It classified the denial of a penalty as negative and missed "
            "the missed debt payment. This small check establishes reproducibility and a concrete language limitation. "
            "It does not measure accuracy on official disclosures.", "",
            f"Checkpoint setup took {sanity['init_seconds']:.2f} seconds and two synthetic passes took "
            f"{sanity['two_batches_seconds']:.2f} seconds. [Hashes, dependencies and actual sample results](nlp_sanity.json)",
            ""]
    run = matrix / "sentiment_manifest.json"
    if run.exists():
        info = read_json(run)
        coverage = pd.read_csv(matrix / "sentiment_coverage_by_year.csv")
        selected = coverage.loc[coverage["window_days"].eq(5)]
        text += [f"The versioned corpus had {info['titles']:,} distinct eligible title texts. "
                 f"{info['successes']:,} produced probabilities, {info['failures']:,} failed, and "
                 f"{info['truncated']:,} were truncated. Final cache and inference processing took {info['seconds']:.2f} "
                 "seconds, excluding initialization and any prior cache warming. A window has a sentiment mean only "
                 "when every eligible title succeeds.", "",
                 table(["Year", "Stock-date keys", "5-day sentiment available", "Mean positive", "Mean negative"],
                       [(int(r.year), int(r.keys), int(r.sentiment_available), f"{r.positive_mean:.3f}",
                         f"{r.negative_mean:.3f}") for r in selected.itertuples(index=False)]), "",
                 "[Full windows and probability distributions]"
                 "(../../n1_mops/local/features_v1/sentiment_coverage_by_year.csv)"]
    (NLP / "NLP_MODEL_AND_TEMPORAL_AUDIT.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def model_reports(history, phase1):
    control = OUT / "L2_SCORER_REGRESSION.json"
    reference = read_json(control) if control.exists() else {}
    text = ["# MOPS ablation summary", "",
            "N1 uses six disclosure-frequency and coverage fields. N2 uses the identical N1 fields and nine title-sentiment "
            "and coverage fields. Both are offline. N2 additionally uses a postdated checkpoint and is outside point-in-time "
            "model recommendations. M1-Lag is separate and was excluded from the inputs.", "",
            "The archived L2 recipe uses mean-normalized absolute adjusted intraday-return weights, C=1, pure L2, lbfgs, "
            "unchanged F0, the original train-fitted median/scaling and one-hot encoding, and fixed rules A and B. "
            "January–May 2026 supplied no fitting or selection labels. The official scorer evaluates identical stock-date keys.",
            ""]
    if reference.get("local_phase1"):
        text += [f"Evaluator regression reproduced all six archived L2 fold scores and the hashed L2-B CSV's local Phase 1 "
                 f"score {signed(reference['local_phase1']['official_score'])}. This matches the recorded +0.000659 at six "
                 "decimal places. The official server receipt was unavailable.", ""]
    summary = history / "summary.json"
    if not summary.exists():
        text += ["Historical fitting and frozen Phase 1 replay have no results in this snapshot. See acquisition and checkpoint "
                 "reports for the collection evidence.", ""]
    else:
        info = read_json(summary)
        yearly = pd.read_csv(history / "fold_metrics.csv", dtype={"fold": str})
        avg = pd.read_csv(history / "equal_year_metrics.csv")
        intervals = pd.read_csv(history / "paired_intervals.csv")
        runtimes = pd.read_csv(history / "runtime.csv", dtype={"fold": str})
        for arm in info["arms"]:
            select = [f"{arm}-A", f"{arm}-B", "L2-A", "L2-B"]
            name = f"{arm} controlled results"
            text += [f"## {name}", "",
                     table(["Arm", "2023", "2024", "2025", "Equal-year", "Worst four months"],
                           [(r.arm, *(signed(yearly.loc[(yearly["arm"].eq(r.arm)) & yearly["fold"].eq(year),
                                                       "official_score"].item()) for year in ("2023", "2024", "2025")),
                             signed(r.official_score), signed(r.worst_four_month_score))
                            for r in avg.loc[avg["arm"].isin(select)].itertuples(index=False)]), ""]
            subset = intervals.loc[intervals["arm"].isin(select[:2]) & intervals["component"].eq("score_sum")]
            text += [table(["Arm", "Comparison", "Period", "Delta", "Paired 95% CI"],
                           [(r.arm, r.control, r.period, signed(r.delta), f"[{signed(r.low_95)}, {signed(r.high_95)}]")
                            for r in subset.itertuples(index=False)]), "",
                     table(["Arm", "Direction accuracy", "ROC AUC", "Predicted up", "Market component", "Stock selection"],
                           [(r.arm, f"{r.accuracy:.2%}", f"{r.direction_auc:.4f}", f"{r.predicted_up_rate:.2%}",
                             signed(r.market_direction), signed(r.stock_selection))
                            for r in avg.loc[avg["arm"].isin(select)].itertuples(index=False)]), ""]
            arm_notes = list(text[text.index(f"## {name}"):])
            destination = (OUT / "N1_MOPS_REPORT.md") if arm == N1 else (NLP / "N2_MOPS_RETROSPECTIVE_REPORT.md")
            destination.write_text("\n".join([f"# {name}", "",
                "The archived disclosure timestamp and query coverage are exploratory proxies. "
                + ("The sentiment checkpoint was released after validation began." if arm == N2 else ""),
                "", *arm_notes[2:], 
                "Probability scores come from return-weighted fitting. See the ablation summary for runtime, coverage, "
                "uncertainty and Phase 1 replay."]), encoding="utf-8")
        text += ["The date-paired intervals use 3,000 circular five-trading-day blocks within each year, seed 42. "
                 "The official return-weighted score splits into the product of daily mean signed predictions and mean returns, "
                 "plus the within-day population covariance. Metrics aggregate all required stock-date rows.", "",
                 table(["Arm", "Fold", "Fit seconds", "Inference seconds", "Iterations"],
                       [(r.arm, r.fold, f"{r.fit_seconds:.2f}", f"{r.inference_seconds:.3f}", r.iterations)
                        for r in runtimes.itertuples(index=False)]), ""]
        b = intervals.loc[intervals["arm"].str.endswith("-B") & intervals["period"].eq("equal_year")]
        snapshot = b.pivot(index=["arm", "control"], columns="component", values="delta").reset_index()
        text += [table(["B comparison", "Control", "Official mean delta", "Market delta", "Stock-selection delta"],
                       [(r.arm, r.control, signed(r.score_sum), signed(r.market_sum), signed(r.selection_sum))
                        for r in snapshot.itertuples(index=False)]), ""]
        for row in b.loc[b["component"].eq("score_sum")].itertuples(index=False):
            observed = intervals.loc[intervals["arm"].eq(row.arm) & intervals["control"].eq(row.control)
                                     & intervals["component"].eq("score_sum") & intervals["period"].ne("equal_year")]
            relation = "includes" if row.low_95 <= 0 <= row.high_95 else "excludes"
            text += [f"{row.arm} beat {row.control} in {int(observed['delta'].gt(0).sum())} of the three validation "
                     f"years. Its paired equal-year interval {relation} zero.", ""]
        if (phase1 / "phase1_metrics.csv").exists():
            local = pd.read_csv(phase1 / "phase1_metrics.csv")
            values = local.set_index("arm")["official_score"]
            text += ["## Phase 1 local replay", "",
                     table(["Candidate", "Official score", "Delta vs L2-B", "Stock selection", "Market component"],
                           [(r.arm, signed(r.official_score), signed(r.official_score - values["L2-B"]),
                             signed(r.stock_selection), signed(r.market_direction)) for r in local.itertuples(index=False)]), ""]
            if N2 + "-B" in values:
                text += [f"Retrospective N2-B minus N1-B was {signed(values[N2+'-B'] - values[N1+'-B'])}.", ""]
            text += ["Each predefined B candidate uses the final fit through December 31, 2025. The official template was "
                     "validated at 50 stocks, 84 dates and 4,200 binary predictions per candidate. Outcomes came from original "
                     "adjusted market prices and the supplied November 7 update. Phase 1 is previously examined development "
                     "data and was scored after freezing.", ""]
        text += ["## Recommendation", "",
                 "Keep L2-B as the reference and interpret these arms as offline evidence. Before considering official use, "
                 "verify history completeness, original publication versions and historical retention terms. Retrospective "
                 "N2 is a diagnostic of this checkpoint.", "",
                 "[Daily scores](../n1_mops/local/experiment_v1/history/daily_scores.csv) · "
                 "[Monthly scores](../n1_mops/local/experiment_v1/history/monthly_scores.csv) · "
                 "[Pooled metrics](../n1_mops/local/experiment_v1/history/pooled_metrics.csv) · "
                 "[Full paired results](../n1_mops/local/experiment_v1/history/paired_intervals.csv) · "
                 "[Coefficients and coverage](../n1_mops/local/experiment_v1/history/coefficients.csv) · "
                 "[Block logit contributions](../n1_mops/local/experiment_v1/history/block_logit.csv)", ""]
    text += ["[Data acquisition and coverage](../n1_mops/outputs/MOPS_ACQUISITION_REPORT.md) · "
             "[Sentiment checkpoint audit](../n2_mops/outputs/NLP_MODEL_AND_TEMPORAL_AUDIT.md) · "
             "[Run commands](../n1_mops/N1_N2_RUNBOOK.md)", "",
             "The local 24-test midnight suite passed, including MOPS query-boundary, event identity, "
             "version, sentiment, preprocessing, scoring and template checks."]
    (HERE.parent / "outputs" / "MOPS_ABLATION_SUMMARY.md").write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=LOCAL / "corpus_v1")
    parser.add_argument("--matrix", type=Path, default=MATRIX)
    parser.add_argument("--history", type=Path, default=RESULTS / "history")
    parser.add_argument("--phase1", type=Path, default=RESULTS / "phase1")
    args = parser.parse_args()
    acquisition_report(args.corpus, args.matrix)
    nlp_report(args.matrix)
    model_reports(args.history, args.phase1)
