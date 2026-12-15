"""Fetch the bounded dated TX and MOPS inputs needed for the November replay."""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRACK = HERE.parent
for folder in (TRACK / "n1_mops", TRACK / "m1_lag"):
    sys.path.insert(0, str(folder))

from corpus import Acquisition, Query, load_universes
from retrospective_features import report_rows
from collect import dated_parameters
from sources import CONFIG, fetch, sha256, write_json

LOCAL = TRACK / "n1_mops" / "local" / "phase2_replay"
TX_START, TX_END = "2026-11-11", "2026-11-27"


def tx_archive(download=False):
    folder = LOCAL / "tx"
    path, manifest = folder / "replay.csv", folder / "manifest.json"
    if not path.exists() or not manifest.exists():
        if not download:
            raise FileNotFoundError("Run acquire_replay.py before preparing the replay")
        parameters = dated_parameters(TX_START)
        parameters["queryEndDate"] = dated_parameters(TX_END)["queryEndDate"]

        def inspect(file):
            rows = report_rows(file, "phase2_dated_TX")
            if any(not TX_START <= r["trade_date"] <= TX_END for r in rows):
                raise ValueError("Unexpected TX range")
            return {"rows": len(rows)}

        info = fetch(CONFIG["daily_endpoint"], parameters, path, CONFIG["live_or_dated_max_bytes"],
                     method="POST", referer=CONFIG["daily_form"], inspect=inspect,
                     log=lambda row: write_json(folder / f"attempt_{row['attempt']}.json", row))
        write_json(manifest, info)
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    if sha256(path) != meta["sha256"]:
        raise ValueError("Dated TX archive changed")
    return report_rows(path, "phase2_dated_TX"), meta


def mops_queries(ids):
    return [Query(stock, date(2026, 11, 11), date(2026, 11, 29)) for stock in ids]


def run():
    rows, _ = tx_archive(download=True)
    print(f"TX archive rows: {len(rows)}", flush=True)
    _, ids = load_universes()
    source = Acquisition(LOCAL / "mops")
    for idx, query in enumerate(mops_queries(ids), start=1):
        result = source.request(query, fetch=True)
        if result["http_status"] in {401, 403, 429}:
            raise RuntimeError("MOPS returned an access or rate-limit response. Requests stopped.")
        if idx % 10 == 0:
            print(f"MOPS checked {idx}/50 issuers", flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
