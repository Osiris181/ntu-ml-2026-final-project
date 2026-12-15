"""Cache a bounded, credential-free sample of independent data sources."""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
CACHE = HERE / "local/probe"
FINMIND = "https://api.finmindtrade.com/api/v4/data"
STOCKS = ("2330", "2454", "6488", "3293")
START, END = "2025-03-01", "2025-06-30"
DATASETS = {"price": "TaiwanStockPrice", "institutional": "TaiwanStockInstitutionalInvestorsBuySell",
            "ownership": "TaiwanStockShareholding"}
LIMIT = 2_500_000


def fm(dataset, stock, start, end):
    parameters = {"dataset": dataset, "data_id": stock, "start_date": start, "end_date": end}
    return f"{FINMIND}?{urlencode(parameters)}"


def sources():
    for stock in STOCKS:
        for file, dataset in DATASETS.items():
            yield f"{stock}_{file}.json", fm(dataset, stock, START, END)
        yield f"{stock}_price_2026.json", fm(DATASETS["price"], stock, "2026-01-01", "2026-10-31")
    yield "taiex.json", fm(DATASETS["price"], "TAIEX", START, END)
    yield "twse_2330_202610.json", "https://www.twse.com.tw/rwd/en/afterTrading/STOCK_DAY?date=20261001&stockNo=2330&response=json"
    yield "twse_holidays_2026.json", "https://www.twse.com.tw/rwd/en/holidaySchedule/holidaySchedule?queryYear=115&response=json"
    yield "vix.csv", "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
    fred = "https://fred.stlouisfed.org/graph/fredgraph.csv"
    for series in ("NASDAQCOM", "SP500"):
        yield f"{series}.csv", f"{fred}?{urlencode({'id': series, 'cosd': START, 'coed': END})}"


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    entries = {}
    for file, url in sources():
        start = perf_counter()
        entry = {"url": url, "requested_utc": datetime.now(UTC).isoformat()}
        try:
            with urlopen(Request(url, headers={"User-Agent": "NTU research data compatibility probe/1.0"}), timeout=12) as source:
                entry.update(http=source.status, last_modified=source.headers.get("Last-Modified"))
                contents = source.read(LIMIT + 1)
            if len(contents) > LIMIT:
                raise ValueError("Response limit was reached")
            entry.update(bytes=len(contents), sha256=hashlib.sha256(contents).hexdigest())
            (output / file).write_bytes(contents)
            if file.endswith(".json"):
                body = json.loads(contents)
                entry.update(source_status=body.get("status", body.get("stat")), data_rows=len(body.get("data") or []),
                             message=body.get("msg"))
        except HTTPError as error:
            entry.update(http=error.code, error=str(error))
        except (TimeoutError, URLError, OSError, ValueError) as error:
            entry["error"] = str(error)
        entry.update(received_utc=datetime.now(UTC).isoformat(), seconds=perf_counter() - start)
        entries[file] = entry
        print(file, entry.get("http"), entry.get("data_rows", entry.get("bytes")), entry.get("error", ""), flush=True)
    (output / "manifest.json").write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CACHE)
    run(parser.parse_args().output)
