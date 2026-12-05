"""Reproduce the isolated 2026-11-26 TWSE and FinMind (OTC) supplement."""
import csv
import json
from pathlib import Path
import urllib.request
import urllib.parse

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/jianxuan_stage11_inputs"
DAY = "2026-11-26"
PREV = "SBLShortSalesPreviousDayBalance"
CUR = "SBLShortSalesCurrentDayBalance"


def cached(url, name):
    path = OUT / name
    if path.exists():
        return json.loads(path.read_bytes())
    with urllib.request.urlopen(url, timeout=30) as response:
        data = response.read()
    obj = json.loads(data)
    path.write_bytes(data)
    return obj


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    ids = set(map(str, json.loads((ROOT / "data/info.json").read_text())["Top100@Y"]))
    table = cached("https://www.twse.com.tw/rwd/zh/marginTrading/TWT93U?date=20261126&response=json",
                   "sbl_20261126.json")
    assert table["stat"] == "OK" and table["date"] == DAY.replace("-", "")
    assert table["groups"][2] == {"title": "借券賣出", "span": 6}
    assert table["fields"][8:13] == ["前日餘額", "當日賣出", "當日還券", "當日調整", "當日餘額"]
    rows = {r[0]: [int(r[i].replace(",", "")) for i in (8, 12)] for r in table["data"] if r[0] in ids}
    for sid in sorted(ids - rows.keys()):
        query = urllib.parse.urlencode(dict(dataset="TaiwanDailyShortSaleBalances", data_id=sid,
                                             start_date=DAY, end_date=DAY))
        response = cached("https://api.finmindtrade.com/api/v4/data?" + query, f"sbl_{sid}_20261126.json")
        assert response["status"] == 200 and len(response["data"]) == 1
        item = response["data"][0]
        assert item["stock_id"] == sid and item["date"] == DAY
        rows[sid] = [int(item[PREV]), int(item[CUR])]
    with (OUT / "sbl_supplement.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["stock_id", "date", PREV, CUR])
        writer.writerows((sid, DAY, *rows[sid]) for sid in sorted(ids))


if __name__ == "__main__":
    main()
