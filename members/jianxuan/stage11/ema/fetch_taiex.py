"""Cache TWSE monthly price-index OHLC and materialize a validated, date-limited series."""
import csv
from datetime import date, datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "results/jianxuan_stage11_ema_inputs"
END = date(2026, 11, 27)
BASE = "https://www.twse.com.tw/rwd/zh/TAIEX/MI_5MINS_HIST"


def validate(response, year, month):
    body = json.loads(response)
    if body["stat"] != "OK" or "發行量加權股價指數歷史資料" not in body["title"]:
        raise ValueError(body.get("stat"))
    if body["fields"] != ["日期", "開盤指數", "最高指數", "最低指數", "收盤指數"]:
        raise ValueError(body["fields"])
    rows = []
    for record in body["data"]:
        y, m, d = map(int, record[0].split("/"))
        session = date(y+1911, m, d)
        if (session.year, session.month) != (year, month):
            raise ValueError(record)
        o,h,l,c = [float(x.replace(",","")) for x in record[1:]]
        if not (0 < l <= min(o,c) <= max(o,c) <= h):
            raise ValueError(record)
        if session <= END:
            rows.append([session.isoformat(),o,h,l,c])
    if not rows:
        raise ValueError("Empty monthly report")
    return rows


def main():
    cache = OUT / "twse_monthly"
    cache.mkdir(parents=True,exist_ok=True)
    rows, sources = [], []
    for year in range(2019,2027):
        for month in range(1,13):
            if not (date(2019,12,1) <= date(year,month,1) <= END):
                continue
            key = f"{year}{month:02d}"
            url = f"{BASE}?date={key}01&response=json"
            path = cache / f"{key}.json"
            if path.exists():
                data = path.read_bytes()
                month_rows = validate(data,year,month)
            else:
                for attempt in range(3):
                    try:
                        with urlopen(url,timeout=20) as response:
                            data=response.read()
                        month_rows=validate(data,year,month)
                        break
                    except Exception:
                        if attempt==2:
                            raise
                        time.sleep(1 + attempt)
                path.write_bytes(data)
                time.sleep(.2)
            rows.extend(month_rows)
            sources.append(dict(month=key,url=url,sha256=hashlib.sha256(data).hexdigest(),
                                retrieved_utc=datetime.fromtimestamp(path.stat().st_mtime,timezone.utc).isoformat()))
            if month in (6,12):
                print(key, "complete", flush=True)
    sessions=[r[0] for r in rows]
    if sorted(set(sessions))!=sessions or sessions[-1]!=END.isoformat():
        raise ValueError("Nonmonotone or incomplete date coverage")
    for name, header, values in (("taiex",["date","open","high","low","close"],rows),
                                 ("taiex_manifest",list(sources[0]),[list(s.values()) for s in sources])):
        temp=OUT / f"{name}.tmp"
        with temp.open("w",newline="") as stream:
            writer=csv.writer(stream)
            writer.writerow(header)
            writer.writerows(values)
        temp.replace(OUT / f"{name}.csv")
    print(len(rows),sessions[0],sessions[-1])


if __name__=="__main__":
    main()
