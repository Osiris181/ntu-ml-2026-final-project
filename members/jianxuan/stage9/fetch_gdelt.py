"""Download GDELT DOC 2.0 daily news tone and article counts per company (English-name query).

    uv run python -m members.jianxuan.stage9.fetch_gdelt     # about 25 min (GDELT asks for <= 1 request / 5 s)
    -> data_finmind/gdelt.csv  (stock_id, date [UTC day], tone, volume)

GDELT searches English text (non-English articles are machine-translated), so each stock is queried by its
English company name; the queries are fixed below, written before seeing any result. Coverage of small
companies is sparse. A UTC day d ends at 08:00 Taiwan time on d+1, so day t-1 is complete before 09:00 on t.
Re-running resumes: stocks already in the file are skipped.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUT = PROJECT_ROOT / "data_finmind/gdelt.csv"
URL = "https://api.gdeltproject.org/api/v2/doc/doc"
QUERIES = {
    "2330": "TSMC", "2317": "(Foxconn OR \"Hon Hai\")", "2454": "MediaTek", "2308": "\"Delta Electronics\"",
    "2881": "\"Fubon Financial\"", "2882": "\"Cathay Financial\"", "2382": "\"Quanta Computer\"",
    "2412": "\"Chunghwa Telecom\"", "2891": "CTBC", "3711": "\"ASE Technology\"", "2886": "\"Mega Financial\"",
    "2303": "\"United Microelectronics\"", "6669": "Wiwynn", "2884": "\"E.SUN Financial\"", "2357": "(Asus OR Asustek)",
    "2345": "\"Accton Technology\"", "1216": "\"Uni-President\"", "2885": "Yuanta", "2603": "\"Evergreen Marine\"",
    "3045": "\"Taiwan Mobile\"", "2892": "\"First Financial Holding\"", "2880": "\"Hua Nan Financial\"",
    "6505": "\"Formosa Petrochemical\"", "5880": "\"Taiwan Cooperative\"", "3231": "Wistron",
    "3017": "\"Asia Vital Components\"", "2383": "\"Elite Material\"", "2207": "\"Hotai Motor\"", "2327": "Yageo",
    "4904": "\"Far EasTone\"", "2002": "\"China Steel\"", "3008": "Largan", "2890": "SinoPac",
    "2883": "(\"KGI Financial\" OR \"China Development Financial\")", "1303": "\"Nan Ya Plastics\"", "2301": "\"Lite-On\"",
    "2395": "Advantech", "3034": "Novatek", "2379": "Realtek", "8069": "\"E Ink\"", "2887": "\"Taishin Financial\"",
    "2912": "\"President Chain Store\"", "3661": "Alchip", "2059": "\"King Slide\"", "3653": "Jentech",
    "1301": "\"Formosa Plastics\"", "2615": "\"Wan Hai\"", "3293": "\"International Games System\"",
    "2609": "\"Yang Ming\"", "5871": "Chailease", "2801": "\"Chang Hwa Bank\"", "2618": "\"EVA Air\"",
    "4938": "Pegatron", "6223": "\"MPI Corporation\"", "5876": "\"Shanghai Commercial and Savings Bank\"",
    "1101": "\"Taiwan Cement\"", "2408": "\"Nanya Technology\"", "3037": "Unimicron", "2360": "\"Chroma ATE\"",
    "6446": "PharmaEssentia", "8046": "\"Nan Ya PCB\"", "3443": "\"Global Unichip\"", "2376": "Gigabyte",
    "3529": "eMemory", "1590": "Airtac", "6488": "GlobalWafers", "1519": "\"Fortune Electric\"",
    "5347": "\"Vanguard International Semiconductor\"", "3665": "Bizlink", "5274": "ASPEED", "2368": "\"Gold Circuit\"",
    "2449": "\"King Yuan Electronics\"", "1326": "\"Formosa Chemicals\"", "1402": "\"Far Eastern New Century\"",
    "3533": "Lotes", "2356": "Inventec", "2633": "\"Taiwan High Speed Rail\"", "3036": "\"WT Microelectronics\"",
    "1504": "\"TECO Electric\"", "1102": "\"Asia Cement\"", "2834": "\"Taiwan Business Bank\"", "2324": "Compal",
    "2105": "(\"Cheng Shin\" OR Maxxis)", "8299": "Phison", "2474": "\"Catcher Technology\"", "2610": "\"China Airlines\"",
    "3044": "\"Tripod Technology\"", "2404": "\"United Integrated Services\"", "6415": "Silergy", "5269": "ASMedia",
    "2344": "Winbond", "4958": "\"Zhen Ding\"", "9910": "\"Feng Tay\"", "8464": "\"Nien Made\"",
    "1476": "\"Eclat Textile\"", "2377": "\"Micro-Star\"", "2812": "\"Taichung Commercial Bank\"",
    "6409": "\"Voltronic Power\"", "3702": "\"WPG Holdings\"", "6274": "\"Taiwan Union Technology\"",
}


def timeline(query: str, mode: str) -> dict[str, float]:
    params = urllib.parse.urlencode({"query": query, "mode": mode, "startdatetime": "20191101000000",
                                     "enddatetime": "20261119000000", "format": "json"})
    for attempt in range(8):
        time.sleep(6)
        try:
            with urllib.request.urlopen(f"{URL}?{params}", timeout=120) as response:
                text = response.read().decode()
            body = json.loads(text)
            series = body.get("timeline") or [{"data": []}]
            return {d["date"][:8]: d["value"] for d in series[0]["data"]}
        except Exception as error:                    # rate-limit notice is plain text -> JSON error
            print(f"  {query} {mode}: {str(error)[:80]}; retry", flush=True)
            time.sleep(20 * (attempt + 1))
    raise RuntimeError(f"GDELT failed: {query} {mode}")


def main() -> None:
    done = set()
    if OUT.exists():
        done = {line.split(",")[0] for line in OUT.read_text().splitlines()[1:]}
    else:
        OUT.write_text("stock_id,date,tone,volume\n")
    for i, (stock, query) in enumerate(QUERIES.items(), 1):
        if stock in done:
            continue
        tone, volume = timeline(query, "timelinetone"), timeline(query, "timelinevolraw")
        with OUT.open("a") as f:
            for day in sorted(set(tone) | set(volume)):
                f.write(f"{stock},{day[:4]}-{day[4:6]}-{day[6:]},{tone.get(day, '')},{volume.get(day, '')}\n")
        print(f"{i:3d}/{len(QUERIES)} {stock} {query}: {sum(v > 0 for v in volume.values())} days with articles", flush=True)


if __name__ == "__main__":
    sys.exit(main())
