"""Bounded source coverage probe. Store counts and checksums without article text."""

import argparse
import gzip
import hashlib
import html
import io
import json
import re
import time
import zipfile
from datetime import UTC, date, datetime, timedelta
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
from xml.etree import ElementTree
from zoneinfo import ZoneInfo

from common import LOCAL, save_json

TAIPEI = ZoneInfo("Asia/Taipei")
DOC = "https://api.gdeltproject.org/api/v2/doc/doc"
DATA = "https://data.gdeltproject.org"
CNA = "https://feeds.feedburner.com/rsscna/finance"
LIMIT = 5_000_000
MAX_UNPACKED = 75_000_000
QUERY = '(Taiwan OR TAIEX OR 台灣 OR 臺灣 OR 台股 OR 臺股 OR TSMC OR 台積電) (market OR stocks OR semiconductor OR 半導體 OR 股市 OR 外資)'
ALLOW = ("cna.com.tw", "focustaiwan.tw")
ENTITY = re.compile(r"Taiwan|TAIEX|TSMC|[台臺]灣|[台臺]股|[台臺]積電", re.I)
FINANCE = re.compile(r"market|stocks?|semiconductor|股市|[台臺]股|半導體|外資|金融|加權指數", re.I)
RECENT = date(2026, 11, 23)


def anchors():
    for year in range(2020, 2026):
        for month in (2, 8):
            first = date(year, month, 1)
            yield first + timedelta(days=-first.weekday() % 7)
    yield RECENT


def utc_label(day):
    return datetime.combine(day, datetime.min.time(), TAIPEI).astimezone(UTC).strftime("%Y%m%d%H%M%S")


def relevant(domain, title):
    return (any(domain == host or domain.endswith("." + host) for host in ALLOW)
            and bool(ENTITY.search(title) and FINANCE.search(title)))


def summarize(data, kind, week):
    if kind == "doc":
        articles = json.loads(data).get("articles", [])
        times = [row.get("seendate", "") for row in articles]
        start = utc_label(week)
        stop = utc_label(week + timedelta(days=7))
        observed = [re.sub(r"[^0-9]", "", s) for s in times]
        return {"records": len(articles), "at_cap": len(articles) >= 250,
                "in_requested_week": sum(start <= s < stop for s in observed),
                "distinct_seen_taipei_days": len({datetime.strptime(s, "%Y%m%d%H%M%S").replace(tzinfo=UTC)
                    .astimezone(TAIPEI).date() for s in observed if len(s) == 14}),
                "usable_immutable_bodies": 0, "content": "search metadata"}
    if kind == "gkg":
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entry, = archive.infolist()
            if entry.file_size > MAX_UNPACKED:
                raise ValueError("GKG expanded size cap")
            lines = archive.read(entry).decode("utf-8-sig").splitlines()
        eligible = title_rows = 0
        urls = set()
        zh = en = 0
        for line in lines:
            fields = line.split("\t")
            if len(fields) < 27:
                continue
            title = re.search(r"<PAGE_TITLE>(.*?)</PAGE_TITLE>", fields[-1])
            if not title:
                continue
            content = html.unescape(title[1])
            title_rows += 1
            domain = urlsplit(fields[4]).hostname or ""
            if relevant(domain, content):
                eligible += 1
                urls.add(fields[4])
                has_zh = bool(re.search(r"[\u4e00-\u9fff]", content))
                zh += has_zh
                en += not has_zh
        return {"records": len(lines), "titles": title_rows, "allowlisted_relevant_titles": eligible,
                "distinct_exact_urls": len(urls), "zh_title_proxy": zh, "other_title_proxy": en,
                "usable_immutable_bodies": 0, "content": "single GKG metadata partition"}
    if kind == "gal":
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
            records = stream.read(MAX_UNPACKED + 1)
        if len(records) > MAX_UNPACKED:
            raise ValueError("GAL expanded size cap")
        rows = [json.loads(line) for line in records.splitlines()]
        return {"records": len(rows), "title_rows": sum(bool(row.get("title")) for row in rows),
                "description_rows": sum(bool(row.get("desc") or row.get("description")) for row in rows),
                "fields": sorted({key for row in rows for key in row}),
                "usable_immutable_bodies": 0, "content": "GAL article-card metadata and optional description"}
    items = ElementTree.fromstring(data).findall("./channel/item")
    timestamps = [item.findtext("pubDate") for item in items if item.findtext("pubDate")]
    return {"records": len(items), "raw_pubdate_min_max": timestamps[-1:]+timestamps[:1],
            "description_rows": sum(bool(item.findtext("description")) for item in items),
            "usable_immutable_bodies": 0, "content": "recent CNA RSS metadata and lead"}


def probe(url, method, kind, week=None):
    out = {"kind": kind, "method": method, "url": url, "week_taipei": str(week) if week else None,
           "requested_utc": datetime.now(UTC).isoformat(), "week_start_utc": utc_label(week) if week else None,
           "week_stop_utc": utc_label(week + timedelta(days=7)) if week else None}
    try:
        request = Request(url, method=method, headers={"User-Agent": "NTU-course-research bounded archive sample/1.0"})
        with urlopen(request, timeout=10) as response:
            out.update(http=response.status, content_type=response.headers.get("Content-Type"),
                       declared_bytes=response.headers.get("Content-Length"),
                       last_modified=response.headers.get("Last-Modified"), final_url=response.url)
            if method == "GET":
                data = response.read(LIMIT + 1)
                if len(data) > LIMIT:
                    raise ValueError("Download size cap reached")
                out.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
                try:
                    out.update(summarize(data, kind, week))
                except (ValueError, UnicodeError, zipfile.BadZipFile, OSError, ElementTree.ParseError) as error:
                    out.update(parse_error=str(error), api_message=data[:350].decode(errors="replace").strip()
                               if kind == "doc" and not data.lstrip().startswith((b"<", b"{")) else None)
        out["status"] = "observed" if "records" in out or method == "HEAD" else "unusable_response"
    except HTTPError as error:
        out.update(status="http_error", http=error.code)
    except (URLError, TimeoutError, OSError, ValueError) as error:
        out.update(status="request_error", error=str(error))
    out["retrieved_utc"] = datetime.now(UTC).isoformat()
    return out


def run(output):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for week in anchors():
        start, stop = utc_label(week), utc_label(week + timedelta(days=7))
        query = urlencode({"query": QUERY, "mode": "artlist", "format": "json", "startdatetime": start,
                           "enddatetime": stop, "maxrecords": 250, "sort": "DateAsc"})
        rows.append(probe(f"{DOC}?{query}", "GET", "doc", week))
        # Noon in Taipei, one sampled 15-minute GKG partition per anchored week.
        stamp = week.strftime("%Y%m%d") + "040000"
        method = "GET" if week in (date(2020, 2, 3), date(2023, 8, 7), RECENT) else "HEAD"
        rows.append(probe(f"{DATA}/gdeltv2/{stamp}.gkg.csv.zip", method, "gkg", week))
        time.sleep(1)
    for stamp in ("20200101000100", "20261123040100"):
        rows.append(probe(f"{DATA}/gdeltv3/gal/{stamp}.gal.json.gz", "GET", "gal"))
    rows.append(probe(CNA, "GET", "rss"))
    save_json(output, {"query": QUERY, "allowlisted_domains_for_gkg_sample": ALLOW,
                      "max_response_bytes": LIMIT, "request_count": len(rows), "records": rows})
    print(f"Wrote {len(rows)} bounded source probes to {output}")


if __name__ == "__main__":
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=LOCAL / "source_probe.json")
    run(parser.parse_args().output)
