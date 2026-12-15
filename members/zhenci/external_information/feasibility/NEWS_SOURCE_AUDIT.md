# News source audit

**Decision. Defer the full FinMind N1 and N2 backfill.** Free per-stock requests work. They are too granular for the proposed 100-stock history on a short schedule, and the returned records do not establish historical availability before 08:30.

## FinMind test requests

On November 29, 2026, short unauthenticated GET requests used `https://api.finmindtrade.com/api/v4/data`, `dataset=TaiwanStockNews`, one `data_id`, and `start_date=YYYY-MM-DD`. Token-free single-stock requests succeeded. FinMind lists news under Free and documents a general quota of 300 requests per hour without registration and 600 per hour with registration and a token. The service did not emit rate-limit headers on the tested responses, and this audit did not exhaust the quota. [Pricing](https://finmind.github.io/Pricing/) · [Quick start](https://finmind.github.io/en/quickstart/) · [Dataset guide](https://finmind.github.io/en/tutor/TaiwanMarket/Others/#related-news-table-taiwanstocknews)

| Date | Stock | Stratum | HTTP / rows |
| --- | --- | --- | --- |
| 2019-04-01 and 2019-11-01 | 2330 | TWSE semiconductors, pre-training test | 200 / 0 on both |
| 2020-01-02 and 2020-04-01 | 2330 | TWSE semiconductor target | 200 / 0 on both |
| 2021-03-02 | 2303 | TWSE semiconductor target | 200 / 5 |
| 2022-03-02 | 1101 | TWSE cement, training only | 200 / 5 |
| 2023-05-02 | 2454 | TWSE semiconductor target | 200 / 17 |
| 2023-05-02 | 6488 | TPEx semiconductor, training only | 200 / 69 |
| 2024-05-06 | 8069 | TPEx semiconductor target | 200 / 0 |
| 2025-03-03 | 2881 | TWSE financial target | 200 / 1 |
| 2025-03-03 | 8069 | TPEx semiconductor target | 200 / 6 |
| 2025-03-03 | 8299 | TPEx semiconductor, training only | 200 / 4 |
| 2026-11-24 | 3293 | TPEx digital-services target | 200 / 6 |
| 2026-11-25 | 2317 | TWSE electronics target | 200 / 17 |

The sample was selected across exchanges, industries, years, and train/target membership without checking stock returns. A public FinMind `TaiwanStockInfo` response mapped the exact 100 supplied IDs to 90 TWSE-only, 9 TPEx-only, and 1 occurring under both labels in the provider metadata. The 50 target IDs mapped to 48 TWSE and 2 TPEx. This is a snapshot of metadata, so historical exchange assignment would need a dated listing map. [Supplied IDs](../../../../data/info.json) · [FinMind dataset specifications](https://github.com/FinMind/FinMind-MCP/blob/master/knowledge/datasets.md)

The historical date-range probe returned HTTP 400 because the dataset allows one date per request. `data_id=2330,2881` returned HTTP 400 for an invalid ID, and omitting the ID returned a free-tier restriction. The vendor's machine-readable notes list an optional end date, so the live response and the dataset-specific one-day guide take precedence here. No applicable free bulk download or pagination contract was found. The 2454 repeat returned the same 17 rows and response SHA-256 `7b2603473dd98d063898ed8055d982287b587d6d39835cd2930645d14f591215`. This checks repeatability for one query. [Dataset guide](https://finmind.github.io/en/tutor/TaiwanMarket/Others/) · [Vendor metadata](https://github.com/FinMind/FinMind-MCP/blob/master/knowledge/datasets.md)

## Coverage and workload

- A usable record exists on both exchanges in the sample. The earliest nonempty probe was **2021-03-02**. FinMind announced the dataset in October 2019 and its documentation shows 2330 articles on April 1, 2020, but that exact query was empty in this audit. The earliest date still served, coverage by company and year, and the meaning of an empty response remain unresolved. [FinMind release notes](https://finmind.github.io/WhatIsNew/) · [Published 2020 example](https://finmind.github.io/en/tutor/TaiwanMarket/Others/)
- Including weekend and holiday intervals means the six-year backfill approaches **219,200 requests** for 100 IDs and 2,192 calendar days. At the published limits the quota-only floor is about **30.4 days** anonymous or **15.2 days** registered, at continuous utilization. These estimates exclude retries, maintenance, and warm-up dates. An illustrative average response of 1–5 KB implies about **0.22–1.10 GB** before compression or deduplication. Observed examples ranged from a 40-byte empty response to about 43 KB. [Quota and plan limits](https://finmind.github.io/Pricing/)
- For Phase 2, a normal previous-day/current-day sweep across 50 targets needs about **100 requests** and an ordinary Friday-to-Monday sweep about **200** without caching. Longer holidays add dates. A locally cached earlier-day sweep can reduce morning load, subject to source completeness and service timing. [Maintenance and availability terms](https://finmind.github.io/en/PrivacyPolicy/)

## Timing, revisions, and sharing

Current nonempty probes returned `date`, `stock_id`, `link`, `source`, and `title`. The guide also shows a description, which was absent from these probes. The time strings carried no offsets. The reviewed documentation does not identify the time zone, whether `date` denotes publisher time or aggregation time, whether headlines changed after publication, or how to reconstruct versions visible at a past cutoff. A complete-window marker or first-seen time is required before converting an empty result to a zero count. [Dataset field descriptions](https://finmind.github.io/en/tutor/TaiwanMarket/Others/)

The free plan permits noncommercial access. FinMind's service terms restrict redistribution of raw data, and underlying articles are subject to source rights. Confirm any intended sharing of derived datasets before publishing them. Reproducibility materials should point to source queries and metadata without incorporating raw headlines unless permission covers that use. [Terms](https://finmind.github.io/en/PrivacyPolicy/) · [Data licensing](https://finmind.github.io/en/Disclaimer/)

## Alternative sources

**MOPS disclosures are the stronger next frequency-source lead.** The official TWSE and TPEx open-data catalogs provide company codes, announcement dates and times, subjects, and separate event dates. TWSE describes a date-range search for MOPS-derived disclosures and requires later material updates under its rules. The direct MOPS browser request was blocked by the site's security page in this audit, and a complete 2020–2025 archive, version history, and pre-08:30 equivalent feed remain unverified. Use the statement time after verification and treat a later correction as a new event. Disclosure counts would measure corporate announcements and require their own experiment name. [TWSE data](https://data.gov.tw/en/datasets/18415) · [TPEx data](https://data.gov.tw/dataset/18418) · [TWSE search description](https://www.twse.com.tw/staticFiles/news/news/tsecnews/ff8080817d22b9cb01806a51671d0a1b.pdf) · [TWSE disclosure rules](https://twse-regulation.twse.com.tw/ENG/EN/law/DOC01.aspx?FLCODE=FL007111&FLNO=3)

**GDELT is a research alternative with a larger mapping burden.** DOC API documentation limits ordinary search to a recent window. Historical embedded-metadata and article-list products exist, including a 2020 backfile. The article list sometimes substitutes first observation for publication time and documents elevated duplicates in its backfile. Audit archive-file timing, local-language publisher coverage, exact company aliases including TPEx names, and underlying article rights before using it. [DOC API](https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/) · [Embedded metadata](https://blog.gdeltproject.org/announcing-the-global-embedded-metadata-graph/) · [Article list](https://blog.gdeltproject.org/announcing-the-gdelt-article-list-rss-feed/)
