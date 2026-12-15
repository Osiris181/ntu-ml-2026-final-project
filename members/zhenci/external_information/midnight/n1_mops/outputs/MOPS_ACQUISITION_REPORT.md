# MOPS acquisition and corpus

The fixed plan requested 950 issuer ranges. It uses 100 stocks for 2019 warm-up and 2020–2025 history, and the official 50 stocks for late-May warm-up plus June–September 2026. The issuer-year browser route accepted its blank day selectors. A separate date-range call matched January event IDs and title hashes for the sampled TWSE and TPEx issuers. The public market-wide advanced form returned a browser shell without result rows in the targeted check, so the experiment used issuer-year queries and bounded partial-month queries. [MOPS history](https://mops.twse.com.tw/mops/#/web/t05st01)

| Stock | Exchange | 2020 rows | Jan rows | Jan identity/title match |
| --- | --- | --- | --- | --- |
| 2330 | TWSE | 233 | 8 | True |
| 8069 | TPEx | 62 | 2 | True |

Logged 952 actual attempts across 952 distinct queries, including 0 repeats or retries. The response bodies totaled 13,498,999 bytes. Attempt statuses are {'source_no_match': 91, 'returned': 861}. Requests run serially with at least one second between starts. Access-denied and rate-limit responses stop collection. String issuer IDs are unchanged. The detail record's dated market identifier is retained per event.

There is no independently documented total-count or replay guarantee for statements in all ranges. For the exploratory matrix, a successful, issuer-matched single result with a validated nonempty date range and no paging or truncation indicators supplies the coverage proxy. Explicit application no-match replies also permit zero after reconciling sampled empty dates against issuer-year responses on both exchanges and checking that the original stock observations establish the issuer was already active. Prior warm-up ranges without such evidence and failed, unqueried or incomplete ranges remain unknown. An observed timestamp conflict invalidates frequency for affected windows. Title-only conflicts leave counts intact when event timing and identity agree.

The source UI separates statement date/time from event date. The former supplies the explicitly unverified historical publication proxy, interpreted in Asia/Taipei. Retrieval times and hashes document this run. Separately timestamped corrections remain separate event IDs. Event IDs use market, issuer, entry date and sequence. Known overwritten versions without the original title remain sentiment-missing.

TWSE/TPEx catalog feeds are daily snapshots with Open Government Data License v1.0. Terms specific to historical search response retention, full revisions and redistribution remain unverified. No full response bodies were persisted. The Git-ignored research cache contains normalized titles, hashes, source timestamps and request evidence for local use. Public reports include analytical metadata only. [TWSE catalog](https://data.gov.tw/en/datasets/18415) · [TPEx catalog](https://data.gov.tw/dataset/18418)

Plan outcome was {'source_no_match': 91, 'returned': 859}. The parser retained 51,651 raw event rows and resolved 51,651 unique events. It removed 0 repeated versions, flagged 0 identity or version issues and recorded 0 ambiguous issuer-dates. Window assembly took 6.46 seconds.

Empty-result calibration across both exchanges passed: True.

| Issuer | Date | Exchange | Annual events on that day |
| --- | --- | --- | --- |
| 8069 | 2020-01-01 | TPEx | 0 |
| 1216 | 2021-02-17 | TWSE | 0 |
| 3293 | 2021-02-16 | TPEx | 0 |
| 8069 | 2022-03-12 | TPEx | 0 |
| 3293 | 2023-01-29 | TPEx | 0 |
| 1216 | 2024-07-24 | TWSE | 0 |
| 8069 | 2024-07-25 | TPEx | 0 |
| 3293 | 2025-11-22 | TPEx | 0 |

| Data | Window days | Keys | Complete | True zero within proxy | Missing |
| --- | --- | --- | --- | --- | --- |
| Historical | 1 | 145847 | 145847 | 126282 | 0 |
| Historical | 3 | 145847 | 145693 | 104753 | 154 |
| Historical | 5 | 145847 | 145693 | 85880 | 154 |
| Phase 1 | 1 | 4200 | 4200 | 3361 | 0 |
| Phase 1 | 3 | 4200 | 4200 | 2614 | 0 |
| Phase 1 | 5 | 4200 | 4200 | 1968 | 0 |

[Request metadata](MOPS_REQUEST_ATTEMPTS.csv) · [Coverage by stock, year and exchange](MOPS_COVERAGE_BY_STOCK_YEAR_EXCHANGE.csv) · [Protocol and run commands](../N1_N2_RUNBOOK.md)
