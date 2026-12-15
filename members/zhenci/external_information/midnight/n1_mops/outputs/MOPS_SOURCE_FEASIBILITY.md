# N1-MOPS source feasibility

**Conditional.** The official material-information form serves dated TWSE and TPEx disclosures, including from 2020. The tested source does not establish complete historical windows, exact first-public versions, or the right to redistribute archived query results. No bulk backfill or fitting was performed.

## What the public sources return

| Route | Verified response | What it can establish |
| --- | --- | --- |
| TWSE daily catalogue CSV and OpenAPI | Each returned three statements dated Nov 28, 2026, with report date Nov 29. One headline indicated a correction or change. | Recent snapshot covering part of the weekend. |
| TPEx daily catalogue CSV and OpenAPI | Each returned five Nov 28 statements, also with Nov 29 report date. The OpenAPI uses English aliases for three columns. | Recent snapshot. |
| MOPS current historical search | The public web form's issuer, ROC year, month and day-range fields worked as a bounded read-only query. Both exchanges returned historical or recent results. | Public issuer/date lookups. Exhaustiveness and their relation to the first published version remain unverified. |
| MOPS legacy historical link | Redirected to the exchange error page. | The route tested for historical data is the current form. |

The two catalogues identify the daily CSVs as free, daily-updated resources under Open Government Data License v1.0. The snapshot contents cover a single statement date in this test. The open-data terms for those downloads do not establish that the historical browser search has the same retention, bulk access and redistribution terms. Attribute the source and keep query metadata, not bulk announcement text, in the repository pending confirmation. [TWSE catalogue](https://data.gov.tw/en/datasets/18415) · [TPEx catalogue](https://data.gov.tw/dataset/18418) · [Open Government Data License](https://data.gov.tw/en/license)

## Bounded historical sample

The sample spans 2020–2026 and includes holiday closures, weekends, ordinary trading days and reopening dates. The selected project issuers cover semiconductors, food, financial services, electronic paper and games. The official report identifies the listing market with issuer code. Mapping the entire supplied universe would also require checking historical venue changes, inactive IDs and any gaps in issuer identity. [Public historical form](https://mops.twse.com.tw/mops/#/web/t05st01) · [Official usage guide](https://dsp.twse.com.tw/public/static/downloads/announcement/official/R-1140600094-1.pdf) · [TPEx stock listing evidence](https://www.tpex.org.tw/www/zh-tw/afterTrading/otc?order=0&response=html&sort=asc&type=EW)

- Four of the 14 predefined stock/day queries returned an announcement, and the other ten returned application code 406 with no matching data. The empty cases remain unknown for coverage.
- Seven issuer-month date-range queries returned 36 distinct rows across the sampled responses. TWSE returned eight for 2330 in January 2020 and four for 1216 in February 2021. TPEx returned two for 8069 in January 2020, four in January 2023, three in July 2024, and 12 in November 2026. It also returned three for 3293 in November 2025. Together with the daily probes, this demonstrates records in each year from 2020 through 2026.
- Two additional historical queries for TWSE issuer 8104 returned a November 2 original and a November 28 correction/change, both in 2026. The correction title identifies the prior date. This establishes that some corrections coexist as separately dated records. A complete correction/retraction ledger and first-version semantics remain unverified. 8104 was used only to check source behavior.
- The whole-year query tried for 2330 in 2020 returned application code 500 with an invalid-parameter message despite HTTP 200. The remaining whole-year requests were skipped. Full month date ranges returned rows without indicating a total count or verified pagination contract. The metadata log stores return counts, timestamp field names, market, response hashes, and detail identifier field names. [Probe evidence](MOPS_COVERAGE_PROBES.csv)

## Timestamp and identity requirements

The historical search returns statement date and time. The daily file separately lists the date of fact and the report date. Statement fields are expressed as local calendar values with no explicit offset in these rows. Before using them as Asia/Taipei first-public timestamps, confirm their semantics, publication delays and revision behavior. The query's response time establishes when these bytes were observed. It cannot date their original release.

Current historical results link to details via `marketKind`, `companyId`, `enterDate`, and `serialNumber`. Use this tuple as the candidate origin identity after checking uniqueness, stability and migration behavior. Normalize syndicated copies to that identity. A correction with its own identity and timestamp can be counted as a separate event after it qualifies. Never substitute a later corrected text or version for an earlier cutoff. Where event/retraction behavior or pagination cannot establish complete windows, retain missingness. [TWSE disclosure rules](https://twse-regulation.twse.com.tw/ENG/EN/law/DAT0201.aspx?FLCODE=FL007111) · [TPEx material disclosure guidance](https://dsp.tpex.org.tw/storage/co_download/%E4%B8%8A%E8%88%88%E6%AB%83%E5%85%AC%E5%8F%B8%E9%87%8D%E5%A4%A7%E8%A8%8A%E6%81%AF%E7%99%BC%E5%B8%83%E6%87%89%E6%B3%A8%E6%84%8F%E4%BA%8B%E9%A0%85%E5%8F%83%E8%80%83%E5%95%8F%E7%AD%94%E9%9B%86.pdf)

## Proposed frequency block after approval

Use `mops_count_1d`, `mops_count_3d`, and `mops_count_5d` for unique eligible issuer events in the inclusive-start, exclusive-midnight 24-, 72- and 120-hour windows. Pair each with its corresponding `mops_missing_1d`, `mops_missing_3d`, or `mops_missing_5d`. A verified complete zero-event window yields 0 with flag 0. Coverage gaps, unverified versions or acquisition failures yield a missing count with flag 1. The tested implementation accepts separate evidence of window completeness. It does not derive completeness from HTTP status or the returned row count.

## Acquisition and operational limits

The 30 logged HTTP requests returned about 44 KB total, with roughly 11 seconds of cumulative HTTP time excluding deliberate spacing. The seven month responses ranged from 1.3 to 3.8 KB and about 0.16 to 3.51 seconds. If monthly issuer queries are approved and complete, six years for 100 stocks would require about 7,200 requests before pagination, detail lookups or retries. At one request per second that is at least two hours, and at the observed body sizes about 9–28 MB. One after-midnight run for 50 stocks would need around 50 issuer queries for a window within a month, or 100 across a month/year boundary, unless a verified complete market-wide route is available. The two daily snapshots are small but cannot establish all five days of coverage. No permissible historical query quota, bulk SLA or guaranteed midnight freshness was established. These estimates apply to the sampled mechanics and small sample sizes.

Confirm exact historical retention terms, unique version semantics, data freshness, stable listed/OTC issuer mapping, and an approved complete export or retrieval plan before backfill. Ask whether a blank result proves historical zero and how to detect truncation or corrections. Keep sentiment and combination experiments deferred.
