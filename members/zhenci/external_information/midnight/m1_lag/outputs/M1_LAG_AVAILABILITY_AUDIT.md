# M1-Lag historical mapping and availability audit

Recomputed 1,459 dates from the verified stock and TAIFEX calendar union. The original archive data yield 1,459 structurally valid lagged selected rows and 0 historically cleared versions.

| Target year | Stock trading dates | Valid lagged rows | Historical availability |
| --- | ---: | ---: | --- |
| 2020 | 245 | 245 | {'unverified_timing_or_version': 245} |
| 2021 | 244 | 244 | {'unverified_timing_or_version': 244} |
| 2022 | 246 | 246 | {'unverified_timing_or_version': 246} |
| 2023 | 239 | 239 | {'unverified_timing_or_version': 239} |
| 2024 | 242 | 242 | {'unverified_timing_or_version': 242} |
| 2025 | 243 | 243 | {'unverified_timing_or_version': 243} |

First target 2020-01-02 maps to exchange trade date 2019-12-31, using regular listing date 2019-12-30 and month 202001. Structural status is `valid`.

The mapping passes 311 calendar gaps of three or more days and 72 month changes. A selection never falls back to another exchange date or contract. All session bounds are schedule-derived. Listing checks use the regular report preceding the selected overnight trade date. Original stock dates and stock/target counts are preserved.

The original pilot verified 59 historical exact archive/daily comparisons. TAIFEX documents publication after each session ends. A session schedule and a successful present-day archival lookup leave historical public receipt times and corrections unverified. The separate FCM 07:00 schedule concerns a different report.

The government catalogue specifies the Open Government Data License v1.0 on the futures daily quotes listing and links TAIFEX OpenAPI documentation. Confirm retention and redistribution coverage for the exact annual ZIP, dated POST and live OpenAPI payloads independently. Downloaded payloads and evidence manifests stay in ignored local paths.

The branch remains **conditional**. Send the drafted source questions for review and seek an official historical first-public and revision policy before any model fitting.

[Coverage CSV](M1_LAG_HISTORICAL_COVERAGE.csv) · [Prior audit](../../../m1/pilot/outputs/M1_HISTORICAL_ARCHIVE_AUDIT.md) · [Draft exchange inquiry](TAIFEX_MIDNIGHT_QUESTIONS.md)

[TAIFEX 2026 calendar](https://www.taifex.com.tw/file/taifex/CHINESE/4/2026Calendar.pdf) · [TAIFEX publication rule](https://www.taifex.com.tw/enl/eng4/tradingAndMargingControl) · [Dated and annual download](https://www.taifex.com.tw/cht/3/dlFutDailyMarketView) · [OpenAPI specification](https://openapi.taifex.com.tw/swagger.json) · [Dataset terms](https://data.gov.tw/dataset/11319) · [License](https://data.gov.tw/license)
