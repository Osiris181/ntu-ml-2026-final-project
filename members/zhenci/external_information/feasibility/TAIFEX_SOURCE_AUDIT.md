# TAIFEX overnight futures source audit

**Decision. M1 is the strongest candidate for a limited availability pilot.** Historical and current sources supply the necessary session-level fields. The exact report's public availability before 08:30 Taipei time remains unverified.

## Download and schema evidence

TAIFEX provides dated CSV downloads for up to one month and annual ZIPs. On November 29, 2026, six single-day requests to the official `/cht/3/futDataDown` form used `down_type=1`, `commodity_id=TX`, an empty `commodity_id2`, and the same `YYYY/MM/DD` for `queryStartDate` and `queryEndDate`. They returned HTTP 200 and CP950 CSV attachments. The observed header had 19 fields and the body rows had an extra field at the end. Verify that trailing extra data is empty before dropping it in a future parser. [TAIFEX download form](https://www.taifex.com.tw/cht/3/dlFutDailyMarketView)

| Exchange trade date | Regular TX rows | Overnight TX rows |
| --- | --- | --- |
| 2020-01-02 | 15 | 12 |
| 2022-01-03 | 14 | 13 |
| 2023-05-02 | 11 | 15 |
| 2025-11-19 | 18 | 16 |
| 2025-11-20 | 15 | 9 |
| 2026-11-24 | 12 | 15 |

These are report rows and include delivery months and spread entries. They do not count distinct trading sessions. The dated CSV has trade date, contract, delivery month or week, open, high, low, close, volume, and session code. `一般` marks regular hours and `盤後` marks after-hours. Annual requests with `down_type=2` and `his_year=2020` through `2025` each returned HTTP 200, a named ZIP attachment, and the expected ZIP signature. Only the first four bytes were read for those probes. Full archive completeness, annual-file encoding and schema stability were outside the sample. The ongoing 2026 history can be requested through date ranges. [Annual and dated downloads](https://www.taifex.com.tw/cht/3/dlFutDailyMarketView)

The public `GET /v1/DailyMarketReportFut` returned **2,156 rows** in one request after the sampled session. Its 15 TX rows all had trade date **2026-11-27** and included both session codes. The documented API exposes no date query parameter. The current API supplies `Date`, `Contract`, `ContractMonth(Week)`, `Open`, `High`, `Low`, `Last`, `Volume`, and `TradingSession`. Archive close and live last are the fields to reconcile. The full row counts come from different trade dates and products and cannot establish a field-level match. Historical dated CSV for backfill and timestamped live JSON for prospective capture are the two candidate acquisition paths. [TAIFEX OpenAPI specification](https://openapi.taifex.com.tw/swagger.json) · [Exchange report](https://www.taifex.com.tw/cht/3/futDailyMarketReport)

## Session and contract design

- **Market and time.** Use TX only. TAIFEX specifies 15:00 through 05:00 Taipei time for the overnight session and 08:45 as the regular open. TAIFEX attributes night volume to the following exchange trading date, which can differ from the calendar date of overnight close. For a Monday stock prediction, Friday afternoon's night session can be attributed to Monday. Match the exchange trade date and confirm the actual session against official calendars and special closures. [TX specifications](https://www.taifex.com.tw/cht/2/tX?menuid1=12) · [Trade-date convention](https://www.taifex.com.tw/cht/3/dlFutDailyMarketView)
- **Rollover proposal.** Pick the nearest eligible outright monthly TX contract known at the preceding regular close. A contract whose last regular trading session is that day is ineligible for its following night. Use the actual published expiration calendar, including exceptions to the standard third Wednesday. Keep all prices and volume from the same contract and session. Reject spread entries and avoid selecting contracts using subsequent day volume. Treat an absent or invalid selected row as missing and retain the stock-date keys. [Contract specifications](https://www.taifex.com.tw/cht/2/tX?menuid1=12)
- **Fields.** The sample schema supports the proposed `(last − open) / open`, `(high − low) / open`, and `log1p(volume)`, plus a missing indicator. Confirm equivalent price and volume semantics across the two acquisition routes. Use one futures observation per eligible date for all stocks. F0 already has strictly prior TAIEX cash returns. The overnight futures session would supply a separate market observation. [Market disclosure fields](https://www.taifex.com.tw/enl/eng4/tradingAndMargingControl)

## Availability and eligibility

TAIFEX documents publication after each session closes. The reviewed sources provide no 08:30 guarantee for the specific daily-market-report endpoint and no historical version or publication log. A 07:00 estimate belongs to a separate **futures commission merchant report**. The archival responses and latest snapshot establish that data exist, while the pilot must establish when they become usable. Treat a future before-cutoff capture as evidence for that observed session. Historical use still requires a defensible publication and revision policy. [Publication procedure](https://www.taifex.com.tw/enl/eng4/tradingAndMargingControl) · [Separate commission merchant report](https://www.taifex.com.tw/enl/eng3/dailyFutures)

The government catalog lists daily futures market quotes free of charge under the Open Government Data License v1.0 and links the TAIFEX data and OpenAPI documentation. Attribute the source and confirm that the intended historical form and live access paths are covered for caching or redistribution before sharing snapshots. TAIFEX's broader historical-data FAQ also discusses paid tick data and restricted redistribution. This proposed study needs session summaries only. [Government catalog](https://data.gov.tw/dataset/11319) · [License](https://data.gov.tw/license) · [TAIFEX FAQ](https://www.taifex.com.tw/cht/9/tradersQAIS)

The next bounded check is to log a few prospective reads before 08:30 and reconcile those exact rows with the dated archive. Verify date coverage separately against the original 1,459-date stock calendar and report exchange closures, rollover exceptions, unavailable reports, and invalid rows distinctly. [Availability policy](DATA_AVAILABILITY_POLICY.md)
