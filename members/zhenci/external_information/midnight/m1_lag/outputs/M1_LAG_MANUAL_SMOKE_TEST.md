# M1-Lag one-shot collector results

Probes ran on November 29, 2026 Taipei time. The Windows clock check reported synchronized Taipei Standard Time, with its last successful synchronization at 20:06:37. All three requests used official TAIFEX endpoints and took under one second each.

| Target date and mode | Selected exchange trade date | Source | Receipt in Taipei | HTTP | Bytes | Finding |
| --- | --- | --- | --- | --- | ---: | --- |
| Nov 30, pre-midnight observation | Nov 27 | Dated CSV | Nov 29 22:52:07 | 200 | 2,402 | Valid and obtained before cutoff |
| Nov 30, explicit replay probe | Nov 27 | Latest OpenAPI | Nov 29 22:52:08 | 200 | 809,064 | Same key and exact normalized open, high, low, close/last and volume |
| Nov 27, explicit historical replay | Nov 26 | Dated CSV | Nov 29 22:52:09 | 200 | 2,762 | Structurally valid, cutoff evidence unavailable |

The November 30 target used the November 27 monthly TX 202612 overnight row. That session began November 26 at 15:00 and was scheduled to end November 27 at 05:00. Friday evening's session carries the November 30 exchange trade date and is excluded. The two sources returned the same normalized five value hash `a282279500657793abf8347d63cce7c99b820c0ad2fe3440a60b62a8b2ea7d1f`. The match supports those sampled fields, with live Last corresponding to archive last trade in this example. Monday's preceding-session row had verified publication by the observed receipt. Both requests occurred before the target cutoff.

The November 27 target used the November 26 monthly TX row. Its post-cutoff probe kept the three numeric features missing and set the missing flag. Local response bytes and timestamped manifests sit in the ignored `m1_lag/local/` directory. The original two diagnostic captures in the old pilot also match the November 27 dated row and remain in the old pilot.

The real November 30 live command correctly refused to run before midnight. Tests simulated the midnight and 09:00 boundaries and confirmed two different post-midnight runs used the same retained snapshot. An offline replay for December 31, 2025 selected the December 30, 2025 report and retained missing features because the historical version was unverified. The actual after-midnight execution window had yet to start when these probes ran. The one public pre-midnight observation leaves regular-session reliability, historical first-public timing and revisions unresolved.

[Coverage and source evidence](M1_LAG_AVAILABILITY_AUDIT.md) · [Operating instructions](../../README.md) · [TAIFEX report](https://www.taifex.com.tw/cht/3/futDailyMarketReport)
