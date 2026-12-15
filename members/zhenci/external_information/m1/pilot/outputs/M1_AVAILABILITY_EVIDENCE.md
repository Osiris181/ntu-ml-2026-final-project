# Overnight TX availability evidence

## Verified publication rule and open question

The exchange says it publishes a futures market report after each session closes, with contract-specific session open, highest, lowest, last trade, and volume. The TX contract's 15:00–05:00 hours and the official trade-date attribution determine the scheduled session. The exchange does not give an exact public release time or a historical version log in those sources. The roughly 07:00 publication estimate on the commission-merchant report page covers a different report. [TAIFEX market disclosure](https://www.taifex.com.tw/enl/eng4/tradingAndMargingControl) · [TX specifications](https://www.taifex.com.tw/cht/2/tX) · [Commission-merchant report](https://www.taifex.com.tw/enl/eng3/dailyFutures)

The November 29 diagnostic captures returned the November 27 outright monthly TX overnight row. Exact fields match the later dated CSV for that key. The responses arrived well after trading, so they establish schema and field agreement for one historical sample only. The 2020–2025 archive and separate dated report checks cannot establish historical release times or exclude corrections. Header Date, ETag, Last-Modified and Age are supporting evidence when present. A successful pre-cutoff capture establishes the row was obtainable by the body receipt timestamp. [Reconciliation](M1_ARCHIVE_LIVE_RECONCILIATION.csv) · [Historical archive audit](M1_HISTORICAL_ARCHIVE_AUDIT.md)

The 08:30 Taipei cutoff is exclusive and is part of this pilot. Capture times are the machine's actual UTC and Taipei times. When Windows clock verification fails or a job runs outside the prescribed tolerance, keep the attempt in the log separately from accepted timing observations. Schedule-derived session bounds and attribution dates establish the intended session key. Recognizing actual exceptional hours requires official announcements or a report with corresponding bounds. [Timing log](M1_PROSPECTIVE_CAPTURE_LOG.csv) · [TAIFEX calendar](https://www.taifex.com.tw/cht/4/calendar)

## Draft inquiry to TAIFEX

Hello,

We are evaluating public TX session summaries for a reproducible university project. Could you confirm when the after-hours TX OHLCV summary was first made available to the public during 2020–2025, including whether the corresponding trade-date row was normally or guaranteed to be accessible before 08:30 Asia/Taipei? Which public historical endpoint or periodic notice documents that schedule and any exceptions?

Could you also confirm whether the after-hours row from `GET /v1/DailyMarketReportFut` is equivalent to the same day, contract month and session in the dated CSV and annual ZIP, particularly for last trade and volume? If records are corrected, how can we identify the first published version and time of the correction?

Finally, please confirm which terms cover retaining local timestamped copies of these public market summaries and reproducing the resulting research.

Thank you.
