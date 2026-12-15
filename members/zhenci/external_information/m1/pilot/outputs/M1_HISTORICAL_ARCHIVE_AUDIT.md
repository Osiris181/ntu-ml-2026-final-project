# M1 historical archive audit

Verified 1,459 original stock trading dates across 100 training and 50 target IDs. 1,459 dates have structurally valid selected overnight rows. All structurally valid rows retain unverified historical pre-08:30 availability.

| Year | Dates | Coverage by status |
| --- | ---: | --- |
| 2020 | 245 | valid 245 |
| 2021 | 244 | valid 244 |
| 2022 | 246 | valid 246 |
| 2023 | 239 | valid 239 |
| 2024 | 242 | valid 242 |
| 2025 | 243 | valid 243 |

| Annual ZIP | Bytes | SHA-256 or acquisition issue |
| --- | ---: | --- |
| 2020 | 6409351 | a22b673a5c04b612958f4b7764b03146bc94c1a49b5bd40eaa5784c2001665f9 |
| 2021 | 7032324 | aeb574dd711bab6aebd6c6eac58d8e2008c0047eef0ab239236b568dc8f23ac0 |
| 2022 | 7559993 | 505af0c77cfa8d0bd0fe3f78c9d7932e972f92582f25c1da1f8a41f30b122170 |
| 2023 | 7839273 | 2ca6755e06c987038a91ebda763e75e58637babf86578cf40a82cf597b84858d |
| 2024 | 9274958 | cb087e4e5a1607a89fad7ca370c53b9d2793a1d7a26495fa49680e567cdd8c5c |
| 2025 | 9669941 | ad37930e535bc49fa39e8329eab306101f659882914aa57b1e2768b7eaaa8d64 |

Official settlement CSVs supplied 84 distinct standard monthly TX expirations. The selection uses the nearest expiry strictly after the preceding regular session and requires evidence of that listing in the preceding exchange report. Missing or ambiguous selected contracts remain missing. Actual regular trading dates come from the official archive and the dated 2019-12-31 boundary report, cross-checked against the stock panel. Futures-only regular dates in scope: none.
Observed expirations other than the third Wednesday: 202301 on 2023-01-30, 202602 on 2026-02-23.

The audit inspected 14 CSV members/samples and recorded 0 parser issues. Exact annual-vs-dated comparison counts: {'outside_annual_scope': 3, 'exact_match': 59}.
Annual members have cp950 encoding. The audit observed 2,733,366 empty trailing fields, 0 nonempty trailing fields, and 6 DOS EOF markers in the annual CSVs.
The date table records 72 contract rolls, 311 gaps of at least three calendar days, and 0 calendar disagreements.
Session bounds apply official hours to the preceding regular date. They are schedule-derived and separate from publication time.


The local tables retain row issues, raw record hashes, annual and dated schema checks, and the source of each calendar and contract choice. Feature calculations use at most one valid structural sample per year.

[Coverage by stock trading date](M1_HISTORICAL_COVERAGE.csv)
[TAIFEX data download](https://www.taifex.com.tw/cht/3/dlFutDailyMarketView) · [Exchange settlement download](https://www.taifex.com.tw/cht/5/fSPView) · [TX contract specification](https://www.taifex.com.tw/cht/2/tX?menuid1=12)
