# Temporary Phase 2 model for Zhenci

As of November 23, 2026, use **L3-B Ridge Regression** for Phase 2 predictions until Zhenci selects a better-performing replacement.

Use the frozen model fitted through December 31, 2025, its fitted preprocessor, and its fixed TAIEX rule. For each session, rebuild the 21 F0 features from eligible historical data, apply the frozen fit, and export 50 binary predictions in the official template order. [Frozen model manifest](phase1/artifact/manifest.json)

Use the [Phase 2 exporter](export_phase2.py) with the session's official template, updated data bundle, and previous completed stock session. It writes the CSV to `submissions/` by default. Its defaults reproduce the [November 23 submission](../../../../submissions/zhenci_l3_b_phase2_2026-11-23.csv).
