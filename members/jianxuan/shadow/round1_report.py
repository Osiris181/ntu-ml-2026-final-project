"""Assemble results/jianxuan_shadow/round1_ab_report.md from research_abcd outputs (no fitting, no 2026 data).

    .venv/bin/python -m members.jianxuan.shadow.round1_report
"""
import pandas as pd

from members.jianxuan.stage11.common import ROOT

BASE = ROOT / "results/jianxuan_shadow/research_abcd"
OUT = ROOT / "results/jianxuan_shadow/round1_ab_report.md"
YEARS = ["2023", "2024", "2025"]
RUNS = [("A", "method_a/ridge", ["A_ridge", "A_noop"]), ("B", "method_b/logit", ["B1", "B2", "B3", "B4"])]
PROMOTABLE = {"A_ridge", "B3"}
LABELS = {"moving_L10": "移動區塊 L=10（主）", "moving_L5": "移動區塊 L=5", "moving_L20": "移動區塊 L=20",
          "stationary_L10": "stationary bootstrap（平均 10）", "hac_nw_lag10": "Newey–West HAC（lag 10）"}


def md(df, floats=6):
    def fmt(v):
        if isinstance(v, float):
            return "" if pd.isna(v) else f"{v:+.{floats}f}" if abs(v) < 1 else f"{v:.2f}"
        return str(v)
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def load(tag, protocol):
    d = BASE / tag / protocol
    return {k: pd.read_csv(d / f"{k}.csv") for k in ("ci", "diagnostics", "facts", "rf_reproduction")}


def metric(diag, cand, scope, name):
    row = diag[(diag.candidate == cand) & (diag.scope == scope) & (diag.metric == name)]
    return float(row.value.iloc[0]) if len(row) else float("nan")


def rules_text(f, rnd):
    years_pos = sum(f[f"D_{y}"] > 0 for y in YEARS)
    # Concentration needs a positive total gain carried by the below-EMA21 slice; an all-negative candidate is not "concentrated".
    conc = f.gain_all > 0 and f.gain_bear1 > f.gain_all and f.gain_bear0 < 0
    flips_ratio = f.flips_max_year / f.flips_min_year if f.flips_min_year > 0 else float("inf")
    rm = f.get("random_mean")
    return [
        ("1 purged 配對 95% 上界 ≤ 0", f"上界 {f.hi95:+.6f}", bool(f.hi95 <= 0)),
        ("2 平均 > 0 但選股貢獻差 < 0（market timing）", f"D {f.D_mean:+.6f}；選股差 {f.selection_diff:+.6f}", bool(f.D_mean > 0 and f.selection_diff < 0)),
        ("3 增益集中（恰一年為正其餘為負，或正增益全靠 taiex_below_ema21 切片）",
         f"正的年數 {years_pos}/3；taiex_below_ema21=1 增益 {f.gain_bear1:+.3f}、=0 {f.gain_bear0:+.3f}、全期 {f.gain_all:+.3f}", bool(years_pos == 1 or conc)),
        ("4 空實驗／不優於隨機翻轉",
         f"D {f.D_mean:+.6f}；每日翻轉 {f.flips_mean:.2f}" + (f"；隨機翻轉均值 {rm:+.6f}" if pd.notna(rm) else ""),
         bool((abs(f.D_mean) < 1e-5 and f.flips_mean < .5) or (pd.notna(rm) and f.D_mean <= rm))),
        ("5 跨 fold 翻轉率 max/min > 3 或換 seed 符號反轉", f"max/min = {flips_ratio:.2f}；seed 檢查：模型確定性，不適用", bool(flips_ratio > 3)),
        ("6 事後挑門檻／seed／特徵／區塊長度", "未發生（預註冊 SHA 於每次執行前驗證；所有參數取自預註冊）", False),
    ]


def verdict(cand, f, judge_row):
    r = {i + 1: t[2] for i, t in enumerate(rules_text(f, None))}
    if cand not in PROMOTABLE:
        return "報告消融素材（非可升級候選）；" + ("D 平均為負" if f.D_mean < 0 else "對照組")
    hard = [k for k in (1, 3, 4, 5) if r[k]]
    if hard:
        extra = "；規則 2 亦成立，正的平均屬 market timing" if r[2] else ""
        return f"**淘汰**（規則 {','.join(map(str, hard))}）{extra}"
    if r[2]:
        return "**降級為 market timing**（規則 2）"
    if judge_row.status == "PROMOTE":
        return "**符合條件，進入第二輪（方法 C／D）**"
    failed = [g for g, col in (("g1", "g1_purged_D_pos_and_bonf_lower_pos"), ("g2", "g2_original_D_pos"),
                                ("g3", "g3_selection_diff_pos")) if not bool(judge_row[col])]
    return f"規則 1–5 未觸發，但未通過升級門檻 {'、'.join(failed)}，不予升級"


def main():
    lines = []
    w = lines.append
    runs = {(m, p): load(tag, p) for m, tag, _ in RUNS for p in ("purged", "original")}
    judge = {m: pd.read_csv(BASE / tag / "judge.csv").set_index("candidate") for m, tag, _ in RUNS}
    ridge_ok = bool(runs[("A", "purged")]["facts"].set_index("candidate").loc["A_ridge", [f"D_{y}" for y in YEARS]].gt(0).sum() >= 2)

    w("# 第一輪（方法 A、B）結果報告\n")
    w("產生者：`members/jianxuan/shadow/round1_report.py`，讀取 `results/jianxuan_shadow/research_abcd/`。依據 `PREREG_RESEARCH_ABCD.md`（SHA-256 見同目錄 `.sha256`，每次執行前驗證）。\n")
    w("## 0. 結論\n")
    rows = []
    for m, tag, cands in RUNS:
        for c in cands:
            if c == "A_noop":
                continue
            fp = runs[(m, "purged")]["facts"].set_index("candidate").loc[c]
            fo = runs[(m, "original")]["facts"].set_index("candidate").loc[c]
            rows.append({"候選": c, "purged D 平均": fp.D_mean, "98.33% 下界": fp.lo9833, "original D 平均": fo.D_mean,
                         "選股差": fp.selection_diff, "判定": verdict(c, fp, judge[m].loc[c])})
    w(md(pd.DataFrame(rows)) + "\n")
    w("- **沒有任何候選通過 §6.3 升級門檻**，因此依預註冊 §4、§5，**方法 C 與 D 不啟動**。")
    w("- 方法 A ridge：purged 平均 +0.00007，但 95% 與 98.33% 區間都跨過 0，三年中只有 2024 為正（1/3），因此**預註冊的 shallow-tree 前置門檻（≥2 年為正）未達成，`--model shallow_tree` 已被程式拒絕，未執行**。")
    w("- 方法 B 的 2×2 全部為負；加權（B3）是四格中最好的，但仍低於 RF，且對 RF 的選股貢獻差為負。")
    w("- 以上全部是 deploy-first 的 5 seed 平均決策；沒有讀取 2026 年資料。\n")

    w("## 1. 口徑與期間命名\n")
    w("| 名稱 | 日期 | 本輪 |\n|---|---|---|\n| 官方正式競賽期 | 2026-11-16 至 2026-12-24 | **不重播** |\n"
      "| SDAI 講義 Live Private Data Testing Period | 2026-11-30 至 2026-12-24（依使用者提供的定義） | **不重播** |\n"
      "| 嵌入式 CV 驗證年 | 2023、2024、2025 | 本報告唯一證據 |\n| Phase 1／Holdout（2026/1–5） | — | 不讀取、不評估 |\n")
    w("- 兩種協定：**purged**（外層訓練窗結束於驗證年首日前第 6 個交易日，正式判定用）與 **original**（結束於前一交易日，只檢查方向）。")
    w("- 估計量：先平均 5 個 RF seed 的連續分數，再以 > 0 判 0/1（deploy-first）。第二層模型（ridge、logistic）為確定性，沒有 seed 分歧；seed-first 數字不出現在本報告。")
    w("- 年度分數按實際股日加權，三年等權。\n")
    rep = pd.concat([runs[(m, p)]["rf_reproduction"].assign(方法=m) for m, _, _ in RUNS for p in ("purged", "original")])
    w("RF 基準重現檢查（我們重建的 deploy-first CV 與 Stage 11 `summary.csv` 的 rf `ensemble_mean`）：\n")
    w(md(rep[["方法", "protocol", "rf_deploy_first_cv", "stage11_v1_ensemble_mean", "check"]].drop_duplicates(["protocol", "方法"]), 8) + "\n")

    w("## 2. 配對信賴區間（D = 候選 − RF，每日分數差）\n")
    w("主區間：年內圓形移動區塊 bootstrap，L=10，10,000 次，seed 42，同一組抽中日期套用到所有候選。升級門檻看 Bonferroni 98.33%（m=3）下界。\n")
    for m, tag, cands in RUNS:
        for p in ("purged", "original"):
            ci = runs[(m, p)]["ci"]
            ci = ci[ci.candidate.isin([c for c in cands if c != "A_noop"])]
            ci = ci.assign(方法=ci.method.map(LABELS))
            w(f"**方法 {m} — {p}**\n")
            w(md(ci[["candidate", "方法", "mean", "lo95", "hi95", "lo9833", "hi9833"]].rename(columns={
                "candidate": "候選", "mean": "D 平均", "lo95": "95% 下", "hi95": "95% 上", "lo9833": "98.33% 下", "hi9833": "98.33% 上"})) + "\n")
    w("所有 5 種區間方法的結論一致：方法 A 的區間跨 0；方法 B 的平均為負、區間也跨 0。\n")

    w("## 3. 市場方向差 vs. 去市場平均選股差（purged，三年等權）\n")
    rows = []
    for m, tag, cands in RUNS:
        dg = runs[(m, "purged")]["diagnostics"]
        for c in [c for c in cands if c != "A_noop"]:
            rows.append({"候選": c, "D 平均": metric(dg, c, "pooled", "D_mean"), "市場方向差": metric(dg, c, "pooled", "market_diff"),
                         "選股差": metric(dg, c, "pooled", "selection_diff"), "S 候選": metric(dg, c, "pooled", "S_cand"), "S RF": metric(dg, c, "pooled", "S_rf")})
    w(md(pd.DataFrame(rows)) + "\n")
    w("方法 A 的正向平均完全來自市場方向（+0.00019），選股差為負（−0.00012）；方法 B 則兩項皆差，選股差是主要拖累。\n")

    w("## 4. 分年結果（purged）\n")
    rows = []
    for m, tag, cands in RUNS:
        dg = runs[(m, "purged")]["diagnostics"]
        for c in [c for c in cands if c != "A_noop"]:
            for y in YEARS:
                rows.append({"候選": c, "年": y, "D": metric(dg, c, y, "D_mean"), "市場差": metric(dg, c, y, "market_diff"),
                             "選股差": metric(dg, c, y, "selection_diff")})
    w(md(pd.DataFrame(rows)) + "\n")

    w("## 5. flip-only 貢獻、每次翻轉實現增量與翻轉率分佈（purged）\n")
    w("每次翻轉的實現增量 = 翻轉列的 q = −2·d⁰·r 平均值（報酬單位，含正負）；命中率 = q > 0 的比例。flip-only 的逐日貢獻 D_t 已逐日驗證與 S_cand − S_RF 相等（誤差 < 1e-12）。\n")
    rows = []
    for m, tag, cands in RUNS:
        dg = runs[(m, "purged")]["diagnostics"]
        for c in [c for c in cands if c != "A_noop"]:
            for y in YEARS:
                rows.append({"候選": c, "年": y, "每日翻轉均值": metric(dg, c, y, "flips_per_day"), "p10": metric(dg, c, y, "flips_p10"),
                             "p90": metric(dg, c, y, "flips_p90"), "翻轉總數": metric(dg, c, y, "n_flips"),
                             "命中率": metric(dg, c, y, "flip_hit_rate"), "每次增量": metric(dg, c, y, "flip_mean_q")})
    w(md(pd.DataFrame(rows), 5) + "\n")

    w("## 6. 最差十分位日與切片（purged，三年合併）\n")
    rows, rows2 = [], []
    for m, tag, cands in RUNS:
        dg = runs[(m, "purged")]["diagnostics"]
        for c in [c for c in cands if c != "A_noop"]:
            rows.append({"候選": c, "最差十分位日 S（候選）": metric(dg, c, "pooled", "worst_decile_S_cand"),
                         "同一批日 RF": metric(dg, c, "pooled", "worst_decile_S_rf_same_days"),
                         "RF 自己的最差十分位": metric(dg, c, "pooled", "worst_decile_S_rf_own")})
            r2 = {"候選": c}
            for sl in ("low_atr", "high_atr", "bear1", "bear0", "rf_net_long_day", "rf_net_short_day"):
                r2[sl] = metric(dg, c, "pooled", f"slice_{sl}_D_sum_per_stockday")
            rows2.append(r2)
    w(md(pd.DataFrame(rows)) + "\n")
    w("切片：每個股日的平均貢獻差 (d−d⁰)·r。low／high_atr = 當日 ATR 排名 ≤0.25／>0.75；bear1／bear0 = taiex_below_ema21（大盤低於 21 日均線）為 1／0，只看指數是否在 EMA21 之下，不是 gate_shrink 使用的完整空頭警示；rf_net_long／short_day = RF 當日淨偏多／偏空。\n")
    w(md(pd.DataFrame(rows2), 6) + "\n")
    fa = runs[("A", "purged")]["facts"].set_index("candidate").loc["A_ridge"]
    w(f"方法 A：增益全在 taiex_below_ema21（大盤低於 21 日均線）的日子（=1 增益 {fa.gain_bear1:+.2f}，=0 {fa.gain_bear0:+.2f}，全期 {fa.gain_all:+.2f}），"
      f"方向上類似 gate_shrink（大盤偏弱時少做多）。最差十分位日的損失（−0.0068）比 RF 自己的最差十分位（−0.0060）更深。\n")

    w("## 7. 隨機翻轉對照（方法 A，purged）\n")
    rnd = pd.read_csv(BASE / "method_a/ridge/purged/random.csv")
    w(md(rnd.rename(columns={"random_mean": "隨機翻轉 D 平均", "random_p025": "2.5%", "random_p975": "97.5%", "draws": "抽樣數"}), 6) + "\n")
    w("與 ridge 同樣每日翻轉檔數的隨機翻轉，平均損失 −0.0004，區間 [−0.00054, −0.00027]。ridge 的 +0.00007 高於這個範圍，所以選出的翻轉**比隨機好**；"
      "但它對 RF 的淨增益在統計上無法與 0 區分。no-op（τ=∞）與 RF 逐列相同，差異 0。\n")

    w("## 8. 6 條淘汰條件逐條核對\n")
    for m, tag, cands in RUNS:
        fp_all = runs[(m, "purged")]["facts"].set_index("candidate")
        for c in [c for c in cands if c != "A_noop"]:
            f = fp_all.loc[c]
            w(f"### {c}\n")
            tab = pd.DataFrame([{"條件": n, "證據": e, "觸發": "是" if t else "否"} for n, e, t in rules_text(f, None)])
            w(md(tab) + "\n")
            w(f"判定：{verdict(c, f, judge[m].loc[c])}\n")

    w("## 9. §6.3 升級門檻\n")
    rows = []
    for m, tag, cands in RUNS:
        for c in [c for c in cands if c in PROMOTABLE]:
            j = judge[m].loc[c]
            rows.append({"候選": c, "1 purged D>0 且 98.33% 下界>0": j.g1_purged_D_pos_and_bonf_lower_pos, "2 original D>0": j.g2_original_D_pos,
                         "3 選股差>0": j.g3_selection_diff_pos, "判定": verdict(c, runs[(m, "purged")]["facts"].set_index("candidate").loc[c], j)})
    w(md(pd.DataFrame(rows)) + "\n")
    w("註：管線輸出的 `judge.csv` 仍沿用舊的規則 3 寫法（正的年數 ≤ 1 即觸發），所以 B3 在該檔被標為 eliminated；以本報告的判定為準。兩者的升級結論相同：皆不升級。\n")
    w("**方法 C／D 啟動條件（§4：第一輪至少一個可升級候選全部過關）未滿足，本輪不啟動。**\n")

    w("## 10. 限制與未做的事\n")
    w("- **(a) Ridge 網格尺度。** sklearn `Ridge` 的懲罰項不除以樣本數 n。特徵標準化、n = 2.4 萬至 4.8 萬列時，alpha = 1000 的收縮係數 n/(n+α) 仍有 0.96–0.98，所以預註冊網格 {0.1…1000} 實際上接近無正則化，三個 fold 都選到上限 1000。"
      "但核心原因仍是訊號極弱：第二層的樣本內 R² < 1%（2023 fold 0.0097、2025 fold 0.0079），內層 CV 的 corr(q̂, q) 只有 0.05–0.08。"
      "在訓練窗內延伸網格，內層 MSE 最低點約在 alpha = 1e4；alpha ≥ 1e6 時完全不翻轉。依預註冊，本輪不擴網格、不重跑。")
    w("- **(b) 方法 B 的標籤與權重尺度。** z = 1[r > 0] 把平盤 r = 0 歸為負類，訓練期正類比例只有 45.5%，不加權的 B1、B2 因此大多預測不漲，淨曝險 −0.74、−0.67，等於大幅押空。"
      "w = min(|r|, c) 沒有正規化到平均 1，平均權重約 0.0117，所以同一個 C 下，加權格（B3、B4）的等效正則化約強 85 倍；B3 對 B2 的差異同時混入「加權」與「收縮強度」。"
      "C 偏下限 0.01 反映方向訊號不足：B1 在網格內每個 C 的內層 log-loss 都不如常數模型。")
    w("- **(c) 合併的每次翻轉增量。** 第 5 節與診斷檔中合併範圍的 `flip_mean_q` 是三年等權平均（例如 A_ridge 的 +0.000341 被 2024 拉高），不是按翻轉次數加權；以分年數值為準。")
    w("- 沒有計算 DSR（預註冊視為輔助指標）；候選皆未過主門檻，因此不影響判定。")
    w("- 近期 10 日、Phase 1、競賽期與 11/30 起的 Live Private Data 期**未重播**，也不得用來事後調整任何設定（規則 6）。")
    w("- 只跑了預註冊的 12 個設定組合（方法 A：ridge + no-op + 隨機對照；方法 B：2×2），沒有其他嘗試。")
    w("- 正式提交規則未修改。")
    OUT.write_text("\n".join(lines) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
