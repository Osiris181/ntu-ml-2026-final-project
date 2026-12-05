"""Isolated single-session replay of the locked Mac screen champion."""
import csv
import json
import shutil
import os
import sys
import subprocess
import signal
import time
import fcntl

from members.jianxuan.stage11 import mac_screen as m

pd = m.pd
OLD = m.R
OUT = OLD.with_name(OLD.name + "_1127")
NAME = "recent_2026-11-27"
DAY = "2026-11-26"
SUPPLEMENT = m.RESULTS / "jianxuan_stage11_1201/inputs/sbl.csv"


def snapshot():
    folder = OUT / "inputs"
    folder.mkdir(exist_ok=True)
    for name in ("margin", "per", "dividend", "daytrade"):
        link = folder / f"{name}.csv"
        if not link.exists():
            link.symlink_to(m.FIN / link.name)
        assert link.resolve() == m.FIN / link.name
    with SUPPLEMENT.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["date"] == DAY]
    ids = set(map(str, json.loads((m.ROOT / "data/info.json").read_text())["Top100@Y"]))
    assert len(rows) == len(ids) == 100 and {r["stock_id"] for r in rows} == ids
    with (m.FIN / "sbl.csv").open() as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        last = {r["stock_id"]: r for r in reader if r["date"] >= "2026-11-25"}
    assert set(last) == ids and all(r["date"] == "2026-11-25" for r in last.values())
    original = m.FIN / "sbl.csv"
    with original.open() as stream:
        assert max(r["date"] for r in csv.DictReader(stream)) == "2026-11-25"
    scratch = folder / "sbl.tmp"
    shutil.copyfile(original, scratch)
    with scratch.open("rb+") as stream:
        stream.seek(-1, 2)
        if stream.read(1) != b"\n":
            stream.write(b"\n")
    with scratch.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        for r in rows:
            for k in ("SBLShortSalesPreviousDayBalance", "SBLShortSalesCurrentDayBalance", "SBLShortSalesShortSales"):
                assert int(r[k]) >= 0
            assert int(r["SBLShortSalesPreviousDayBalance"]) == int(last[r["stock_id"]]["SBLShortSalesCurrentDayBalance"])
            writer.writerow({k: r[k] for k in fields})
    scratch.replace(folder / "sbl.csv")
    return folder


def replay():
    market, glob = m.inputs()
    w = m.make_windows_cached()[NAME]
    assert str(w.train_end.date()) == DAY and len(w.expected) == 50
    ctx = m.Context(market, glob, {NAME: w})
    locked = json.loads((OLD / "step4/winner.json").read_text())["winner"]
    winner = m.Candidate(**locked)
    assert winner.views == ["base", "futures", "sbl"] and winner.rule == "base_natural"
    for view in ("base", "futures"):
        dest = OUT / "scores" / NAME / view
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.symlink_to(OLD / "scores" / NAME / view)
        assert dest.resolve() == OLD / "scores" / NAME / view
        for seed in m.E1_SEEDS:
            hit = m.cached_score(view, w, seed)
            if hit is None:
                raise ValueError(f"Original cache signature mismatch: {view} {seed}")
            ctx.score_memory[view, NAME, seed] = hit[0]
    folder = snapshot()
    m.R, m.FIN = OUT, folder
    cov = m.recent_coverage(ctx, ["sbl"])
    extra = cov[cov.field.isin(m.EXTRAS["sbl"])]
    assert len(extra) == 4 and extra.n_available.eq(50).all()
    assert cov.source_date_min.eq(w.train_end).all() and cov.source_date_max.eq(w.train_end).all()
    for seed in m.E1_SEEDS:
        hit = m.cached_score("sbl", w, seed)
        frame = hit[0] if hit else m.fit_or_load("sbl", w, seed, reuse=False)
        ctx.score_memory["sbl", NAME, seed] = frame
    daily = m.evaluate(ctx, [m.CONTROL, winner, m.ZERO], [w], "step5", names=(None, None, None)).daily
    previous = m.csv_scores(OLD / "step5/recent_daily.csv")
    assert previous.date.max() < w.dates[0] and previous.date.nunique() == 9
    previous["train_end"] = pd.to_datetime(previous.train_end)
    merged = pd.concat([previous, daily], ignore_index=True).sort_values("date", kind="stable")
    groups = merged.groupby(["candidate_id", "estimand"])
    assert len(groups) == 6 and groups.date.nunique().eq(10).all() and groups.size().eq(10).all()
    assert merged.n_eval.eq(50).all()
    merged["cumulative"] = groups.score.cumsum()
    m.artifact(ctx, "step5/recent_daily.csv", merged, ["step5/oof/" + NAME + ".csv.gz"])
    old_cov = pd.read_csv(OLD / "step5/recent_coverage.csv", parse_dates=["date","source_date_min","source_date_max"])
    mask = old_cov.window.eq(NAME) & old_cov.view.eq("sbl")
    assert set(old_cov.loc[mask, "field"]) == set(cov.field)
    coverage = pd.concat([old_cov[~mask], cov], ignore_index=True)
    m.artifact(ctx, "step5/recent_coverage.csv", coverage)
    dep = merged[merged.estimand.eq("deploy_first")]
    wide = dep.pivot(index="date", columns="candidate_id", values="score")
    report = ["# 11/16–11/27 逐日滾動診斷", "",
              "沿用[原快篩報告](../jianxuan_stage11_mac_screen/summary_report.md)已鎖定的模型。"
              "前九日沿用原表。11/27 訓練截至 11/26；借券補列為事後取得的歷史快照。"
              "每個交易日評估 50 檔，五個 seed 平均後以 α > 0 判方向。", "",
              "| 日期 | RF natural | base＋futures＋sbl | All-Zero |",
              "|---|---:|---:|---:|"]
    for label, row in [*((str(d.date()), r) for d, r in wide.iterrows()), ("十日累計", wide.sum())]:
        report.append(f"| {label} | {row[m.CONTROL.id]:.8f} | {row[winner.id]:.8f} | {row[m.ZERO.id]:.8f} |")
    report.extend(["", "四個 SBL 衍生欄位於 11/27 各覆蓋 50/50。正式換模維持 No-Go；此窗口僅供診斷。",
                   "", "[逐日與累計](step5/recent_daily.csv) · [逐欄覆蓋](step5/recent_coverage.csv)"])
    m.artifact(ctx, "summary_report.md", "\n".join(report) + "\n", ["step5/recent_daily.csv","step5/recent_coverage.csv"])
    print("\n".join(report), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        replay()
    else:
        OUT.mkdir(exist_ok=True)
        with (OUT / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            while m.production_busy():
                time.sleep(1)
            p = subprocess.Popen([sys.executable, "-u", "-m", __spec__.name, "--worker"], start_new_session=True)
            paused = False
            try:
                while p.poll() is None:
                    busy = m.production_busy()
                    if busy != paused:
                        os.killpg(p.pid, signal.SIGSTOP if busy else signal.SIGCONT)
                        paused = busy
                    time.sleep(1)
                sys.exit(p.returncode)
            finally:
                if p.poll() is None:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
