"""Replay a CV session with changed same-day inputs and a next-session positive control."""
from pathlib import Path
import tempfile

import pandas as pd

from members.jianxuan.stage9.common9 import build_features
from shared.data_loader import KEYS, load_global, load_market

ROOT = Path(__file__).resolve().parents[3]
DAY = pd.Timestamp("2023-11-15")


def shock(frame, columns):
    changed = frame.copy()
    mask = changed["date"].eq(DAY) & changed["stock_id"].eq("2330")
    if mask.sum() != 1:
        raise ValueError("Expected exactly one 2330 source row for the test session")
    for column in columns:
        changed.loc[mask, column] = 2 * changed.loc[mask, column] + 1
    return changed


def main():
    market = load_market(ROOT / "data")
    market = market.loc[market["date"].between("2023-08-01", "2023-11-16")].copy()
    global_data = load_global(ROOT / "data")
    global_data = global_data.loc[global_data["date"].between("2023-07-01", "2023-11-16")].copy()
    archive = ROOT / "results/jianxuan_stage10_inputs"
    with tempfile.TemporaryDirectory() as tmp:
        before, after = (Path(tmp) / part for part in ("before", "after"))
        before.mkdir()
        after.mkdir()
        for name in ("margin.csv", "daytrade.csv"):
            source = pd.read_csv(archive / (name + ".gz"), dtype={"stock_id": str}, parse_dates=["date"])
            source = source.loc[source["date"].between(market["date"].min(), market["date"].max())]
            source.to_csv(before / name, index=False)
            shock(source, source.select_dtypes("number").columns).to_csv(after / name, index=False)
        original = build_features(market, global_data, {"wyckoff"}, before).set_index(KEYS)
        changed = shock(market, market.select_dtypes("number").columns.difference(["y"]))
        g = global_data.copy()
        cols = g.select_dtypes("number").columns
        g.loc[g["date"].eq(DAY), cols] *= 2
        perturbed = build_features(changed, g, {"wyckoff"}, after).set_index(KEYS)
    day = original.index.get_level_values("date")
    pd.testing.assert_frame_equal(original.loc[day == DAY], perturbed.loc[day == DAY], check_exact=True)
    next_session = day > DAY
    differences = (original.loc[next_session].ne(perturbed.loc[next_session])
                   & ~(original.loc[next_session].isna() & perturbed.loc[next_session].isna()))
    assert differences.any().any(), "Next-session positive control did not change"
    print("date", DAY.date(), "unchanged_stock_rows", (day == DAY).sum(),
          "next_session_changed_cells", differences.sum().sum())


if __name__ == "__main__":
    main()
