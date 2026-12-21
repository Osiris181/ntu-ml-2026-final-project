import numpy as np
import pandas as pd

from members.jianxuan.stage11.features_s11 import make_features, OHLC, STRUCTURE, TUG


def candles():
    rng = np.random.default_rng(42)
    frames = []
    for name in ("A", "B"):
        days = pd.bdate_range("2020-01-01", periods=40)
        close = 100 + np.cumsum(rng.normal(-0.3, 1.6, len(days)))
        op = close + rng.normal(0.5, 1, len(days))
        frames.append(pd.DataFrame({"stock_id": name, "date": days, "etl:adj_open": op,
                                    "etl:adj_close": close, "etl:adj_high": np.maximum(op,close)+1.5,
                                    "etl:adj_low": np.minimum(op,close)-1}))
    return pd.concat(frames, ignore_index=True)


def test_mutating_target_prices_cannot_change_any_feature():
    raw = candles()
    day = raw.date.max() - pd.offsets.BDay(1)
    baseline = make_features(raw)
    raw.loc[raw.date == day, list(OHLC)] = 99999
    after = make_features(raw)
    pd.testing.assert_frame_equal(after[after.date <= day], baseline[baseline.date <= day])
    assert baseline.loc[baseline.date == day, list(TUG + STRUCTURE)].notna().all().all()


def test_compounding_ranks_structure_and_stock_session_alignment():
    raw = candles()
    # One missed session exercises per-stock shift and rolling windows.
    raw = raw.drop(raw[(raw.stock_id == "A") & (raw.date == raw.date.unique()[-3])].index)
    got = make_features(raw.sample(frac=1, random_state=17))
    last = got[got.date == got.date.max()].set_index("stock_id")
    for symbol, prices in raw.groupby("stock_id"):
        known = prices.iloc[:-1]
        o, h, c = (known["etl:adj_" + name] for name in ("open", "high", "close"))
        gap = o / c.shift()
        assert np.isclose(last.loc[symbol,"overnight_ret_1d"], gap.iloc[-1]-1)
        for n in (5,20):
            assert np.isclose(last.loc[symbol,f"cum_intraday_{n}d"], (c/o).tail(n).prod()-1)
            assert np.isclose(last.loc[symbol,f"cum_overnight_{n}d"], gap.tail(n).prod()-1)
        assert np.isclose(last.loc[symbol,"tug_of_war_20d"], ((c/o).tail(20).prod()-gap.tail(20).prod()))
        ema = c.ewm(span=21, adjust=False).mean()
        bear = (ema.iloc[-1] < ema.iloc[-6] and h.iloc[-1] >= .995 * ema.iloc[-1]
                and c.iloc[-1] < min(o.iloc[-1], ema.iloc[-1]))
        assert last.loc[symbol,STRUCTURE[0]] == int(bear)
        x = np.arange(20)
        closes = c.tail(20).to_numpy()
        residuals = closes - np.polyval(np.polyfit(x, closes, 1), x)
        assert np.isclose(last.loc[symbol,STRUCTURE[1]], residuals[-1]/np.sqrt(sum(residuals**2)/18))
    np.testing.assert_allclose(last.rank_tug_of_war_20d, last.tug_of_war_20d.rank(pct=True))
    assert got.groupby("stock_id").head(21).cum_overnight_20d.isna().all()
