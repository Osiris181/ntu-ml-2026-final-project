"""Render the verified permutation summary for the report."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "results/jianxuan_stage10_pi"
MODELS = {"base":"Retail RF", "equal_wyckoff":"RF + Wyckoff blend", "market_offset":"RF + market mean",
          "sign_classifier":"RF classifier", "weighted_classifier":"Weighted RF classifier",
          "lgbm_a":"LightGBM A", "ridge_alpha":"Ridge", "lstm_e12":"LSTM E12"}
GROUPS = {"price_activity":"Prices &\nactivity", "institutional":"Institutional\nflows",
          "candle_volume":"Candles &\nvolume", "margin":"Margin &\nshort sales", "daytrade":"Day trading",
          "wyckoff":"Wyckoff", "global":"Global\nmarkets"}


def main():
    with (OUT / "comparison.csv").open() as f:
        rows = {row["model"]:row for row in csv.DictReader(f)}
    values = np.array([[float(rows[m][g]) if rows[m][g] else np.nan for g in GROUPS] for m in MODELS]) * 10000
    bound = np.nanmax(np.abs(values))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#ececec")
    fig, ax = plt.subplots(figsize=(9,4.7),layout="constrained")
    ax.imshow(values,cmap=cmap,vmin=-bound,vmax=bound,aspect="auto")
    for i,j in np.ndindex(values.shape):
        x = values[i,j]
        label = f"{x:+.2f}" if np.isfinite(x) else "—"
        ax.text(j,i,label,ha="center",va="center",fontsize=10,
                color="white" if abs(x)>.67*bound else "#172027")
    ax.set_xticks(range(len(GROUPS)),GROUPS.values(),fontsize=9)
    ax.set_yticks(range(len(MODELS)),MODELS.values(),fontsize=10)
    ax.tick_params(length=0,pad=6)
    ax.xaxis.tick_top()
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Official score decrease after permuting each feature group",loc="left",pad=12)
    ax.set_xlabel("Basis points per stock-day (1 bp = 0.0001). Equal-weight mean of 2023–2025 CV folds.\n"
                  "Positive = lower score after permutation. Dash = group absent. Global markets use date blocks.",
                  loc="left",fontsize=9,labelpad=10)
    fig.savefig(OUT / "group_importance.svg",bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
