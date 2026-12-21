"""Generate submission CSV from a saved model artifact.

Examples:
    uv run python -m members.jianxuan.final.predict --config regressor__top_half \
        --output submissions/jianxuan_rf_final_regressor_phase1.csv
    uv run python -m members.jianxuan.final.predict --config alpha__top_half \
        --output submissions/jianxuan_rf_final_alpha_phase1.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd

from members.jianxuan.final.features import prediction_features
from members.jianxuan.final.model import CONFIGS, FinalPreprocessor, FittedModel
from members.jianxuan.final.save_model import ARTIFACT_VERSION
from shared.data_loader import KEYS, load_metadata
from shared.preprocessing import F0_FEATURES
from shared.submission import load_submission_template, write_submission


def load_artifact(artifact_dir: Path) -> tuple[FittedModel, dict]:
    manifest_path = artifact_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"找不到模型設定檔 {manifest_path}，請先執行 save_model.py 訓練並儲存模型。")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config_id = manifest.get("config_id")
    if manifest.get("artifact_version") != ARTIFACT_VERSION or config_id not in CONFIGS:
        raise ValueError(f"不支援的模型版本或設定名稱: {config_id}")

    config = CONFIGS[config_id]
    preprocessor = FinalPreprocessor.from_state(
        json.loads((artifact_dir / "preprocessor.json").read_text(encoding="utf-8"))
    )

    if preprocessor.feature_names_ != manifest.get("transformed_feature_order"):
        print("[Warning] 前處理特徵欄位與當初儲存時不完全一致，若剛修改過特徵工程請確認已重跑 save_model.py。")

    forest = joblib.load(artifact_dir / "forest.joblib")
    return FittedModel(config, preprocessor, forest, manifest["target_info"]), manifest


def template_rows(features: pd.DataFrame, ids: list[str], dates: list[str]) -> pd.DataFrame:
    keys = pd.MultiIndex.from_product([ids, pd.to_datetime(dates)], names=KEYS).to_frame(index=False)
    rows = keys.merge(features, on=KEYS, how="left", validate="one_to_one", indicator=True)
    missing = rows.loc[rows["_merge"] != "both", KEYS]
    if not missing.empty:
        raise ValueError(f"特徵表缺少 {len(missing)} 筆目標列，例如: {missing.iloc[0].tolist()}")

    rows = rows.drop(columns="_merge").sort_values(["date", "stock_id"]).reset_index(drop=True)
    numeric = rows.loc[:, [c for c in F0_FEATURES if c not in ("stock_id", "day_of_week")]]
    if numeric.isna().all(axis=1).any():
        raise ValueError("目標日期的特徵全為空值，請確認 --update-dir 是否有放入最新更新資料。")
    return rows


def predict(artifact_dir: Path, template: Path, output: Path, data_dir: Path, update_dir: Path,
            scores_path: Path | None = None) -> Path:
    model, manifest = load_artifact(artifact_dir)
    target_ids, _ = load_metadata(data_dir)
    ids, dates = load_submission_template(template, target_ids)
    if min(pd.to_datetime(dates)) <= pd.Timestamp(manifest["train_end"]):
        raise ValueError(f"範本日期 {min(dates)} 不晚於此模型的訓練結束日 {manifest['train_end']}："
                         "模型看過這些日期的答案，不能用來預測（例如延長訓練的模型不可產生 Phase 1 檔案）。")
    rows = template_rows(prediction_features(data_dir, update_dir, template), ids, dates)

    scores = model.scores(rows)
    if not np.isfinite(scores).all():
        raise ValueError("模型預測分數包含 NaN 或無限大數值")

    predictions = rows[KEYS].assign(score=scores, predicted_y=model.predict(rows))
    if not predictions.groupby("date")["predicted_y"].sum().eq(len(ids) // 2).all():
        raise ValueError("top_half 規則異常：每日預測為 1 的檔數不等於 25 檔")

    path = write_submission(predictions, template, output, target_ids)
    if scores_path is not None:
        predictions.assign(config_id=manifest["config_id"]).to_csv(scores_path, index=False)
    print(f"{manifest['config_id']}: 完成 {len(dates)} 天 x {len(ids)} 檔股票預測 -> {path}")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=list(CONFIGS), required=True)
    parser.add_argument("--artifact-root", type=Path, default=PROJECT_ROOT / "results/jianxuan_rf_final_artifact_v3")
    parser.add_argument("--template", type=Path, default=PROJECT_ROOT / "sample_submission.csv")
    parser.add_argument("--output", type=Path, required=True, help="輸出 CSV 路徑")
    parser.add_argument("--scores", type=Path, default=None, help="選填：輸出原始連續預測分數（供多模型 Ensemble 使用）")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--update-dir", type=Path, default=PROJECT_ROOT / "updated_data_7_Nov/data")
    args = parser.parse_args()
    predict(args.artifact_root / args.config, args.template, args.output, args.data_dir, args.update_dir, args.scores)