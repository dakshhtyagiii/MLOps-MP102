"""Drift monitoring (PSI), group MAE, v2 retraining, promotion, and holdout prediction."""

import hashlib
from pathlib import Path
import joblib
import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
import yaml

from src.mp102.clean import clean_dataframe
from src.mp102.train import build_pipeline


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) with quantile bins."""
    quantiles = np.linspace(0, 1, bins + 1)
    bin_edges = np.unique(np.quantile(expected, quantiles))
    if len(bin_edges) < 2:
        return 0.0
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=bin_edges)
    act_counts, _ = np.histogram(actual, bins=bin_edges)

    eps = 1e-6
    exp_pct = np.maximum(exp_counts / len(expected), eps)
    act_pct = np.maximum(act_counts / len(actual), eps)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def run_monitoring_and_retrain(params_path: str = "params.yaml") -> None:
    with open(params_path, "r") as f:
        params = yaml.safe_load(f)

    num_cols = params["features"]["numeric"]
    cat_cols = params["features"]["categorical"]
    target_col = params["features"]["target"]
    feature_cols = num_cols + cat_cols

    clean_train = pd.read_csv(params["data"]["cleaned_train_path"])
    later_df = clean_dataframe(pd.read_csv(params["data"]["later_path"]), is_train=False)
    v1_model = joblib.load(params["artifacts"]["model_path"])

    # 1. PSI per numeric column
    psi_results = {}
    for col in num_cols:
        psi_val = compute_psi(
            clean_train[col].to_numpy(),
            later_df[col].to_numpy(),
            bins=params["monitoring"]["psi_bins"],
        )
        psi_results[col] = round(psi_val, 6)
    most_drifted = max(psi_results, key=psi_results.get)

    # 2. v1 MAE per tower
    mae_by_group = {}
    for tower_val, grp in later_df.groupby(params["features"]["group_col"]):
        preds = v1_model.predict(grp[feature_cols])
        mae_by_group[tower_val] = round(float(mean_absolute_error(grp[target_col], preds)), 4)
    worst_served = max(mae_by_group, key=mae_by_group.get)

    # 3. Sort later.csv by date, split 70/30
    later_sorted = later_df.sort_values(params["features"]["date_col"]).reset_index(drop=True)
    split_idx = int(len(later_sorted) * params["monitoring"]["retrain_split_ratio"])
    later_train = later_sorted.iloc[:split_idx]
    later_check = later_sorted.iloc[split_idx:]

    retrain_df = pd.concat([clean_train, later_train], ignore_index=True)

    # 4. Retrain v2
    data_sha256 = hashlib.sha256(open(params["data"]["train_path"], "rb").read()).hexdigest()
    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(params["mlflow"]["experiment_name"])

    ridge_cand = params["model"]["candidates"][0]
    v2_pipe = build_pipeline(ridge_cand, num_cols, cat_cols, params["model"]["random_state"])
    v2_pipe.fit(retrain_df[feature_cols], retrain_df[target_col])

    mae_v1_check = float(mean_absolute_error(later_check[target_col], v1_model.predict(later_check[feature_cols])))
    mae_v2_check = float(mean_absolute_error(later_check[target_col], v2_pipe.predict(later_check[feature_cols])))

    with mlflow.start_run(run_name="v2_retrain_ridge") as run:
        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_param("model_type", "ridge_v2")
        mlflow.log_metric("mae_v1_on_check", mae_v1_check)
        mlflow.log_metric("mae_v2_on_check", mae_v2_check)
        mlflow.sklearn.log_model(v2_pipe, name="model", serialization_format="cloudpickle")
        v2_run_id = run.info.run_id

    reg_name = params["mlflow"]["registered_model_name"]
    mv2 = mlflow.register_model(model_uri=f"runs:/{v2_run_id}/model", name=reg_name)

    # 5. Promotion rule: >= 12% lower MAE
    improvement = (mae_v1_check - mae_v2_check) / mae_v1_check
    if improvement >= params["monitoring"]["promotion_min_improvement"]:
        decision = "promote"
        champion_version = int(mv2.version)
        MlflowClient().set_registered_model_alias(reg_name, "champion", mv2.version)
        joblib.dump(v2_pipe, params["artifacts"]["model_path"])
        champion_model = v2_pipe
    else:
        decision = "keep"
        champion_version = 1
        champion_model = v1_model

    # 6. Holdout predictions
    holdout_df = clean_dataframe(pd.read_csv(params["data"]["holdout_path"]), is_train=False)
    holdout_preds = champion_model.predict(holdout_df[feature_cols])
    pred_out = pd.DataFrame({
        "record_id": holdout_df[params["features"]["id_col"]],
        "prediction": np.round(holdout_preds, 2),
    })
    pred_path = Path(params["artifacts"]["predictions_path"])
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    pred_out.to_csv(pred_path, index=False)

    print("PSI:", psi_results)
    print("Most drifted:", most_drifted)
    print("MAE by group:", mae_by_group)
    print("Worst served:", worst_served)
    print(f"mae_v1_on_check={mae_v1_check:.4f}, mae_v2_on_check={mae_v2_check:.4f}, improvement={improvement:.2%}")
    print(f"Decision: {decision}, champion_version: {champion_version}")
    print(f"Saved {len(pred_out)} holdout predictions to {pred_path}")


if __name__ == "__main__":
    run_monitoring_and_retrain()
