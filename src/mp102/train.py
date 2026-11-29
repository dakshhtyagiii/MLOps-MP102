"""Train candidate models, track with MLflow, and register v1 champion."""

import hashlib
from pathlib import Path
import joblib
import mlflow
from mlflow.tracking import MlflowClient
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import yaml

from src.mp102.clean import clean_dataframe


def load_params(path: str = "params.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def build_pipeline(candidate: dict, num_cols: list, cat_cols: list, random_state: int) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )
    name = candidate["name"]
    if name == "ridge":
        reg = Ridge(alpha=candidate["alpha"], random_state=random_state)
    elif name == "random_forest":
        reg = RandomForestRegressor(
            n_estimators=candidate["n_estimators"],
            max_depth=candidate["max_depth"],
            random_state=random_state,
            n_jobs=-1,
        )
    elif name == "gradient_boosting":
        reg = GradientBoostingRegressor(
            n_estimators=candidate["n_estimators"],
            learning_rate=candidate["learning_rate"],
            max_depth=candidate["max_depth"],
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unknown model candidate: {name}")

    return Pipeline([("prep", preprocessor), ("model", reg)])


def train_v1(params_path: str = "params.yaml") -> dict:
    params = load_params(params_path)
    train_path = params["data"]["train_path"]
    later_path = params["data"]["later_path"]
    num_cols = params["features"]["numeric"]
    cat_cols = params["features"]["categorical"]
    target_col = params["features"]["target"]
    feature_cols = num_cols + cat_cols

    data_sha256 = hashlib.sha256(open(train_path, "rb").read()).hexdigest()

    raw_train = pd.read_csv(train_path)
    clean_train = clean_dataframe(raw_train, is_train=True)
    Path(params["data"]["cleaned_train_path"]).parent.mkdir(parents=True, exist_ok=True)
    clean_train.to_csv(params["data"]["cleaned_train_path"], index=False)

    later_df = clean_dataframe(pd.read_csv(later_path), is_train=False)

    X_train, y_train = clean_train[feature_cols], clean_train[target_col]
    X_later, y_later = later_df[feature_cols], later_df[target_col]

    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(params["mlflow"]["experiment_name"])

    best_mae = float("inf")
    best_run_id = None
    best_pipe = None
    best_name = None

    for cand in params["model"]["candidates"]:
        with mlflow.start_run(run_name=f"v1_{cand['name']}") as run:
            pipe = build_pipeline(cand, num_cols, cat_cols, params["model"]["random_state"])
            pipe.fit(X_train, y_train)

            mae_train = mean_absolute_error(y_train, pipe.predict(X_train))
            mae_later = mean_absolute_error(y_later, pipe.predict(X_later))

            mlflow.log_param("data_sha256", data_sha256)
            mlflow.log_param("model_type", cand["name"])
            for k, v in cand.items():
                if k != "name":
                    mlflow.log_param(k, v)

            mlflow.log_metric("mae_train", mae_train)
            mlflow.log_metric("mae_later", mae_later)
            mlflow.sklearn.log_model(pipe, name="model", serialization_format="cloudpickle")

            print(f"Run {cand['name']} -> mae_train={mae_train:.2f}, mae_later={mae_later:.2f}, run_id={run.info.run_id}")
            if mae_later < best_mae:
                best_mae = mae_later
                best_run_id = run.info.run_id
                best_pipe = pipe
                best_name = cand["name"]

    reg_name = params["mlflow"]["registered_model_name"]
    model_uri = f"runs:/{best_run_id}/model"
    mv = mlflow.register_model(model_uri=model_uri, name=reg_name)

    client = MlflowClient()
    client.set_registered_model_alias(reg_name, "champion", mv.version)

    Path(params["artifacts"]["model_path"]).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, params["artifacts"]["model_path"])

    print(f"\nBest v1 model: {best_name} (mae_later={best_mae:.2f})")
    print(f"Registered {reg_name} version {mv.version} with alias @champion")
    return {
        "experiment_name": params["mlflow"]["experiment_name"],
        "best_run_id": best_run_id,
        "registered_model_name": reg_name,
        "champion_version": int(mv.version),
    }


if __name__ == "__main__":
    train_v1()
