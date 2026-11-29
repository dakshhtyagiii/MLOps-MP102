"""Inspect train.csv for the seven data quality issues."""

import hashlib
import pandas as pd
import yaml


def load_params(path: str = "params.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def inspect_all(params_path: str = "params.yaml") -> None:
    params = load_params(params_path)
    train_path = params["data"]["train_path"]
    later_path = params["data"]["later_path"]
    holdout_path = params["data"]["holdout_path"]

    sha256 = hashlib.sha256(open(train_path, "rb").read()).hexdigest()
    print(f"train.csv sha256: {sha256}")

    train = pd.read_csv(train_path)
    later = pd.read_csv(later_path)
    holdout = pd.read_csv(holdout_path)

    print(f"Shapes -> train: {train.shape}, later: {later.shape}, holdout: {holdout.shape}")
    print("\n1. LEAKING COLUMN CHECK:")
    extra_cols = set(train.columns) - set(holdout.columns) - {params["features"]["target"]}
    print("Columns in train but not holdout (excluding target):", extra_cols)
    for col in extra_cols:
        if pd.api.types.is_numeric_dtype(train[col]):
            corr = train[col].corr(train[params["features"]["target"]])
            print(f"  {col} corr with target: {corr:.6f}")

    print("\n2. UNIT MIXUP CHECK (per tower):")
    num_cols = params["features"]["numeric"]
    for col in num_cols:
        stats = train.groupby("tower")[col].agg(["min", "mean", "max"])
        print(f"--- {col} ---")
        print(stats)

    print("\n3. SENTINEL VALUE CHECK:")
    for col in num_cols:
        vc = train[col].value_counts().head(5)
        min_v, max_v = train[col].min(), train[col].max()
        print(f"  {col}: min={min_v}, max={max_v}, top_counts={vc.to_dict()}")

    print("\n4. DUPLICATE ROWS CHECK:")
    print(f"  df.duplicated().sum() = {train.duplicated().sum()}")

    print("\n5. STUCK SENSOR CHECK (sorted by date):")
    train_sorted = train.sort_values("date").reset_index(drop=True)
    for col in num_cols:
        s = train_sorted[col]
        runs = s.ne(s.shift()).cumsum()
        run_lengths = train_sorted.groupby(runs).agg(
            val=(col, "first"),
            count=(col, "size"),
            start_date=("date", "first"),
            end_date=("date", "last"),
        )
        longest = run_lengths.sort_values("count", ascending=False).head(3)
        print(f"  {col} top runs:\n{longest.to_string(index=False)}")

    print("\n6. TARGET TYPOS CHECK:")
    t_sorted = train[params["features"]["target"]].sort_values(ascending=False).reset_index(drop=True)
    print("  Top 15 target values:", t_sorted.head(15).tolist())
    print("  Next 10 target values:", t_sorted.iloc[15:25].tolist())

    print("\n7. SPELLING VARIANTS CHECK:")
    for col in params["features"]["categorical"]:
        print(f"  train {col}: {train[col].value_counts(dropna=False).to_dict()}")
        print(f"  later {col}: {later[col].value_counts(dropna=False).to_dict()}")


if __name__ == "__main__":
    inspect_all()
