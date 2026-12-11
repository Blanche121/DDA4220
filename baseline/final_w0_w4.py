"""Final validation stage: reuse midterm W0/W1 and fit W2-W4 only.

Run from the repository root: python baseline/final_w0_w4.py
No test evaluation, no W5 selection, and no MLP training are performed.
"""
from __future__ import annotations

import hashlib
import argparse
import json
from pathlib import Path
import platform
import runpy

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "baseline/final_results_w0_w4"
LEGACY = ROOT / "baseline/results"
GROUPS = ("W0", "W1", "W2", "W3", "W4")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scores(y, pred):
    return {
        "MAE": float(mean_absolute_error(y, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "R2": float(r2_score(y, pred)),
    }


def prepare():
    """Use the current repository's actual preprocessing functions, not a rewrite."""
    fg = json.loads((ROOT / "config/feature_groups.json").read_text(encoding="utf-8"))
    old = json.loads((LEGACY / "experiment_config.json").read_text(encoding="utf-8"))
    features = {
        g: list(fg["W0"]["features"]) + ([] if g == "W0" else list(fg[g]["add_features"]))
        for g in GROUPS
    }
    for g in ("W0", "W1"):
        if features[g] != old["features"][g]:
            raise ValueError(f"{g} feature definitions changed; midterm reuse is blocked.")
    for cols in features.values():
        if len(cols) != len(set(cols)):
            raise ValueError("Duplicate feature columns.")
        if set(cols) & {"cnt", "casual", "registered", *fg["weather_target_hour"]}:
            raise ValueError("Forbidden target-hour input detected.")

    mod = runpy.run_path(str(ROOT / "src/1_data_process.py"))
    df = mod["load_raw"]()
    for name in ("reindex_to_full_hours", "add_split", "add_time_features",
                 "add_weather_groups", "add_lag_features"):
        df = mod[name](df)
    df = df.reset_index()
    df["sample_id"] = df["datetime"].dt.strftime("%Y%m%d%H")
    union = list(dict.fromkeys(c for cols in features.values() for c in cols))
    complete = df.loc[df.is_missing_hour.eq(0)].dropna(subset=["cnt"] + union)
    train = complete.loc[complete.split.eq("train")].reset_index(drop=True)
    val = complete.loc[complete.split.eq("val")].reset_index(drop=True)

    # Same sample count is insufficient: verify every saved training/validation timestamp.
    train_ids = pd.read_csv(LEGACY / "train_timestamps.csv", parse_dates=["datetime"])
    pred = pd.read_csv(LEGACY / "predictions_val.csv", parse_dates=["datetime"])
    pd.testing.assert_series_equal(train_ids.datetime, train.datetime, check_names=False)
    pd.testing.assert_series_equal(pred.datetime, val.datetime, check_names=False)
    np.testing.assert_array_equal(pred.y_true.to_numpy(), val.cnt.to_numpy())
    assert len(train) == old["n_train"] and len(val) == old["n_val"]

    # Check source-provided labels as an additional alignment check, without scoring test.
    labels = pd.read_csv(ROOT / "results/tables/eval_labels.csv", dtype={"sample_id": str})
    for split, table in (("train", train), ("val", val)):
        subset = labels.loc[labels.split.eq(split)].reset_index(drop=True)
        np.testing.assert_array_equal(subset.sample_id.to_numpy(), table.sample_id.to_numpy())
        np.testing.assert_array_equal(subset.y_true.to_numpy(), table.cnt.to_numpy())

    context = {"train": train, "val": val, "features": features, "old": old,
               "old_predictions": pred}
    print(f"对齐检查通过：train={len(train)}, val={len(val)}；本阶段不评估test。")
    print("特征数：", {g: len(cols) for g, cols in features.items()})
    return context


def reuse_midterm(ctx):
    """Read predictions and verify metrics; NEVER call fit for old experiments."""
    metrics = pd.read_csv(LEGACY / "metrics_val.csv")
    required = {
        "Persistence", "Daily_naive", "Weekly_naive",
        "Ridge_W0_alpha1", "Ridge_W1_alpha1",
        "Ridge_W0_selected", "Ridge_W1_selected", "XGBoost_W0", "XGBoost_W1",
    }
    if set(metrics.experiment) != required:
        raise ValueError("Unexpected midterm experiment inventory; inspect before reuse.")
    for row in metrics.itertuples():
        actual = scores(ctx["val"].cnt, ctx["old_predictions"][row.experiment])
        for metric, value in actual.items():
            if not np.isclose(value, getattr(row, metric), rtol=1e-7, atol=1e-7):
                raise ValueError(f"Stored metrics mismatch: {row.experiment}/{metric}")
    rows = metrics.to_dict("records")
    for row in rows:
        name = row["experiment"]
        row["group"] = next((g for g in ("W0", "W1") if f"_{g}_" in name or name.endswith(f"_{g}")), "NA")
        row["model"] = name.split("_")[0]
        row["origin"] = "reused_midterm"
        row["role"] = "supplementary_selected_ridge" if name.endswith("_selected") else "main"
    print("已挪用期中9组验证结果：不训练W0/W1，不重跑旧调参。")
    return rows


def fit_new(ctx, rows):
    """Fit exactly six new fixed-configuration models; verified caches skip fits."""
    OUT.mkdir(parents=True, exist_ok=True)
    model_dir = OUT / "models"
    model_dir.mkdir(exist_ok=True)
    val = ctx["val"]
    predictions = ctx["old_predictions"].copy()
    predictions.insert(0, "sample_id", val.sample_id.to_numpy())
    events = []
    source_hashes = {
        str(p): digest(ROOT / p)
        for p in ("data/hour.csv", "src/1_data_process.py", "config/feature_groups.json",
                  "baseline/results/experiment_config.json", "baseline/results/metrics_val.csv",
                  "baseline/results/predictions_val.csv", "baseline/results/train_timestamps.csv")
    }
    versions = {"python": platform.python_version(), "numpy": np.__version__,
                "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
                "xgboost": xgb.__version__}
    for group in ("W2", "W3", "W4"):
        cols = ctx["features"][group]
        for family in ("Ridge", "XGBoost"):
            params = ({"alpha": float(ctx["old"]["ridge"]["fixed_alpha"])} if family == "Ridge"
                      else dict(ctx["old"]["xgboost"]["params"]))
            name = f"Ridge_{group}_alpha1" if family == "Ridge" else f"XGBoost_{group}"
            spec = {"group": group, "features": cols, "model": family, "params": params,
                    "sources": source_hashes, "versions": versions}
            fingerprint = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
            cache = model_dir / f"{name}.joblib"
            if cache.exists():
                saved = joblib.load(cache)
                if saved["fingerprint"] != fingerprint:
                    raise ValueError(f"Cache input changed: {cache}. Use a new output directory.")
                model = saved["model"]
                action = "loaded_verified_cache"
            else:
                if family == "Ridge":
                    model = make_pipeline(StandardScaler(), Ridge(**params))
                else:
                    model = xgb.XGBRegressor(**params)
                model.fit(ctx["train"][cols], ctx["train"].cnt)
                joblib.dump({"model": model, "fingerprint": fingerprint, "spec": spec}, cache)
                action = "trained_new"
            pred = model.predict(val[cols])
            if not np.isfinite(pred).all():
                raise ValueError(f"Non-finite predictions: {name}")
            predictions[name] = pred
            result = scores(val.cnt, pred)
            rows.append({"experiment": name, "split": "val", "n_samples": len(val),
                         **result, "group": group, "model": family,
                         "origin": "new_final_W2_W4", "role": "main"})
            events.append({"experiment": name, "action": action})
            print(f"{name}: {action}, MAE={result['MAE']:.4f}, RMSE={result['RMSE']:.4f}")
    return pd.DataFrame(rows), predictions, events, source_hashes, versions


def export(ctx, metrics, predictions, events, hashes, versions):
    metrics.to_csv(OUT / "metrics_val.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(OUT / "predictions_val.csv", index=False, encoding="utf-8-sig")
    ctx["train"][["sample_id", "datetime"]].to_csv(OUT / "train_timestamps.csv", index=False)
    comparisons = []
    main = metrics.loc[metrics.role.eq("main")]
    for family in ("Ridge", "XGBoost"):
        sub = main.loc[main.model.eq(family)].copy()
        base = float(sub.loc[sub.group.eq("W0"), "MAE"].iloc[0])
        sub["MAE_gain_vs_W0_pct"] = 100 * (base - sub.MAE) / base
        comparisons.append(sub)
    comparison = pd.concat(comparisons, ignore_index=True)
    comparison.to_csv(OUT / "weather_comparison_val.csv", index=False, encoding="utf-8-sig")
    main.loc[main.model.isin(["Ridge", "XGBoost"])].pivot(index="group", columns="model", values="MAE").reindex(GROUPS).to_csv(
        OUT / "mae_by_group_val.csv", encoding="utf-8-sig")
    # Each inherited experiment is clearly distinguished from a newly fitted one.
    metrics[["experiment", "origin", "role"]].to_csv(OUT / "result_provenance.csv", index=False)
    config = {
        "source_repository": "https://github.com/Blanche121/DDA4220",
        "reviewed_commit": "67c6163238ed828f0625c98e1c6efa9bde01d5c7",
        "groups_evaluated": list(GROUPS), "W5_evaluated": False, "test_evaluated": False,
        "n_train": len(ctx["train"]), "n_val": len(ctx["val"]),
        "features": ctx["features"], "source_sha256": hashes, "versions": versions,
        "ridge_policy": "Main comparison: fixed alpha=1 for W0-W4. Midterm selected-alpha W0/W1 are supplementary only. No new tuning.",
        "xgboost_params": ctx["old"]["xgboost"]["params"],
        "reuse_policy": "Read all 9 stored midterm validation predictions/metrics without training W0/W1; fit only W2-W4.",
        "run_events": events, "prediction_postprocessing": "None; no clipping or rounding",
        "software_note": "New results use the versions listed here. Midterm results retain their original versions in baseline/results/experiment_config.json.",
    }
    (OUT / "experiment_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n验证集MAE：固定Ridge与固定XGBoost配置")
    print(main.loc[main.model.isin(["Ridge", "XGBoost"])].pivot(index="group", columns="model", values="MAE").reindex(GROUPS).round(4))
    print("\n已保存：", OUT)
    print("W5和测试评估未运行；旧baseline/results未覆盖。")
    return comparison


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="baseline/final_results_w0_w4")
    args = parser.parse_args()
    OUT = ROOT / args.output_dir
    ctx = prepare()
    rows = reuse_midterm(ctx)
    metrics, predictions, events, hashes, versions = fit_new(ctx, rows)
    export(ctx, metrics, predictions, events, hashes, versions)


if __name__ == "__main__":
    main()
