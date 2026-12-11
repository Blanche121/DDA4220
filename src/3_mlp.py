"""
3_mlp.py

MLP 特征组消融：对 W0 / W1 / W2（可扩展至 W5）分别训练同一个 MLP，
比较「无天气 vs 基础天气 vs 滞后天气」的验证集表现。

数据来源：data/processed/mlp_features.parquet（由 src/1_data_process.py 生成）。
特征定义以 config/feature_groups.json 为准（W0 特征 + 各组 add_features）。
所有组共享同一批 sample_id，因此可直接比较。

信息准则：在 t-1 小时结束、该小时记录可用后，预测 t 小时租借量 cnt。
所有天气特征均为 t-1 及更早，目标时刻天气不进入模型输入。

每个组跑多个随机种子，报告各种子指标与种子平均（均值 ± 标准差）。

输出：
  mlp/results/metrics_val.csv            逐种子指标
  mlp/results/metrics_val_summary.csv    种子平均（均值 ± 标准差）
  mlp/results/predictions_val.csv        逐小时预测（含 sample_id 对齐）
  mlp/results/experiment_config.json     结构与训练配置
  mlp/results/train_timestamps.csv       训练样本（sample_id + datetime）
  mlp/results/training_history.csv       训练/早停损失历史

运行（需先运行 src/1_data_process.py 生成预处理数据）：
  python src/3_mlp.py
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
MLP_FEATURES_PATH = ROOT / "data" / "processed" / "mlp_features.parquet"
FEATURE_GROUPS_PATH = ROOT / "config" / "feature_groups.json"
RESULTS_DIR = ROOT / "mlp" / "results"

# 本次要跑的特征组；扩展 W5 需先完成 w5_selection.json
GROUPS = ["W0", "W1", "W2", "W3", "W4"]


# ---------------------------------------------------------------------------
# 配置：各组除了输入特征不同，其余完全一致
# ---------------------------------------------------------------------------
@dataclass
class Config:
    hidden_sizes: list = field(default_factory=lambda: [128, 64])
    dropout: float = 0.1
    lr: float = 1e-3
    batch_size: int = 256
    max_epochs: int = 300
    patience: int = 30
    # 从训练集中按时间切出最后 early_stop_frac 用于早停，
    # 真实验证集 val 完全不参与模型选择，保证验证指标可信。
    early_stop_frac: float = 0.15
    seeds: list = field(default_factory=lambda: [42, 7, 2024])


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_features() -> dict:
    """返回 {group: 特征列列表}，以 config/feature_groups.json 为准。"""
    fg = json.load(open(FEATURE_GROUPS_PATH, encoding="utf-8"))
    w0 = fg["W0"]["features"]
    out = {"W0": w0}
    for g in ["W1", "W2", "W3", "W4", "W5"]:
        out[g] = w0 + fg[g]["add_features"]
    return out


def load_split(df: pd.DataFrame, group: str, features: list, split: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    sub = df[(df["group"] == group) & (df["split"] == split)].sort_values("sample_id").reset_index(drop=True)
    X = sub[features].to_numpy(dtype=np.float32)
    y = sub["y_true"].to_numpy(dtype=np.float32)
    return X, y, sub


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_sizes: list, dropout: float):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            if dropout and dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    cfg: Config,
) -> tuple[nn.Module, StandardScaler, dict]:
    """训练单个 MLP。scaler 只在训练集拟合，早停在训练集内部的时间切分上做。"""

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)

    n_es = int(len(X_train) * cfg.early_stop_frac)
    X_fit, X_es = X_train[:-n_es], X_train[-n_es:]
    y_fit, y_es = y_train[:-n_es], y_train[-n_es:]

    X_fit_t = torch.from_numpy(X_fit)
    y_fit_t = torch.from_numpy(y_fit)
    X_es_t = torch.from_numpy(X_es)
    y_es_t = torch.from_numpy(y_es)

    model = MLP(input_dim=X_train.shape[1], hidden_sizes=cfg.hidden_sizes, dropout=cfg.dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.MSELoss()

    best_es_loss = float("inf")
    best_state = None
    best_epoch = 0
    bad_epochs = 0
    history = []

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        perm = torch.randperm(len(X_fit_t))
        for i in range(0, len(X_fit_t), cfg.batch_size):
            idx = perm[i : i + cfg.batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(X_fit_t[idx]), y_fit_t[idx])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            es_loss = loss_fn(model(X_es_t), y_es_t).item()

        history.append({"epoch": epoch, "es_loss": es_loss})

        if es_loss < best_es_loss:
            best_es_loss = es_loss
            best_epoch = epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                break

    model.load_state_dict(best_state)
    return model, scaler, {"best_epoch": best_epoch, "best_es_loss": best_es_loss, "history": history}


def predict(model: nn.Module, scaler: StandardScaler, X: np.ndarray) -> np.ndarray:
    X_scaled = scaler.transform(X.astype(np.float32)).astype(np.float32)
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(X_scaled)).numpy()


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
    }


def main() -> None:
    cfg = Config()
    df = pd.read_parquet(MLP_FEATURES_PATH)
    features_by_group = load_features()

    # 验证集标签（所有组共享同一批 sample_id）
    val_meta = df[(df["group"] == "W0") & (df["split"] == "val")].sort_values("sample_id").reset_index(drop=True)
    y_val = val_meta["y_true"].to_numpy(dtype=np.float32)

    # 训练样本时间戳（所有组共享）
    train_meta = df[(df["group"] == "W0") & (df["split"] == "train")].sort_values("sample_id").reset_index(drop=True)

    print(f"训练样本: {len(train_meta)}，验证样本: {len(val_meta)}，种子: {cfg.seeds}")

    metrics_rows = []
    seed_predictions = {}
    mean_predictions = {}
    best_epochs = {}
    training_history_rows = []

    for group in GROUPS:
        features = features_by_group[group]
        X_train, y_train, _ = load_split(df, group, features, "train")
        X_val, _, _ = load_split(df, group, features, "val")

        seed_preds = []
        best_epochs[group] = {}

        for seed in cfg.seeds:
            set_seed(seed)
            print(f"\n=== 训练 {group} (seed={seed}, {len(features)} 个特征) ===")

            model, scaler, info = train_model(X_train, y_train, cfg)
            pred = predict(model, scaler, X_val)
            m = evaluate(y_val, pred)

            metrics_rows.append({
                "experiment": group, "seed": seed, "split": "val",
                "n_samples": len(y_val), **m,
            })
            seed_preds.append(pred)
            best_epochs[group][str(seed)] = info["best_epoch"]

            for row in info["history"]:
                training_history_rows.append({"experiment": group, "seed": seed, **row})

            print(f"  best_epoch={info['best_epoch']:3d}  MAE={m['MAE']:.4f}  "
                  f"RMSE={m['RMSE']:.4f}  R2={m['R2']:.4f}")

        seed_predictions[group] = seed_preds
        mean_pred = np.mean(np.stack(seed_preds), axis=0)
        mean_predictions[group] = mean_pred
        mm = evaluate(y_val, mean_pred)
        print(f"  {group} 平均预测:  MAE={mm['MAE']:.4f}  RMSE={mm['RMSE']:.4f}  R2={mm['R2']:.4f}")

    # ------------------------------------------------------------------
    # 汇总与保存
    # ------------------------------------------------------------------
    metrics_df = pd.DataFrame(metrics_rows)
    summary_rows = []
    for group in GROUPS:
        sub = metrics_df[metrics_df["experiment"] == group]
        summary_rows.append({
            "experiment": group, "n_seeds": len(sub),
            "MAE_mean": sub["MAE"].mean(), "MAE_std": sub["MAE"].std(),
            "RMSE_mean": sub["RMSE"].mean(), "RMSE_std": sub["RMSE"].std(),
            "R2_mean": sub["R2"].mean(), "R2_std": sub["R2"].std(),
        })
    summary_df = pd.DataFrame(summary_rows)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    metrics_df.to_csv(RESULTS_DIR / "metrics_val.csv", index=False, encoding="utf-8-sig")
    summary_df.to_csv(RESULTS_DIR / "metrics_val_summary.csv", index=False, encoding="utf-8-sig")

    # 逐小时预测：datetime + sample_id + y_true + 各组平均/各种子
    final_pred = val_meta[["datetime", "sample_id", "y_true"]].reset_index(drop=True)
    for group in GROUPS:
        final_pred[f"{group}_mean"] = mean_predictions[group]
        for seed, p in zip(cfg.seeds, seed_predictions[group]):
            final_pred[f"{group}_seed{seed}"] = p
    final_pred.to_csv(RESULTS_DIR / "predictions_val.csv", index=False, encoding="utf-8-sig")

    train_meta[["sample_id", "datetime"]].to_csv(RESULTS_DIR / "train_timestamps.csv", index=False)

    pd.DataFrame(training_history_rows).to_csv(
        RESULTS_DIR / "training_history.csv", index=False, encoding="utf-8-sig"
    )

    import sys
    import sklearn

    experiment_config = {
        "forecast_timing": "Predict hour t after hour t-1 is observed",
        "data_source": "data/processed/mlp_features.parquet",
        "groups_run": GROUPS,
        "n_train": len(train_meta),
        "n_val": len(val_meta),
        "features": {g: features_by_group[g] for g in GROUPS},
        "model": {
            "type": "MLP (PyTorch)",
            "hidden_sizes": cfg.hidden_sizes,
            "dropout": cfg.dropout,
            "activation": "ReLU",
            "output": "linear, 1",
        },
        "training": {
            "loss": "MSELoss", "optimizer": "Adam", "lr": cfg.lr,
            "batch_size": cfg.batch_size, "max_epochs": cfg.max_epochs,
            "patience": cfg.patience, "early_stop_frac": cfg.early_stop_frac,
            "note": "早停使用训练集内部按时间切出的子集，验证集 val 不参与模型选择",
        },
        "seeds": cfg.seeds,
        "best_epoch": best_epochs,
        "preprocessing": "StandardScaler fitted on train only",
        "prediction_postprocessing": "None; no clipping or rounding",
        "test_evaluated": False,
        "versions": {
            "python": sys.version, "pandas": pd.__version__, "numpy": np.__version__,
            "scikit_learn": sklearn.__version__, "torch": torch.__version__,
        },
    }
    with open(RESULTS_DIR / "experiment_config.json", "w", encoding="utf-8") as f:
        json.dump(experiment_config, f, ensure_ascii=False, indent=2)

    print("\n=== 逐种子指标 ===")
    print(metrics_df.round(4).to_string(index=False))
    print("\n=== 种子平均（均值 ± 标准差）===")
    print(summary_df.round(4).to_string(index=False))
    print(f"\n结果已保存到: {RESULTS_DIR.resolve()}")


if __name__ == "__main__":
    main()
