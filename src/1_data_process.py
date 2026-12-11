"""
1_data_process.py

从 data/hour.csv 生成：
- data/processed/hour_processed.parquet
- data/processed/mlp_features.parquet
- data/processed/gru_sequences.npz
- data/processed/scaler_seq.joblib
- data/processed/scaler_static_W1.joblib
- data/processed/scaler_static_W5.joblib
- data/processed/scaler_y.joblib
- results/tables/split_summary.csv
- results/tables/weathersit_by_split.csv
- results/tables/is_rain_by_split.csv
- results/tables/weather_indicators_by_split.csv
- results/tables/missing_hours.csv
- results/tables/feature_summary.csv
- results/tables/feature_group_summary.csv
- results/tables/eval_labels.csv
- results/tables/gru_sample_ids.csv
- config/feature_groups.json

信息准则（主结果）：
- 在 t-1 小时结束、该小时记录可用后，预测 t 小时租借量。
- weather_basic 为 t-1 时刻实测天气；weather_lag 为 t-2 时刻天气；
- weather_extreme 基于 t-1 时刻构造；weather_cumulative 为 t-3 至 t-1 的恶劣天气小时数。
- weather_target_hour 为 t 时刻实测天气，仅用于事后回测和误差分组，不进入主结果特征。

运行：
    python src/1_data_process.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "hour.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results" / "tables"
CONFIG_DIR = ROOT / "config"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_DIR.mkdir(parents=True, exist_ok=True)

WINDOW = 24
W5_SELECTION_PATH = CONFIG_DIR / "w5_selection.json"


# ---------------------------------------------------------------------------
# 特征组定义
# ---------------------------------------------------------------------------
TIME_FEATURES = [
    "hr_sin", "hr_cos",
    "weekday_sin", "weekday_cos",
    "workingday",
    "mnth_sin", "mnth_cos",
]

DEMAND_LAG = [
    "cnt_lag1", "cnt_lag2", "cnt_lag3", "cnt_lag24", "cnt_lag168",
]

WEATHER_BASIC = [
    "temp_lag1", "atemp_lag1", "hum_lag1", "windspeed_lag1",
    "weathersit_1_lag1", "weathersit_2_lag1",
    "weathersit_3_lag1", "weathersit_4_lag1",
]

WEATHER_LAG = [
    "temp_lag2", "atemp_lag2", "hum_lag2", "windspeed_lag2",
    "weathersit_1_lag2", "weathersit_2_lag2",
    "weathersit_3_lag2", "weathersit_4_lag2",
]

WEATHER_EXTREME = [
    "is_heavy_rain_lag1",
    "is_extreme_heat_lag1",
    "is_high_wind_lag1",
]

WEATHER_CUMULATIVE = [
    "adverse_weather_hours_3h",
]

W0_FEATURES = TIME_FEATURES + DEMAND_LAG

FEATURE_GROUPS = {
    "W0": {
        "desc": "historical demand + calendar",
        "features": W0_FEATURES,
        "add_features": [],
    },
    "W1": {
        "desc": "W0 + basic weather snapshot at t-1",
        "add_features": WEATHER_BASIC,
    },
    "W2": {
        "desc": "W0 + lagged weather at t-2",
        "add_features": WEATHER_LAG,
    },
    "W3": {
        "desc": "W0 + extreme weather indicators at t-1",
        "add_features": WEATHER_EXTREME,
    },
    "W4": {
        "desc": "W0 + cumulative adverse weather hours over t-3..t-1",
        "add_features": WEATHER_CUMULATIVE,
    },
    "W5": {
        "desc": "W0 + union of selected W1-W4 feature groups",
        "add_features": [],
        "selected_groups": [],
    },
}

# GRU 序列：每一步放该小时实际 cnt + 时间特征。
# 目标时刻 t 的 cnt 不在输入；窗口为 t-WINDOW ... t-1。
GRU_SEQ_COLS = ["cnt"] + TIME_FEATURES


def get_group_features(group: str) -> list[str]:
    if group == "W0":
        return list(W0_FEATURES)
    return list(W0_FEATURES) + list(FEATURE_GROUPS[group].get("add_features", []))


def load_w5_selected_groups() -> list[str]:
    if not W5_SELECTION_PATH.exists():
        return []
    data = json.loads(W5_SELECTION_PATH.read_text(encoding="utf-8"))
    selected = data.get("selected_groups", [])
    return [g for g in selected if g in {"W1", "W2", "W3", "W4"}]


def update_w5_features(selected_groups: list[str]) -> None:
    w5_add: list[str] = []
    for g in selected_groups:
        for col in FEATURE_GROUPS[g]["add_features"]:
            if col not in w5_add:
                w5_add.append(col)
    FEATURE_GROUPS["W5"]["add_features"] = w5_add
    FEATURE_GROUPS["W5"]["selected_groups"] = selected_groups


# ---------------------------------------------------------------------------
# 1. 加载与质量检查
# ---------------------------------------------------------------------------
def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW_PATH)

    required = {
        "instant", "dteday", "season", "yr", "mnth", "hr", "holiday",
        "weekday", "workingday", "weathersit", "temp", "atemp", "hum",
        "windspeed", "casual", "registered", "cnt",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"hour.csv 缺少列: {missing}")

    df["datetime"] = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")
    df = df.sort_values("datetime").reset_index(drop=True)

    if df["datetime"].duplicated().any():
        raise ValueError("datetime 存在重复时间戳")

    if (df["cnt"] - (df["casual"] + df["registered"])).abs().max() > 1e-9:
        raise ValueError("cnt 与 casual + registered 不一致")

    return df


# ---------------------------------------------------------------------------
# 2. 重建完整小时网格
# ---------------------------------------------------------------------------
def reindex_to_full_hours(df: pd.DataFrame) -> pd.DataFrame:
    """重建完整小时网格。缺失小时保留，目标与天气字段为 NaN。"""
    full_idx = pd.date_range(
        df["datetime"].min(),
        df["datetime"].max(),
        freq=pd.Timedelta(hours=1),
    )
    df = df.set_index("datetime").reindex(full_idx)
    df.index.name = "datetime"

    df["is_missing_hour"] = df["instant"].isna().astype(int)

    idx = df.index
    df["hr"] = idx.hour
    # 原始数据 weekday: 0=Sunday, 1=Monday, ..., 6=Saturday
    # day_of_week: 0=Monday, ..., 6=Sunday，所以 +1 再对 7 取模
    df["weekday"] = (idx.day_of_week + 1) % 7
    df["mnth"] = idx.month
    df["yr"] = (idx.year == 2012).astype(int)
    df["dteday"] = idx.normalize()

    return df


# ---------------------------------------------------------------------------
# 3. 严格时序划分
# ---------------------------------------------------------------------------
def add_split(df: pd.DataFrame) -> pd.DataFrame:
    """严格时序划分，不 shuffle。"""
    cond_train = df.index < pd.Timestamp("2012-01-01")
    cond_val = df.index < pd.Timestamp("2012-10-01")
    df["split"] = np.select(
        [cond_train, cond_val],
        ["train", "val"],
        default="test",
    )
    return df


# ---------------------------------------------------------------------------
# 4. 时间特征
# ---------------------------------------------------------------------------
def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df["hr_sin"] = np.sin(2 * np.pi * df["hr"] / 24)
    df["hr_cos"] = np.cos(2 * np.pi * df["hr"] / 24)
    df["weekday_sin"] = np.sin(2 * np.pi * df["weekday"] / 7)
    df["weekday_cos"] = np.cos(2 * np.pi * df["weekday"] / 7)
    df["mnth_sin"] = np.sin(2 * np.pi * df["mnth"] / 12)
    df["mnth_cos"] = np.cos(2 * np.pi * df["mnth"] / 12)
    return df


# ---------------------------------------------------------------------------
# 5. 天气分组变量与 t 时刻 one-hot（分组/事后回测用）
# ---------------------------------------------------------------------------
def add_weather_groups(df: pd.DataFrame) -> pd.DataFrame:
    """
    生成目标时刻 t 的天气分组变量，用于误差分组和事后回测。
    注意：这些列不作为主结果特征输入模型。

    极端指标阈值说明（UCI 官方归一化）：
    - temp = 原始温度 / 41，temp > 0.8 对应约 32.8℃
    - windspeed = 原始风速 / 67，windspeed > 0.6 对应约 40.2 km/h
    """
    ws = df["weathersit"]

    df["is_rain"] = np.where(ws.notna(), (ws >= 3).astype(float), np.nan)
    df["is_heavy_rain"] = np.where(ws.notna(), (ws == 4).astype(float), np.nan)
    df["is_extreme_heat"] = np.where(
        df["temp"].notna(), (df["temp"] > 0.8).astype(float), np.nan
    )
    df["is_high_wind"] = np.where(
        df["windspeed"].notna(), (df["windspeed"] > 0.6).astype(float), np.nan
    )

    for k in [1, 2, 3, 4]:
        df[f"weathersit_{k}"] = np.where(ws.notna(), (ws == k).astype(float), np.nan)

    return df


# ---------------------------------------------------------------------------
# 6. 滞后与累积特征
# ---------------------------------------------------------------------------
def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    在完整小时索引上 shift，避免跨缺失小时错位。
    """
    # 历史需求
    for lag in [1, 2, 3, 24, 168]:
        df[f"cnt_lag{lag}"] = df["cnt"].shift(lag)

    # weather_basic：t-1 时刻天气
    for col in ["temp", "atemp", "hum", "windspeed"]:
        df[f"{col}_lag1"] = df[col].shift(1)
    for k in [1, 2, 3, 4]:
        df[f"weathersit_{k}_lag1"] = df[f"weathersit_{k}"].shift(1)

    # weather_lag：t-2 时刻天气
    for col in ["temp", "atemp", "hum", "windspeed"]:
        df[f"{col}_lag2"] = df[col].shift(2)
    for k in [1, 2, 3, 4]:
        df[f"weathersit_{k}_lag2"] = df[f"weathersit_{k}"].shift(2)

    # weather_extreme：基于 t-1 时刻构造的极端指标
    df["is_heavy_rain_lag1"] = df["is_heavy_rain"].shift(1)
    df["is_extreme_heat_lag1"] = df["is_extreme_heat"].shift(1)
    df["is_high_wind_lag1"] = df["is_high_wind"].shift(1)

    # weather_cumulative：t-3 至 t-1 中 weathersit ∈ {3,4} 的小时数
    df["adverse_weather_hours_3h"] = (
        df["is_rain"].shift(1).rolling(3, min_periods=3).sum()
    )

    return df


# ---------------------------------------------------------------------------
# 7. 保存基础产物
# ---------------------------------------------------------------------------
def save_outputs(df: pd.DataFrame) -> None:
    df.to_parquet(PROCESSED_DIR / "hour_processed.parquet", index=False)

    split_summary = (
        df.groupby("split")
        .agg(
            n_hours=("cnt", "size"),
            n_target=("cnt", "count"),
            n_missing_hour=("is_missing_hour", "sum"),
            target_mean=("cnt", "mean"),
            target_std=("cnt", "std"),
        )
        .reindex(["train", "val", "test"])
    )
    split_summary.to_csv(RESULTS_DIR / "split_summary.csv")

    pd.crosstab(
        df["split"], df["weathersit"].astype("Int64"), dropna=False
    ).to_csv(RESULTS_DIR / "weathersit_by_split.csv")

    pd.crosstab(
        df["split"], df["is_rain"].fillna(-1), dropna=False
    ).to_csv(RESULTS_DIR / "is_rain_by_split.csv")

    indicator_cols = [
        "is_rain", "is_heavy_rain", "is_extreme_heat", "is_high_wind",
    ]
    rows = []
    for split in ["train", "val", "test"]:
        sub = df[df["split"] == split]
        for col in indicator_cols:
            valid = sub[col].notna()
            rows.append({
                "split": split,
                "indicator": col,
                "n_total": int(len(sub)),
                "n_non_missing": int(valid.sum()),
                "n_positive": int((sub.loc[valid, col] == 1).sum()),
                "positive_rate": float(
                    (sub.loc[valid, col] == 1).mean() if valid.any() else np.nan
                ),
            })
    pd.DataFrame(rows).to_csv(
        RESULTS_DIR / "weather_indicators_by_split.csv", index=False
    )

    missing = df.loc[df["is_missing_hour"] == 1, "datetime"].rename(
        "missing_datetime"
    )
    missing.to_csv(RESULTS_DIR / "missing_hours.csv", index=False)


# ---------------------------------------------------------------------------
# 8. MLP 长表
# ---------------------------------------------------------------------------
def build_mlp_long_table(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    统一样本：目标非缺失 + W0 + W1-W4 全部特征非缺失。
    W5 特征来自 W1-W4 子集，因此也在这批样本上完整。
    """
    unified_cols: list[str] = []
    for g in ["W0", "W1", "W2", "W3", "W4"]:
        for col in get_group_features(g):
            if col not in unified_cols:
                unified_cols.append(col)

    mask = (
        df["is_missing_hour"].eq(0)
        & df["cnt"].notna()
        & df[unified_cols].notna().all(axis=1)
    )
    df_complete = df.loc[mask].copy()

    groups = ["W0", "W1", "W2", "W3", "W4", "W5"]
    rows = []
    for g in groups:
        cols = get_group_features(g)
        sub = df_complete[
            ["datetime", "sample_id", "split", "cnt"] + cols
        ].copy()
        sub = sub.rename(columns={"cnt": "y_true"})
        sub["group"] = g
        rows.append(sub)

    long = pd.concat(rows, ignore_index=True, sort=False)
    long.to_parquet(PROCESSED_DIR / "mlp_features.parquet", index=False)

    summary = (
        long.groupby(["group", "split"])
        .size()
        .unstack(fill_value=0)
        .reindex(groups)
    )
    summary.to_csv(RESULTS_DIR / "feature_summary.csv")

    group_rows = []
    for g in groups:
        feats = get_group_features(g)
        group_rows.append({
            "group": g,
            "n_features": len(feats),
            "features": ",".join(feats),
        })
    pd.DataFrame(group_rows).to_csv(
        RESULTS_DIR / "feature_group_summary.csv", index=False
    )

    return df_complete, long


# ---------------------------------------------------------------------------
# 9. GRU 序列
# ---------------------------------------------------------------------------
def build_gru_sequences(
    df: pd.DataFrame,
    df_complete: pd.DataFrame,
    window: int = WINDOW,
) -> None:
    """
    序列每步：该小时实际 cnt + 时间特征（窗口 t-window ... t-1）。
    静态天气：取目标行 t 的天气 lag 特征（temp_lag1 即 t-1 天气）。
    W1 静态 = WEATHER_BASIC；W5 静态 = W5 add_features 并集。
    """
    common_ids = set(df_complete["sample_id"].tolist())

    static_w1_cols = list(WEATHER_BASIC)
    static_w5_cols = list(FEATURE_GROUPS["W5"]["add_features"]) or list(WEATHER_BASIC)

    X_seq, X_static_w1, X_static_w5 = [], [], []
    Y_raw, SID, SPL = [], [], []

    n = len(df)
    for t in range(window, n):
        row = df.iloc[t]

        if row["is_missing_hour"] != 0:
            continue
        if row["sample_id"] not in common_ids:
            continue

        win = df.iloc[t - window:t]
        if win["is_missing_hour"].sum() != 0:
            continue
        if win[GRU_SEQ_COLS].isna().any().any():
            continue

        static_w1 = row[static_w1_cols].to_numpy(dtype=np.float32)
        if np.isnan(static_w1).any():
            continue

        static_w5 = row[static_w5_cols].to_numpy(dtype=np.float32)
        if np.isnan(static_w5).any():
            continue

        X_seq.append(win[GRU_SEQ_COLS].to_numpy(dtype=np.float32))
        X_static_w1.append(static_w1)
        X_static_w5.append(static_w5)
        Y_raw.append(float(row["cnt"]))
        SID.append(row["sample_id"])
        SPL.append(row["split"])

    if not X_seq:
        raise RuntimeError("GRU 序列为空，请检查窗口/缺失值条件。")

    X_seq = np.stack(X_seq)
    X_static_w1 = np.stack(X_static_w1)
    X_static_w5 = np.stack(X_static_w5)
    Y_raw = np.asarray(Y_raw, dtype=np.float32)
    SID = np.asarray(SID)
    SPL = np.asarray(SPL)

    train_mask = SPL == "train"

    n_seq = X_seq.shape[-1]
    scaler_seq = StandardScaler().fit(
        X_seq[train_mask].reshape(-1, n_seq)
    )
    X_seq = scaler_seq.transform(
        X_seq.reshape(-1, n_seq)
    ).reshape(X_seq.shape).astype(np.float32)

    scaler_static_w1 = StandardScaler().fit(X_static_w1[train_mask])
    X_static_w1 = scaler_static_w1.transform(X_static_w1).astype(np.float32)

    scaler_static_w5 = StandardScaler().fit(X_static_w5[train_mask])
    X_static_w5 = scaler_static_w5.transform(X_static_w5).astype(np.float32)

    scaler_y = StandardScaler().fit(Y_raw[train_mask].reshape(-1, 1))
    Y_scaled = scaler_y.transform(
        Y_raw.reshape(-1, 1)
    ).reshape(-1).astype(np.float32)

    np.savez_compressed(
        PROCESSED_DIR / "gru_sequences.npz",
        X_seq=X_seq,
        X_static_W1=X_static_w1,
        X_static_W5=X_static_w5,
        y=Y_scaled,
        y_raw=Y_raw,
        sample_id=SID,
        split=SPL,
        feature_names_seq=np.array(GRU_SEQ_COLS),
        feature_names_static_W1=np.array(static_w1_cols),
        feature_names_static_W5=np.array(static_w5_cols),
        window=np.array(window),
    )

    joblib.dump(scaler_seq, PROCESSED_DIR / "scaler_seq.joblib")
    joblib.dump(scaler_static_w1, PROCESSED_DIR / "scaler_static_W1.joblib")
    joblib.dump(scaler_static_w5, PROCESSED_DIR / "scaler_static_W5.joblib")
    joblib.dump(scaler_y, PROCESSED_DIR / "scaler_y.joblib")

    pd.DataFrame({"sample_id": SID, "split": SPL}).to_csv(
        RESULTS_DIR / "gru_sample_ids.csv", index=False
    )

    print(
        "GRU sequences:",
        X_seq.shape,
        "static_W1:", X_static_w1.shape,
        "static_W5:", X_static_w5.shape,
        "window:", window,
    )


# ---------------------------------------------------------------------------
# 10. 评估标签表
# ---------------------------------------------------------------------------
def export_eval_labels(df_complete: pd.DataFrame) -> None:
    out = df_complete[
        [
            "sample_id", "datetime", "split", "cnt",
            "weathersit", "is_rain", "is_heavy_rain",
            "is_extreme_heat", "is_high_wind",
        ]
    ].copy()
    out = out.rename(columns={"cnt": "y_true"})
    out["hour"] = pd.to_datetime(out["datetime"]).dt.hour
    out["is_peak"] = out["hour"].isin([7, 8, 9, 17, 18, 19]).astype(int)
    out.to_csv(RESULTS_DIR / "eval_labels.csv", index=False)


# ---------------------------------------------------------------------------
# 11. 写 feature_groups.json
# ---------------------------------------------------------------------------
def save_config() -> None:
    static_w5_cols = (
        list(FEATURE_GROUPS["W5"]["add_features"])
        or list(WEATHER_BASIC)
    )

    feature_groups = {
        "target": "cnt",
        "id_cols": ["datetime", "split", "is_missing_hour", "sample_id"],

        "time": TIME_FEATURES,
        "demand_lag": DEMAND_LAG,
        "weather_basic": WEATHER_BASIC,
        "weather_lag": WEATHER_LAG,
        "weather_extreme": WEATHER_EXTREME,
        "weather_cumulative": WEATHER_CUMULATIVE,

        "weather_target_hour": [
            "temp", "atemp", "hum", "windspeed",
            "weathersit_1", "weathersit_2", "weathersit_3", "weathersit_4",
        ],

        "group_cols": [
            "weathersit", "is_rain", "is_heavy_rain",
            "is_extreme_heat", "is_high_wind",
        ],

        "optional_raw": [
            "season", "yr", "holiday", "mnth", "weekday", "weathersit",
        ],

        "W0": FEATURE_GROUPS["W0"],
        "W1": FEATURE_GROUPS["W1"],
        "W2": FEATURE_GROUPS["W2"],
        "W3": FEATURE_GROUPS["W3"],
        "W4": FEATURE_GROUPS["W4"],
        "W5": FEATURE_GROUPS["W5"],

        "gru": {
            "window": WINDOW,
            "seq_cols": GRU_SEQ_COLS,
            "static_W1_cols": WEATHER_BASIC,
            "static_W5_cols": static_w5_cols,
            "note": (
                "X_seq 每步为历史小时实际 cnt + 时间特征，窗口 t-WINDOW ... t-1；"
                "X_static_W1 取目标行 t 的 weather_basic（temp_lag1 即 t-1 天气）；"
                "X_static_W5 取目标行 t 的 W5 add_features。"
            ),
        },

        "notes": {
            "forecast_timing": (
                "在 t-1 小时结束、该小时记录可用后，预测 t 小时租借量。"
                "主结果特征不得使用 t 时刻天气。"
            ),
            "weather_basic": "t-1 时刻实测天气，主结果基础天气组。",
            "weather_lag": "t-2 时刻天气，期末消融「+ 滞后」组从这一层加起。",
            "weather_extreme": "基于 t-1 时刻构造的极端指标。",
            "weather_cumulative": (
                "t-3 至 t-1 中 weathersit ∈ {3,4} 的小时数。"
                "weathersit=3/4 同时涵盖雨、雪、雾等，不应只称为 rain。"
            ),
            "weather_target_hour": (
                "t 时刻实测天气，仅用于事后回测和按目标时刻天气做误差分组，"
                "不得进入主结果特征。"
            ),
            "is_extreme_heat_threshold": (
                "temp > 0.8，按 UCI 公式 temp = 原始温度 / 41，对应约 32.8℃。"
            ),
            "is_high_wind_threshold": (
                "windspeed > 0.6，按 UCI 公式 windspeed = 原始风速 / 67，"
                "对应约 40.2 km/h。"
            ),
            "missing_hours": (
                "完整小时网格中目标缺失的小时，保留并标记 is_missing_hour=1，"
                "不参与训练/评估；不插值目标。"
            ),
            "cnt_lag168": "前 168 行必然为 NaN；训练时 dropna 或由树模型处理。",
            "W5": (
                "W5 = W0 + 验证集优胜组并集。D 选完后写 config/w5_selection.json，"
                "再运行本脚本。未选择时 W5 等于 W0。"
            ),
        },
    }

    with open(CONFIG_DIR / "feature_groups.json", "w", encoding="utf-8") as f:
        json.dump(feature_groups, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> None:
    selected_groups = load_w5_selected_groups()
    update_w5_features(selected_groups)

    df = load_raw()
    df = reindex_to_full_hours(df)
    df = add_split(df)
    df = add_time_features(df)
    df = add_weather_groups(df)
    df = add_lag_features(df)

    df = df.reset_index()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["sample_id"] = df["datetime"].dt.strftime("%Y%m%d%H")

    save_outputs(df)
    df_complete, _ = build_mlp_long_table(df)
    build_gru_sequences(df, df_complete, window=WINDOW)
    export_eval_labels(df_complete)
    save_config()

    print("完成。输出：")
    print(f"  {PROCESSED_DIR / 'hour_processed.parquet'}")
    print(f"  {PROCESSED_DIR / 'mlp_features.parquet'}")
    print(f"  {PROCESSED_DIR / 'gru_sequences.npz'}")
    print(f"  {RESULTS_DIR / 'feature_summary.csv'}")
    print(f"  {RESULTS_DIR / 'feature_group_summary.csv'}")
    print(f"  {RESULTS_DIR / 'eval_labels.csv'}")
    print(f"  {RESULTS_DIR / 'gru_sample_ids.csv'}")
    print(f"  {CONFIG_DIR / 'feature_groups.json'}")


if __name__ == "__main__":
    main()