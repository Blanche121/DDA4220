# Final Baseline：W0—W4验证阶段

## 当前范围

本阶段只新增 Ridge / XGBoost 的 W2、W3、W4，共六个固定配置模型。
全部九组期中验证结果直接读取，不训练 W0/W1、不重复旧 Ridge 调参。
不选择 W5，不训练 MLP，不评价测试集。生成数据表中的 W5 占位行不代表 W5 实验。
旧 `baseline/results/` 保持不变，本次本地运行结果保存在 `baseline/final_results_w0_w4_local/`，并已上传至仓库。

## 已核实的仓库版本

来源：`Blanche121/DDA4220`，commit `67c6163238ed828f0625c98e1c6efa9bde01d5c7`。
已比较期中 commit `d935bd2` 与当前预处理：训练/验证的 W0/W1 输入、目标、时间戳完全一致。
训练 8,171 小时、验证 6,516 小时。旧指标已用保存的逐小时预测复算。

| 组 | 当前仓库定义 | 特征数 |
|---|---|---:|
| W0 | 日历 + 历史需求 | 12 |
| W1 | W0 + t-1 基础天气 | 20 |
| W2 | W0 + t-2 的四个连续天气变量与四个类别独热变量 | 20 |
| W3 | W0 + t-1 的三个阈值指标 | 15 |
| W4 | W0 + 过去3小时恶劣天气小时数 | 13 |

此处以最新 `config/feature_groups.json` 为准，W2不是早期截图中的六个特色变量。

## 本地使用

把新增的文件放到项目的 `baseline/` 文件夹，保留现有目录结构。
Python环境需要 pandas、numpy、scikit-learn、xgboost、joblib；本脚本不需要torch。

在项目根目录运行：

```bash
python baseline/final_w0_w4.py --output-dir baseline/final_results_w0_w4_local
```

或者打开 `baseline/final_baseline_w0_w4.ipynb`，按单元顺序运行。
脚本直接调用仓库的预处理函数生成内存中的表格，不依赖未上传的Parquet，
不运行GRU输入生成，也不改动成员维护的特征配置。
新增模型已经运行过的情况下，会检查数据、配置及软件版本的指纹，加载本地缓存，避免重复训练。
缓存来源必须可信；仅加载自己生成的joblib文件。

换电脑或软件版本后，如需在自己的环境重新运行六个新增模型，请使用独立输出目录：

```bash
python baseline/final_w0_w4.py --output-dir baseline/final_results_w0_w4_local
```

交付包中的结果与模型会保留；程序仍不会重训期中W0/W1。

## 参数和结果口径

- Ridge主比较沿用期中固定alpha=1，StandardScaler只在2011训练集拟合。
- XGBoost原样读取期中配置：300棵树、深度3、学习率0.05等，不新增调参。
- 期中按验证集选alpha的W0/W1结果保留为补充结果；不得拿它们与固定alpha=1的W2—W4混为同一组控制实验。
- 不截断、不取整预测值，目标保持原始租车数量。
- 新实验的软件版本记录在新配置；旧结果保留原软件版本，未宣称跨版本的逐位训练复现。

## 输出

| 文件 | 内容 |
|---|---|
| `metrics_val.csv` | 9组旧结果 + 6组新结果，标明来源与主/补充口径 |
| `predictions_val.csv` | 相同验证小时的真实值、sample_id和全部预测 |
| `weather_comparison_val.csv` | 固定配置Ridge/XGBoost的W0—W4指标及相对W0的MAE改善率 |
| `mae_by_group_val.csv` | W0—W4验证MAE简表 |
| `result_provenance.csv` | 哪些来自期中，哪些来自final新增训练 |
| `train_timestamps.csv` | 使用的训练小时 |
| `experiment_config.json` | 特征、参数、版本、源文件哈希、运行事件 |
| `models/*.joblib` | 仅六个新增模型及各自缓存指纹 |

模型文件 `models/*.joblib` 仅保存在本地，未上传至GitHub；重新运行脚本时会生成。

当前上传的Notebook最后一格仅用于显示表格，不会再次导出CSV。仓库中的CSV来自此前已经完成的导出；如需重新生成结果文件，请运行上述Python脚本。

后续将MLP W0—W4结果按sample_id对齐后，再按小组规则确定W5。
本仓库未找到期中Ridge/XGBoost模型权重：旧验证结果可直接沿用，未来测试预测若本地也无权重，
需按原配置重建W0/W1模型。这与本阶段不重复旧验证训练是两件事。
