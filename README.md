## 2026.12.12最新进度：Final Baseline W0—W4验证实验

已完成W0—W4的Baseline验证阶段：

- 直接沿用9组期中验证结果，不重复训练W0/W1或重新进行期中调参。
- 新增6组训练：Ridge和XGBoost分别使用W2、W3、W4。
- 使用统一的8,171个训练样本和6,516个验证样本。
- 主对照采用固定alpha=1的Ridge及期中固定配置的XGBoost。
- MLP W0—W4 消融已完成；W5 选组结果为空（W5 = W0），见下方「MLP 实验与结果」及 [config/w5_selection.json](config/w5_selection.json)。
- 本阶段未评估测试集。

### 文件入口

| 内容 | 链接 |
|---|---|
| Final Baseline说明 | [使用说明](baseline/README_final_w0_w4.md) |
| 已运行Notebook | [查看Notebook](baseline/final_baseline_w0_w4.ipynb) |
| 实验脚本 | [查看代码](baseline/final_w0_w4.py) |
| 验证指标与改善率 | [查看比较表](baseline/final_results_w0_w4_local/weather_comparison_val.csv) |
| 全部验证结果 | [结果文件夹](baseline/final_results_w0_w4_local/) |

以下原有内容主要记录期中阶段。Final Baseline的运行方法和结果位置以上述说明为准。

---

## Quick Start

### 1. 环境准备

需要 Python 3.10+。推荐用虚拟环境，避免依赖冲突：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1        
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

依赖包含 `torch`（MLP 用），首次安装体积较大。

### 2. 在 VS Code 里选解释器

`Ctrl+Shift+P` → `Python: Select Interpreter` → 选择 `./.venv/Scripts/python.exe`。

### 3. 生成预处理数据

```powershell
python src/1_data_process.py
```

`data/processed/` 不进 Git，所以**每个组员克隆后必须运行一次**。成功后会看到：

```
data/processed/hour_processed.parquet
results/tables/split_summary.csv
results/tables/weathersit_by_split.csv
results/tables/is_rain_by_split.csv
results/tables/missing_hours.csv
config/feature_groups.json
```

### 4. 实验设置（Baseline 与 MLP 共用）

预测任务为：在上一小时结束、该小时记录可用后，
预测下一小时的总租借量。

- 训练集：2011 年。
- 验证集：2012 年 1—9 月。
- 测试集：2012 年 10—12 月，本阶段尚未评估。
- 所有方法使用相同的有效样本：训练 8,171 个，验证 6,516 个。
- W0：历史需求＋日历信息（12 个特征）。
- W1：在 W0 基础上加入上一小时天气（20 个特征）。
- 统一保留目标值和 W1 输入特征均完整的样本。

### 5. Baseline 实验与结果

Baseline 实验已完成，包含 Persistence、Daily naive、
Weekly naive、Ridge 和 XGBoost。
完整方法与运行说明见 [Baseline README](baseline/README.md)。

#### 代码与结果文件

| 文件 | 内容 |
|---|---|
| [实验 Notebook](baseline/baseline_learning.ipynb) | 完整代码、运行输出与解释 |
| [验证指标](baseline/results/metrics_val.csv) | 各组实验的 MAE、RMSE 和 R² |
| [逐小时预测](baseline/results/predictions_val.csv) | 验证小时的真实需求与预测值 |
| [Ridge 调参记录](baseline/results/ridge_tuning_val.csv) | 候选 alpha 及对应验证 MAE |
| [训练时间戳](baseline/results/train_timestamps.csv) | 实际使用的训练样本 |
| [实验配置](baseline/results/experiment_config.json) | 特征、模型参数及软件版本 |

#### 初步结论

Weekly naive 是三个简单预测方法中表现最好的参照。
在已测试配置中，按验证 MAE 选参后的 Ridge W1
取得最低 MAE，约为 47.028。

固定参数的 Ridge 和 XGBoost 加入上一小时天气后，
验证 MAE 分别降低约 1.45% 和 1.81%，
表明天气信息在基线模型上提供了小幅预测改善。

上述结果来自验证集，不代表统计显著性或因果关系。
不同参数配置的指标分别记录，不应合并为同一组实验结果。

### 6. MLP 实验与结果

MLP 是核心深度学习实验：用同一个网络、同一套训练配置，
只改变输入特征，比较 W0—W5 各特征组（无天气 vs 各天气编码）。

#### 运行

先按步骤 3 生成预处理数据，然后：

```powershell
python src/3_mlp.py
```

脚本对每个实验跑多个随机种子（默认 42 / 7 / 2024），
输出各种子指标和种子平均（均值 ± 标准差），结果写入 `mlp/results/`。

#### 模型与训练设置

- 结构：输入 → 128 → 64 → 1，ReLU，Dropout 0.1。
- 损失 / 优化器：MSELoss / Adam（lr=1e-3），batch size 256。
- 最多 300 epoch，早停 patience 30。
- 早停使用训练集内部按时间切出的 15% 子集，**验证集不参与模型选择**。
- 标准化（StandardScaler）只在训练集上拟合。
- 每个实验用相同种子集合训练多次，取指标平均，降低随机初始化影响。

#### 代码与结果文件

| 文件 | 内容 |
|---|---|
| [训练脚本](src/3_mlp.py) | MLP 训练、多种子平均、结果导出 |
| [逐种子指标](mlp/results/metrics_val.csv) | 每个种子一次运行 |
| [种子平均](mlp/results/metrics_val_summary.csv) | 均值 ± 标准差，报告主表用 |
| [逐小时预测](mlp/results/predictions_val.csv) | 验证小时真实值与各预测 |
| [实验配置](mlp/results/experiment_config.json) | 结构、训练配置、种子、版本 |
| [训练历史](mlp/results/training_history.csv) | 每个种子的早停损失历史 |

#### 验证集结果（种子平均）

| 组 | 新增特征 | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| W0（无天气） | — | **31.84 ± 0.51** | 50.95 ± 0.75 | 0.942 ± 0.002 |
| W1（基础天气 t-1） | weather_basic | 32.99 ± 0.11 | 52.36 ± 0.29 | 0.938 ± 0.001 |
| W2（滞后天气 t-2） | weather_lag | 33.11 ± 0.38 | 52.75 ± 0.78 | 0.938 ± 0.002 |
| W3（极端指标） | weather_extreme | 32.23 ± 0.25 | 51.34 ± 0.29 | 0.941 ± 0.001 |
| W4（累计天气） | weather_cumulative | 32.63 ± 0.37 | 51.92 ± 0.60 | 0.939 ± 0.001 |

#### W5 选组结果

W5 = W0 + 验证集优胜组并集。预注册选择规则：某组 Wk 入选当且仅当
`MAE(W0) − MAE(Wk) > max(0.5%×MAE(W0), 1×std(W0))` 且 2/3 种子方向一致。

各组相对 W0 的增益：W1 −1.15、W2 −1.27、W3 −0.39、W4 −0.79，
阈值 0.51，四组均为负增益、无一入选。

**结论：W5 = W0（选空）**。选择记录见 [config/w5_selection.json](config/w5_selection.json)。

敏感性检查：若将同一「相对 W0 改善」规则用于 baseline（Ridge/XGBoost），W1 与 W4 会入选
（Ridge：W1 47.06、W4 47.19，相对 W0 47.76 改善约 1.45% / 1.19%；
XGBoost：W1 47.36、W4 47.74，相对 W0 48.23 改善约 1.81% / 1.02%）。
即便如此，改善幅度很小，不改变「天气信息增益有限且方向因模型而异」的总体结论。
主分析仍以 MLP 为选组依据，与预注册规则一致。

#### 与 Baseline 对比（验证集 MAE）

| 方法 | W0 | W1 | W2 | W3 | W4 |
|---|---:|---:|---:|---:|---:|
| Ridge | 47.76 | **47.06** | 47.36 | 47.74 | 47.19 |
| XGBoost | 48.23 | **47.36** | 48.09 | 48.20 | 47.74 |
| MLP（种子平均） | **31.84** | 32.99 | 33.11 | 32.23 | 32.63 |

#### 初步结论

MLP 稳定大幅优于基线模型：MAE 约 31.8–33.1，相比最好基线（Ridge W1）的 47.0 降低约 32%。

在 MLP 上，四种天气编码（基础/滞后/极端/累计）均未超越无天气的 W0，
其中极端指标（W3）最接近但仍差 0.39。这与「历史需求滞后已隐式编码天气影响」一致：
天气的边际信息对 MLP 很小，额外的天气列只带来轻微过拟合。
线性/树模型上 W1、W4 有约 1–1.8% 的微小改善，方向因模型而异。
最终结论需在测试集上确认。

### 7. 结果对接

Baseline 与 MLP 使用相同的样本筛选规则（目标值和 W1 特征均完整），
按 `datetime` 对齐预测。比较不同方法时，请明确采用的实验配置与种子设置。
