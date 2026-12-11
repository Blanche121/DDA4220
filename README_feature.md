# 特征工程与实验输入说明（README_feature.md）

本文件说明 `src/1_data_process.py` 的产物、变量含义和使用方法。所有实验请以本文件与
`config/feature_groups.json` 为准，避免不同成员使用不同特征列或不同样本。

---

## 1. 运行方法

```bash
python src/1_data_process.py
```
运行后会生成/更新：

data/processed/hour_processed.parquet

data/processed/mlp_features.parquet

data/processed/gru_sequences.npz

data/processed/scaler_seq.joblib

data/processed/scaler_static_W1.joblib

data/processed/scaler_static_W5.joblib

data/processed/scaler_y.joblib

results/tables/*.csv

config/feature_groups.json

data/processed/ 下的文件由脚本生成，通常不提交 Git；需要复现时本地重新运行即可。

## 2. 信息准则与防泄漏
- 预测任务：在 t-1 小时结束、该小时记录可用后，预测 t 小时总租借量 cnt。

- 主结果特征不得使用 t 时刻实际天气。

- weather_basic 是 t-1 时刻实测天气；weather_lag 是 t-2 时刻天气；
- weather_extreme 基于 t-1 构造；weather_cumulative 是 t-3 至 t-1 的累计。

- weather_target_hour 是 t 时刻实测天气，只用于事后回测和分组误差分析，不进入模型输入。

- 所有标准化器只在训练集拟合，验证/测试只做 transform。

- 时间切分严格按时间，不 shuffle：

   - train：2011 年；

    - val：2012 年 1–9 月；

    - test：2012 年 10–12 月。

## 3. 特征组 W0–W5

| 组 |	含义	| 相对 W0 新增 |
|---|---|---|
| W0| 	时间 + 历史需求 |	无 |
| W1|	W0 + t-1 基础天气 |	weather_basic |
| W2|	W0 + t-2 滞后天气 |	weather_lag|
| W3|	W0 + t-1 极端天气指标 |	weather_extreme |
| W4|	W0 + 过去 3 小时恶劣天气累计 |	weather_cumulative|
| W5|	W0 + 验证集优胜组并集 |	由 config/w5_selection.json 决定|

W1–W4 都是“W0 + 各自特色指标”的独立分叉，不是嵌套关系。W5 是组合组。

### 3.1 W0 特征
- hr_sin, hr_cos：小时周期编码；

- weekday_sin, weekday_cos：星期周期编码；

- workingday：是否工作日；

- mnth_sin, mnth_cos：月份周期编码；

- cnt_lag1, cnt_lag2, cnt_lag3：前 1/2/3 小时需求；

- cnt_lag24：昨天同小时需求；

- cnt_lag168：上周同小时需求。

### 3.2 W1 新增：weather_basic
|变量|	含义|
|---|---|
|temp_lag1|	t-1 归一化温度|
|atemp_lag1|	t-1 体感温度（已综合 temp/hum，可能与 temp/hum 共线）|
|hum_lag1|	t-1 湿度|
|windspeed_lag1|	t-1 风速|
|weathersit_1_lag1|	t-1 天气为 clear/partly cloudy 的 one-hot|
|weathersit_2_lag1|	t-1 天气为 mist + cloudy 的 one-hot
|weathersit_3_lag1|	t-1 天气为 light rain/snow 的 one-hot|
|weathersit_4_lag1|	t-1 天气为 heavy rain/snow/fog 的 one-hot|

用法：W1 回答“基础天气快照是否有增益”。atemp 已是 temp+hum 组合，若与 temp、hum
同时入模要注意共线性；线性模型可考虑正则或删列，MLP 可保留并加 dropout。

### 3.3 W2 新增：weather_lag
|变量|	含义|
|---|---|
|temp_lag2, atemp_lag2, hum_lag2, windspeed_lag2	|t-2 时刻天气|
|weathersit_1_lag2 … weathersit_4_lag2	|t-2 时刻天气类别 one-hot|

用法：W2 回答“更早的天气滞后是否比 t-1 快照更有信息”。注意 W2 不包含 W1，是独立分叉。

### 3.4 W3 新增：weather_extreme
|变量|	含义|
|---|---|
|is_heavy_rain_lag1|	t-1 weathersit = 4，大雨/雪/雾|
|is_extreme_heat_lag1|	t-1 temp > 0.8，约 32.8°C|
|is_high_wind_lag1|	t-1 windspeed > 0.6，约 40.2 km/h|

用法：W3 检验“阈值/非线性编码”是否有效。is_heavy_rain_lag1 与 W1 的
weathersit_4_lag1 信息等价，W5 合并时要去重。W3 特征少，若表现不佳不能断言极端天气无用，
只能说明“仅这三个阈值二值信息不足”，报告需写 limitation。

### 3.5 W4 新增：weather_cumulative
|变量|	含义|
|---|---|
|adverse_weather_hours_3h|	t-3 至 t-1 中 weathersit ∈ {3,4} 的小时数（0–3）|

用法：W4 检验“累计恶劣天气是否比单小时天气更强”。该变量同时涵盖雨、雪、雾，不应只称
“rain”。只有 1 个特征，若表现差不能断言累计效应无用。

### 3.6 W5：验证集优胜组并集
W5 = W0 + 入选的 W1–W4 add_features 并集。选择规则由评估负责人在验证集上执行，
只看验证集，不看测试集。选择后新建：

```json
{"selected_groups": ["W1", "W3"]}
```
保存为 `config/w5_selection.json`，再运行 `python src/1_data_process.py`。
未配置时 W5 的 add_features 为空，MLP 的 W5 等于 W0。
注意：GRU 的 X_static_W5 在未配置时会回退为 W1 静态天气列，避免空静态输入；
若要做严格 W5=W0 对照，请使用 X_static_W1 或先配置 W5。

W5 的验证集指标是“选择后的乐观估计”，报告需标注；测试集指标才是最终确认。

## 4. 输出文件与用法
### 4.1 data/processed/hour_processed.parquet
完整逐小时表，含原始列、目标、滞后特征、分组列。主要用于检查数据和事后分析。
注意：其中 `weather_target_hour` 相关列（`temp、weathersit_*` 等）是目标时刻天气，
只用于评估分组，不得作为模型输入。

### 4.2 data/processed/mlp_features.parquet
MLP 用长表。每行是一个样本，包含：

`datetime`：目标小时时间；

`sample_id`：%Y%m%d%H，所有输出对齐用；

`split`：train / val / test；

`group`：W0–W5；

`y_true`：目标 cnt；

该组对应特征列。

用法：按 `group == "Wk"` 筛选，特征列以 `config/feature_groups.json` 为准。
所有组共享同一批 `sample_id`，可直接比较。

### 4.3 data/processed/gru_sequences.npz
GRU 输入。包含：

|键	|形状/含义|
|---|---|
|`X_seq`	|`(N, 24, len(seq_cols))`，窗口为 t-24 … t-1 的历史需求 + 时间特征|
|`X_static_W1`	|`(N, 8)`，目标行 t 的 `weather_basic`（`temp_lag1` 即 t-1 天气）|
|`X_static_W5`	|`(N, len(W5 add_features))`，目标行 t 的 W5 静态天气；未配置时回退 W1
|`y`	|标准化后的目标，训练用|
|`y_raw`	|原始 `cnt`，评估用|
|`sample_id`	|与 MLP 对齐用|
|`split	`|train / val / test|
|`feature_names_seq`	|`X_seq` 每步列名，当前为 ["cnt"] + 时间特征|
|`feature_names_static_W1`	|`X_static_W1` 列名|
|`feature_names_static_W5`	|`X_static_W5 `列名|
|`window`	|窗口长度，当前 24|

关键防泄漏说明：`X_seq` 最后一步是 t-1，不包含目标小时 t 的 `cnt`；
`X_static_W1/W5` 来自目标行 t 的 `_lag1` 等列，实际是 t-1 及更早天气，不是 t 时刻天气。
标准化器已保存，训练时直接加载 transform，不要重新对全量数据 fit。

### 4.4 标准化器
`scaler_seq.joblib`：`X_seq` 标准化；

`scaler_static_W1.joblib`：`X_static_W1` 标准化；

`scaler_static_W5.joblib`：`X_static_W5` 标准化；

`scaler_y.joblib`：目标标准化；评估时用 `inverse_transform` 还原。

全部只在训练集拟合。

### 4.5 results/tables/eval_labels.csv
评估标签表，列包括：

`sample_id`、`datetime`、`split`、`y_true`；

`hour`：目标小时 0–23；

`is_peak`：是否 7–9、17–19 高峰；

`weathersit`、`is_rain`、`is_heavy_rain`、`is_extreme_heat`、`is_high_wind`：
目标时刻 t 的天气分组列。

用法：按 sample_id 对齐模型预测，做分组 MAE、峰值低估率。
这些天气列是目标时刻天气，只用于分组/事后回测，不是模型输入。

### 4.6 汇总表
`feature_summary.csv`：每个 `group` × `split` 的样本数。正常应各组一致；若不一致，说明特征缺失筛选有问题。

`feature_group_summary.csv`：每组特征数和特征列表，报告 Method/Appendix 可直接引用。

`gru_sample_ids.csv`：GRU 实际使用的 `sample_id` 与 `split`。GRU 可能因窗口历史不足而比 MLP 少样本，对齐时以该表为准。

`split_summary.csv`、`weathersit_by_split.csv`、`is_rain_by_split.csv`、
`weather_indicators_by_split.csv`、`missing_hours.csv`：数据质量与分组统计。

### 4.7 config/feature_groups.json
特征唯一来源。包含 W0–W5 定义、GRU 序列/静态列说明、防泄漏说明。
所有实验列顺序和列名以此为准。

## 5. 推荐使用流程

- 运行 python src/1_data_process.py。

- 检查 feature_summary.csv：W0–W5 各 split 样本数是否一致。

- MLP：读 mlp_features.parquet，按 group 筛 W0–W5。

- GRU：读 gru_sequences.npz，用 X_seq + X_static_W1/W5，batch_first=True。

- 验证集选配置；W5 选择结果写 config/w5_selection.json 后重跑脚本。


## 6. 注意事项
不要用测试集选 W5 或调参。

不要把 weather_target_hour 列加入模型输入。

不要对全量数据重新拟合标准化器。

MLP 与 GRU 样本可能不完全相同；对齐时用 sample_id，并在报告中说明 GRU 丢弃窗口数。

W5 未配置时，MLP W5 = W0；GRU X_static_W5 回退 W1，解释结果时注意。
