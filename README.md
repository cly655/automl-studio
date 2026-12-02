# AutoML Studio

一个可直接运行的「表格数据自动建模」网页工具：上传 CSV、选择目标列，自动完成数据质量检查、数据概览、分类/回归判断、5 折交叉验证、多模型指标对比、结果可视化、特征重要性、模型导出与预测导出。

项目基于 **Flask + pandas + scikit-learn**，集成 LightGBM、XGBoost、CatBoost 等可选提升模型。所有计算都在本机完成，不依赖联网、CDN 或任何外部 API，适合课程作业、答辩演示和作为 AutoML baseline 的开源示例。

## 功能特性

- **拖拽上传 CSV**：支持中文列名、带逗号/引号的字段，自动尝试 UTF-8 / GBK 编码。
- **示例数据集**：首页可直接加载 Iris（分类）、乳腺癌诊断（分类）、糖尿病进展（回归），也保留原 `sample.csv`。
- **数据质量卡片**：缺失单元格比例、重复行、IQR 异常值数量、类别不平衡比例，以及数值特征相关性热力图。
- **数据概览**：前 10 行预览、行列数、每列 dtype、缺失值统计、重复行、内存占用。
- **目标分布**：分类展示类别计数，回归展示描述统计与直方图；切换目标列即时刷新。
- **自动任务识别**：非数值目标或唯一值较少的数值目标识别为分类，其余识别为回归，也可手动切换。
- **统一预处理管线**：`Pipeline + ColumnTransformer`
  - 数值列：中位数填充；线性模型额外标准化。
  - 类别列：众数填充 + 独热编码（`handle_unknown="ignore"`，限制最大类别数）。
- **多模型对比**：逻辑/线性回归、随机森林、极端随机树，以及可选 LightGBM / XGBoost / CatBoost。
- **可选超参数搜索**：对每个选中模型执行 `RandomizedSearchCV`（`cv=3`、单线程），记录最佳参数与搜索耗时；默认关闭。
- **结果可视化**：分类混淆矩阵（计数 + 归一化百分比 + 每类 P/R/F1/Support）、二分类 ROC/PR 曲线、多分类宏平均 ROC/PR；回归预测值 vs 真实值散点、残差直方图与残差统计。
- **诚实评估**：可视化标签来自 `cross_val_predict(method="predict_proba")` 的折外概率 argmax，不使用训练集拟合结果冒充泛化。
- **模型导出**：下载包含预处理与模型的完整 `.joblib` Pipeline；下载 JSON 模型卡（任务、目标、最佳模型、参数、指标、特征、样本数、库版本、时间）。
- **实验历史**：`/history` 展示进程内所有训练运行（目标、任务、最佳模型、主指标、耗时、时间、结果链接）。
- **界面与交互**：步骤条（上传 → 配置 → 结果）、卡片分区、响应式布局、加载遮罩、深色模式（`localStorage` + CSS 变量，无外部资源）。

## 界面预览

| 上传页 | 数据概览（含质量卡片与相关性热力图） |
| --- | --- |
| ![上传页](docs/screenshots/01-home.png) | ![数据概览](docs/screenshots/02-profile.png) |

| 训练结果（6 模型 + 可视化） | 超参数搜索结果 | 实验历史 |
| --- | --- | --- |
| ![训练结果](docs/screenshots/03-results.png) | ![调参结果](docs/screenshots/04-results-tuned.png) | ![实验历史](docs/screenshots/05-history.png) |

## 快速开始

要求 Python 3.13（本项目在 Python 3.13.0 上验证）。

```bash
cd automl_studio

# 建议使用虚拟环境
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

python -m pip install -r requirements.txt
python app.py
```

浏览器打开 <http://127.0.0.1:5000>，点击示例数据集即可体验完整流程。

环境变量：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `HOST` | `127.0.0.1` | 监听地址；Docker 中设为 `0.0.0.0` |
| `PORT` | `5000` | 监听端口 |
| `AUTOML_DEBUG` | 未设置 | 设为 `1` 打开 Flask 调试模式 |
| `AUTOML_SECRET_KEY` | 随机生成 | Flask session 密钥 |

## Docker

```bash
docker build -t automl-studio .
docker run --rm -p 5000:5000 automl-studio
```

镜像基于 `python:3.13-slim`，安装 `libgomp1` 以满足 LightGBM / XGBoost 的 OpenMP 运行依赖，默认 `HOST=0.0.0.0`、`PORT=5000`。

## 使用流程

1. 上传 CSV，或从首页直接加载示例数据集。
2. 在数据概览页查看数据质量、相关性热力图、列信息和目标分布。
3. 选择目标列、任务类型（默认自动识别）和参与对比的模型；按需勾选超参数搜索。
4. 点击「开始训练」，等待交叉验证（开启调参时更慢）。
5. 查看指标对比、混淆矩阵/ROC/PR 或回归诊断图、最佳模型与特征重要性。
6. 下载 OOF 预测、测试集预测、`.joblib` 模型与 JSON 模型卡。
7. 在「实验历史」中回看本次进程内的运行记录。

## 项目结构

```text
automl_studio/
├── app.py                  # Flask 入口与路由（上传、训练、结果、导出、历史）
├── automl/
│   ├── __init__.py
│   ├── data.py             # CSV 读取、数据画像、数据质量、目标分布、任务推断
│   ├── training.py         # 预处理、模型注册、CV、调参、指标、重要性、预测
│   ├── plots.py            # 混淆矩阵、ROC/PR、回归诊断、相关性热力图（Agg + data URI）
│   └── store.py            # 进程内数据/结果存储（LRU 上限）与运行摘要
├── templates/
│   ├── base.html
│   ├── _stepper.html       # 全局步骤条
│   ├── index.html          # 上传页与示例数据集
│   ├── profile.html        # 数据质量、概览与训练设置
│   ├── results.html        # 指标、可视化、导出、预测
│   ├── history.html        # 实验历史
│   └── error.html
├── static/
│   ├── css/style.css       # 样式与深色模式变量
│   └── js/app.js           # 拖拽上传、加载状态、目标分布联动、主题与调参开关
├── samples/
│   ├── iris.csv            # 150 行 × 5 列（分类）
│   ├── breast_cancer.csv   # 569 行 × 31 列（二分类）
│   └── diabetes.csv        # 442 行 × 11 列（回归）
├── tests/
│   ├── test_smoke.py       # 原有端到端冒烟测试
│   └── test_features.py    # 新模型、调参、可视化、导出、历史、示例数据
├── .github/workflows/ci.yml
├── Dockerfile
├── .dockerignore
├── LICENSE                 # MIT
├── requirements.txt        # 固定版本
├── sample.csv              # 原 Iris 示例（兼容保留）
└── README.md
```

## 模型与指标

| 任务 | 算法 | 主要指标 | 选择依据 |
| --- | --- | --- | --- |
| 分类 | 逻辑回归、随机森林、极端随机树、LightGBM、XGBoost、CatBoost | Accuracy、F1 (macro)、F1 (weighted) | F1 (macro) 均值最高 |
| 回归 | 线性回归、随机森林、极端随机树、LightGBM、XGBoost、CatBoost | RMSE、MAE、R² | R² 均值最高 |

- 提升模型均为可选依赖，导入失败时自动从页面隐藏并跳过；所有树模型 / boosting 强制单线程（`n_jobs=1` / `nthread=1` / `thread_count=1`），避免部分 Windows 环境的 OpenMP 卡死。
- 分类使用 `StratifiedKFold`，回归使用 `KFold`；样本太少时自动降折并提示。
- 最佳模型会用全量数据重新拟合；OOF 预测由 `cross_val_predict` 生成，每条样本都由未见过它的那一折模型预测。
- 特征重要性优先聚合树模型的 `feature_importances_` 或线性模型系数，并映射回原始列名；模型不支持时退回 `permutation_importance`。
- 高基数类别列（唯一值 > 60 且占比 > 20%）会被自动忽略并在结果页提示。

### 超参数搜索

- 默认关闭，在数据概览页勾选「启用超参数搜索（较慢）」后生效。
- 对每个选中模型执行 `RandomizedSearchCV`：`cv=3`、`n_jobs=1`、固定 `random_state`，迭代次数可配置（默认 8）。
- 搜索参数键统一带 `model__` 前缀，直接作用于 `Pipeline` 的 `model` 步骤。
- 表中调参后的指标取自搜索阶段的交叉验证结果；最佳模型按调参结果排序，并用最优参数在全量数据上重新拟合。
- 结果页、模型卡和历史页都会标注「已调参 / 未调参」并展示最佳参数。

## 可视化与导出

- 分类：
  - 混淆矩阵图（格子内为样本数与行归一化百分比）。
  - 明细表（计数 + 百分比）与每类 Precision / Recall / F1 / Support。
  - 二分类：ROC 曲线（含 AUC）与 PR 曲线（含 AP）。
  - 多分类（≤ 8 类）：宏平均 ROC / PR（一对多）；更多类别时明确提示只展示混淆矩阵。
- 回归：预测值 vs 真实值散点、残差分布直方图、残差均值与标准差。
- 所有图表由 matplotlib `Agg` 后端在内存中生成，以 `data:image/png;base64,...` 传入模板，不落盘。
- `/results/<run_id>/model` 导出 `.joblib`（含预处理与模型步骤，可直接 `joblib.load(...).predict(X)`）。
- `/results/<run_id>/modelcard` 导出 JSON 模型卡，记录任务、目标、最佳模型、参数、指标、特征列、样本数、依赖版本与生成时间。

## 实验历史

- `/history` 列出当前进程内的运行摘要，按时间倒序，最多保留 20 条。
- 记录目标列、任务类型、最佳模型、主指标、耗时、时间、调参状态与结果链接。
- **这是进程内存储**：服务重启后清空，多进程部署不共享；生产环境应替换为数据库或对象存储。

## 已验证

环境：Windows、Python 3.13.0、Flask 3.1.3、pandas 3.1.1、NumPy 2.5.4、scikit-learn 1.9.1、LightGBM 4.7.0、XGBoost 3.4.1、CatBoost 1.2.10、matplotlib 3.11.2。

```text
$ python -m pytest -q
..........                                                               [100%]
10 passed in 71.00s (0:01:11)
```

测试覆盖：

1. 首页上传界面与示例数据集渲染。
2. 上传 `sample.csv` → 数据概览 → 目标列分布 API → 训练全部默认模型 → 指标页 → 下载 OOF 预测 → 上传测试集预测 → 下载测试集预测 CSV。
3. 合成回归数据 → 自动识别回归 → 线性回归训练 → 返回 RMSE/MAE/R²。
4. 中文列名 + GBK 编码 + 含逗号/引号的字段读取。
5. XGBoost / CatBoost 在当前环境可用，并出现在分类、回归模型列表中。
6. `tune=True`（`tune_iter=2`）记录最佳参数、搜索耗时；OOF 标签等于折外概率 argmax；混淆矩阵与 ROC/PR 图存在。
7. 二分类乳腺癌数据的 ROC/PR/AUC 生成。
8. 上传 Iris → 训练 RandomForest + XGBoost + CatBoost → 结果页含 data URI → 下载 `.joblib` → 下载 JSON 模型卡 → `/history` 可见。
9. 加载 diabetes 示例 → 回归训练 → 散点图、残差图与残差统计。
10. 非法示例 key 不会读取任意路径。

> 首次导入 sklearn / XGBoost / CatBoost 冷启动较慢；热缓存后单次 Iris 全模型训练明显更快。完整测试在热缓存下约 1.3 分钟，冷启动约 2.5 分钟，均在 5 分钟以内。

## 已知限制

- **内存存储**：上传数据、模型和运行历史保存在进程内，服务重启或超过保留上限后失效；不支持多进程/多用户隔离，也没有登录鉴权。
- **单目标、单表**：一次只训练一个目标列，不支持多表关联、时间序列或文本/图像特征。
- **不自动做特征工程**：没有特征交叉、目标编码或自动特征选择；超参数搜索也只是轻量随机搜索。
- **指标口径**：调参时表内指标来自 3 折搜索 CV，未调参时为完整的 5 折 CV；结果页已标注，但两者不宜直接逐位比较。
- **类别处理**：高基数类别列会被丢弃；类别极不平衡时只有部分树模型启用了 `class_weight`。
- **可视化上限**：相关性热力图最多展示 12 个数值列，超过 5000 行会抽样；分类类别超过 8 个时只展示混淆矩阵。
- **可选依赖**：XGBoost / CatBoost / LightGBM 任一未安装时会自动隐藏对应模型，其余模型仍可训练。
- **规模上限**：单文件限制 32 MB；数据量很大时训练会明显变慢，且所有模型默认单线程。
- **Docker 字体**：slim 镜像未安装中文字体，图表中的中文可能回退为方框/默认字体；本机 Windows 使用 Microsoft YaHei / SimHei。

## License

本项目使用 [MIT License](LICENSE)。
