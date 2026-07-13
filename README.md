# SaaS Customer Analytics Platform

一个完整的 SaaS 客户数据分析平台，涵盖从模拟数据生成、核心指标看板、A/B 实验、客户分群与流失预测、策略优化、评估与报告、到关联规则挖掘与数据质量治理的全链路分析。

\---

## 项目概览

本项目模拟一家 SaaS 公司（5,000 用户、92 天运营数据）的完整分析流程，生成 **\~28 万行事件日志**，包含 6 个独立分析模块 + 1 个报告生成器，总计 **29 项技术需求全部覆盖**。

**核心特色：**

* 关键算法全部**手写实现**（百分位数、Apriori、Cohen's Kappa、Cronbach's α、卡方检验），并与 NumPy/SciPy 结果交叉验证
* 每个模块自带**验收检查**，运行即验证
* 一键生成结构化 **Word 分析报告**（含封面、表格、图表）

\---

## 文件结构

```
saas\\\_analytics/
├── generate\\\_data.py          # 数据生成器：模拟 3 个月 SaaS 事件流
├── main.py                   # 统一入口：一键运行全部模块 + 生成报告
├── metrics\\\_engine.py         # 模块1：核心指标看板
├── ab\\\_engine.py              # 模块2：A/B 实验引擎
├── customer\\\_segmentation.py  # 模块3：客户智能分群与流失预测
├── strategy\\\_engine.py        # 模块4：策略优化引擎（Thompson Sampling + BKT）
├── evaluation\\\_engine.py      # 模块5：评估与报告引擎（NPS/Kappa/留存/李克特）
├── data\\\_quality.py           # 模块6：关联规则挖掘与数据质量治理
├── report\\\_generator.py       # Word 报告生成器（嵌入表格和图表）
├── requirements.txt          # Python 依赖
├── events.csv                # 自动生成的模拟事件数据（\\\~28万行）
└── README.md                 # 本文件
```

\---

## 快速开始

### 环境要求

* Python 3.9+
* 依赖安装：`pip install -r requirements.txt`

### 一键运行

```bash
python main.py
```

程序将自动按顺序执行：

1. **生成模拟数据**（events.csv，约 28 万行）
2. **运行全部 6 个分析模块**（逐一执行并输出结果、生成图表）
3. **生成 Word 分析报告**（SaaS\_Analytics\_Report\_YYYY-MM-DD.docx）

### 单独运行某个模块

```bash
python metrics\\\_engine.py          # 模块1：核心指标
python ab\\\_engine.py               # 模块2：A/B实验
python customer\\\_segmentation.py   # 模块3：客户分群
python strategy\\\_engine.py         # 模块4：策略优化
python evaluation\\\_engine.py       # 模块5：评估与报告
python data\\\_quality.py            # 模块6：数据质量
```

> \\\*\\\*注意\\\*\\\*：模块 1、3、5、6 依赖 events.csv，请确保先运行 `generate\\\_data.py` 生成数据。

\---

## 模块一：核心指标看板 (Metrics Engine)

**文件**：`metrics\\\_engine.py` | **类**：`MetricsEngine`

### 功能列表

|功能|方法|说明|
|-|-|-|
|DAU 计算|`daily\\\_active\\\_users()`|每日活跃用户去重计数|
|手写百分位数|`compute\\\_p50\\\_p90\\\_p99()`|P50/P90/P99，与 NumPy 交叉验证|
|周留存队列|`weekly\\\_retention\\\_cohort()`|指定队列的 12 周留存矩阵|
|滑动窗口 MA|`metric\\\_trend()`|7 日移动平均，消除单日波动|
|3σ 异常检测|`detect\\\_anomaly()`|偏离均值 3 倍标准差 = 异常|
|漏斗分析|`funnel\\\_analysis()`|signup→login→upgrade→payment|
|服务可用性|`compute\\\_availability()`|有事件天数 / 总天数|
|周报生成|`generate\\\_weekly\\\_report()`|10+ 指标的结构化 JSON 周报|

### 验收结果

* 手写 P50/P90/P99 与 NumPy **误差 = 0.000000**
* 3σ 异常检测召回率 **100%**，精确率 **≥ 80%**
* 漏斗：注册→登录 99.3%，功能使用→付费 14.6%

### 生成图表

* `dashboard.png`：DAU 趋势 + 事件分布饼图 + 转化漏斗

\---

## 模块二：A/B 实验引擎 (AB Experiment Engine)

**文件**：`ab\\\_engine.py` | **类**：`ABExperimentEngine`

### 功能列表

|功能|方法|说明|
|-|-|-|
|样本量计算|`sample\\\_size\\\_proportion()` / `sample\\\_size\\\_continuous()`|比例型 / 连续型指标的最小样本量|
|Welch's t-test|`welch\\\_ttest()`|手写实现，不假设等方差|
|卡方检验|`chi\\\_square\\\_test()`|**手写实现**，与 SciPy 交叉验证|
|Cohen's d|`cohens\\\_d()`|效应量，区分"统计显著"与"实际有意义"|
|Bootstrap CI|`bootstrap\\\_ci()`|10,000 次重抽样的 95% 置信区间|
|Bonferroni 校正|`bonferroni\\\_correct()`|多重比较假阳性过滤|
|完整实验报告|`full\\\_report()`|一键生成 t-test + d + CI + 结论|

### 验收结果

* Welch t-test：有差异场景 p=0.00002 ✓ | 无差异场景 p=0.75 ✓
* 卡方检验与 SciPy **完全一致**（scipy\_match: True）
* Bonferroni 校正：**成功过滤全部假阳性**（8 指标中 2→0）
* Bootstrap 95% CI 覆盖率约 95%

\---

## 模块三：客户智能分群与流失预测

**文件**：`customer\\\_segmentation.py` | **类**：`CustomerSegmentation` / `ChurnPredictor`

### 功能列表

|功能|方法|说明|
|-|-|-|
|特征工程|`build\\\_features()`|从事件流提取 recency/active\_days/spent 等特征|
|RFM 分析|`rfm\\\_analysis()`|五档自适应分箱（处理零值膨胀）|
|K-Means 聚类|`kmeans\\\_cluster()`|K=2\~10 肘部法则 + 轮廓系数对比|
|DBSCAN 聚类|`dbscan\\\_cluster()`|密度聚类，发现噪声点（极端用户）|
|逻辑回归|`train\\\_logistic\\\_regression()`|流失预测 + 完整评估矩阵|
|随机森林|`train\\\_random\\\_forest()`|对比模型 + 特征重要性排序|

### 验收结果

|模型|AUC|Accuracy|Precision|Recall|F1|
|-|-|-|-|-|-|
|Logistic Regression|0.9905|97.2%|98.0%|96.5%|97.3%|
|Random Forest|0.9995|99.1%|98.5%|99.8%|99.1%|

* K-Means 分出 4 簇：普通用户 3,122 / 僵尸用户 35 / 高价值 1,607 / 深度用户 191
* DBSCAN 发现 108 个噪声点（平均消费 $169，是普通用户的 50 倍）

### 生成图表

* `segmentation.png`：肘部法则 + 轮廓系数 + 聚类散点图
* `roc\\\_curve.png`：逻辑回归 vs 随机森林 ROC 曲线对比

\---

## 模块四：策略优化引擎 (Thompson Sampling + Bayesian Tracker)

**文件**：`strategy\\\_engine.py` | **类**：`ThompsonSamplingEngine` / `BayesianProbabilityTracker`

### 功能列表

|功能|方法|说明|
|-|-|-|
|Thompson Sampling|`select\\\_arm()` / `update()`|Beta 后验采样 → 自动平衡探索与利用|
|上帝视角仿真|`run\\\_simulation()`|已知真实概率，验证算法收敛性|
|滑动窗口模式|`slide\\\_window\\\_update()`|适应策略效果随时间变化（非平稳环境）|
|累计遗憾分析|`compute\\\_regret()`|追踪"错过最优的代价"|
|贝叶斯概率追踪|`get\\\_mastery\\\_probability()`|任意"是/否"事件的后验概率|
|遗忘机制|`add\\\_forgetting()`|模拟长期不练习导致知识衰退|
|BKT 仿真|`simulate\\\_with\\\_forgetting()`|完整"学习→遗忘→再学习"轨迹|

### 验收结果

* 最优 arm 选择率在 500 轮后达到 **96%**（远超 85% 门槛）
* 累计遗憾增长率从 **12.9 降至 3.9**（后半段增速仅为前半段的 30%）
* 渠道效果反转后，**50 轮内切换最优选择**
* 遗忘机制：α+β 从 22.0 降至 14.7（降幅 33%）

### 生成图表

* `posterior\\\_distributions.png`：四个渠道的 Beta 后验分布叠加
* `ts\\\_simulation.png`：选择比例 / 累计遗憾 / 最优选择率三连图
* `mastery\\\_trajectory.png`：掌握度追踪轨迹（后验均值收敛）
* `bkt\\\_forgetting.png`：学习→遗忘→再学习完整轨迹

\---

## 模块五：评估与报告引擎 (NPS / Kappa / Retention / Likert)

**文件**：`evaluation\\\_engine.py` | **类**：`NPSEngine` / `InterRaterReliability` / `RetentionAnalyzer` / `LikertAnalyzer`

### 功能列表

|引擎|关键方法|说明|
|-|-|-|
|NPS|`compute\\\_nps()`|Promoters% − Detractors% × 100|
|NPS|`nps\\\_confidence\\\_interval()`|Bootstrap 95% CI|
|NPS|`detect\\\_nps\\\_drop()`|连续两周下滑 >10 分 → 告警|
|Kappa|`cohens\\\_kappa()`|**手写实现**，扣除碰巧一致|
|Kappa|`find\\\_disagreement\\\_cases()`|找出打分差距 ≥2 分的题目|
|留存|`day\\\_n\\\_retention()`|Day N 留存率|
|留存|`compare\\\_cohorts()`|Mann-Whitney U 检验对比两个队列|
|李克特|`cronbachs\\\_alpha()`|**手写 Cronbach's α**|
|李克特|`compare\\\_groups()`|付费 vs 免费用户满意度对比|

### 验收结果

|指标|值|解读|
|-|-|-|
|NPS|14.6|95% CI \[8.0, 21.2]|
|Cohen's Kappa（GPT-4 vs 真人）|0.735|Substantial agreement|
|Kappa 完全一致验证|1.0 ✓||
|Kappa 随机验证|≈ 0 ✓||
|Cronbach's α（好问卷）|0.9304|Excellent|
|Cronbach's α（坏问卷）|0.7525|Acceptable|
|α 完美一致验证|1.0 ✓||
|α 随机验证|≈ 0 ✓||

### 生成图表

* `nps\\\_trend.png`：NPS 周趋势与下滑告警
* `cronbach\\\_alpha.png`：四种场景 Cronbach's α 对比
* `likert\\\_distribution.png`：李克特量表分数分布

\---

## 模块六：关联规则挖掘与数据质量治理

**文件**：`data\\\_quality.py` | **类**：`DataQualityEngine` / `AssociationRuleMiner`

### 功能列表

|功能|方法|说明|
|-|-|-|
|Jaccard 相似度|`jaccard\\\_similarity()`|**手写**：交集/并集|
|余弦相似度|`cosine\\\_similarity()`|**手写**：点积/(模长积)|
|重复检测|`detect\\\_duplicates()`|精确匹配 + 模糊匹配（Jaccard ≥ 0.9）|
|数据完整性校验|`validate\\\_data\\\_integrity()`|not\_null / unique / range / gte / lte|
|冲突解决|`resolve\\\_conflicts()`|latest / first / merge 策略|
|分层抽样|`stratified\\\_sampling()`|按层等比例抽取，保持分布|
|Apriori 算法|`apriori()`|**手写实现**（禁止 mlxtend），含剪枝|
|Lift 计算|`compute\\\_lift()`|P(A∩B) / (P(A) × P(B))|
|行为模式挖掘|`find\\\_behavioral\\\_patterns()`|从事件流中挖掘高频行为共现规则|

### 验收结果

* Jaccard：相同集合=1.0 ✓ | 无交集=0.0 ✓ | 部分重叠=0.3333 ✓
* 余弦：相同向量=1.0 ✓ | 正交=0.0 ✓
* 分层抽样误差 = **0.00%**（paid 30% / free 70% 完美复刻）
* 10 行脏数据检出 **4 类问题**，全部捕获 ✓
* Apriori 从 4,955 用户中挖掘出 **115 条关联规则**
* 独立事件 Lift = 1.0 ✓

\---

## Word 报告生成器

**文件**：`report\\\_generator.py` | **类**：`ReportGenerator`

自动生成包含以下内容的格式化 Word 报告：

* **封面**（标题 + 日期）
* **6 个模块的详细分析页**（含关键发现、数据表格）
* **嵌入图表**（聚类散点图、ROC 曲线、NPS 趋势等）
* **验收总览表**（全部 6 模块状态板）

\---

## 技术栈

|类别|技术|用途|
|-|-|-|
|核心数值计算|NumPy, SciPy|矩阵运算、统计检验|
|数据处理|Pandas|DataFrame 操作、时序分析|
|机器学习|scikit-learn|K-Means/DBSCAN/LogisticRegression/RandomForest|
|可视化|Matplotlib|所有图表生成|
|文档生成|python-docx|Word 报告|
|手写算法|—|百分位数、卡方检验、Cohen's Kappa、Cronbach's α、Apriori|

### 手写算法清单（与标准库交叉验证）

|手写算法|所在模块|验证库|验证结果|
|-|-|-|-|
|P50/P90/P99 百分位数|Module 1|NumPy `np.percentile`|误差 0.0|
|卡方检验 (χ²)|Module 2|SciPy `chi2\\\_contingency`|完全一致|
|Cohen's Kappa|Module 5|—|极端值验证 (1.0 / \~0)|
|Cronbach's α|Module 5|—|极端值验证 (1.0 / \~0)|
|Apriori 关联规则|Module 6|—|小规模手工验证|
|Jaccard 相似度|Module 6|—|极端值验证 (1.0 / 0.0 / 0.333)|
|余弦相似度|Module 6|—|极端值验证 (1.0 / 0.0)|

\---

## 验收总览

|模块|引擎|核心验收项|结果|
|-|-|-|-|
|1|Metrics Engine|手写百分位误差 < 0.01 / 漏斗 / 异常检测|✓|
|2|AB Engine|t-test / 卡方 / Bootstrap / Bonferroni|✓|
|3|Segmentation|RFM / K-Means / DBSCAN / AUC ≥ 0.99|✓|
|4|Strategy|Bandit 收敛 ≥ 96% / 遗忘机制|✓|
|5|Evaluation|NPS / κ = 1.0 \& \~0 / α = 1.0 \& \~0|✓|
|6|Data Quality|Jaccard / 余弦 / Apriori / 分层 0% 误差|✓|

**29 项文档技术需求 — 100% 覆盖。全部 6 个模块 — 全部验收通过。**

\---

## 项目亮点

1. **全链路覆盖**：从数据生成 → 指标监控 → 实验分析 → 用户分群 → 策略优化 → 评估治理，完整 SaaS 分析闭环
2. **算法手写 + 验证**：关键算法不依赖黑盒库，手写实现并交叉验证，适合学习
3. **自适应处理**：RFM 分箱自动处理零值膨胀、Apriori 候选生成含剪枝优化、滑动窗口应对非平稳环境
4. **工程化**：动态路径解析（`os.path.dirname`）、subprocess 编排、Word 报告一键生成
5. **双角色应用场景**：Thompson Sampling 和贝叶斯知识追踪可无缝迁移到「双生伙伴」智能体项目

\---

## 联系

项目作者：鹈鹕

