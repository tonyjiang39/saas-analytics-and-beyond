# -*- coding: utf-8 -*-
"""
模块 5：评估与报告引擎
NPS / Cohen's Kappa / 留存分析 / 李克特量表 & Cronbach's α
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

# ══════════════════════════════════════════════════════════════
#  1. NPS 分析引擎
# ══════════════════════════════════════════════════════════════

class NPSEngine:
    """
    NPS（Net Promoter Score）分析引擎

    核心公式：
      NPS = (Promoters% - Detractors%) × 100
      Promoters: 9-10 分 → 会主动推荐你的人
      Passives:  7-8 分  → 满意但不会主动推荐
      Detractors: 0-6 分 → 不满意，可能贬损你的人

    取值范围：-100 到 +100
    > 40：优秀
    0~40：还行
    < 0：危险
    """

    @staticmethod
    def classify(score: int) -> str:
        """把单个分数归入三类"""
        if score >= 9:
            return "promoter"
        elif score >= 7:
            return "passive"
        else:
            return "detractor"

    def compute_nps(self, scores: list) -> float:
        """
        计算 NPS。
        例：[9, 6, 10, 8, 3, 7, 10, 5, 9, 0]
        Promoters: 4人(40%), Detractors: 4人(40%)
        NPS = (40% - 40%) × 100 = 0
        """
        n = len(scores)
        if n == 0:
            return 0.0

        promoters = sum(1 for s in scores if s >= 9)
        detractors = sum(1 for s in scores if s <= 6)

        pct_p = promoters / n
        pct_d = detractors / n

        return round((pct_p - pct_d) * 100, 1)

    def compute_distribution(self, scores: list) -> dict:
        """返回三类的数量和百分比"""
        n = len(scores)
        promoters = sum(1 for s in scores if s >= 9)
        passives = sum(1 for s in scores if 7 <= s <= 8)
        detractors = sum(1 for s in scores if s <= 6)
        return {
            "promoters": promoters,
            "passives": passives,
            "detractors": detractors,
            "promoter_pct": round(promoters / n * 100, 1) if n > 0 else 0,
            "passive_pct": round(passives / n * 100, 1) if n > 0 else 0,
            "detractor_pct": round(detractors / n * 100, 1) if n > 0 else 0,
            "total": n,
        }

    def nps_confidence_interval(self, scores: list, ci: float = 0.95,
                                 n_bootstrap: int = 10000) -> tuple:
        """
        NPS 的 Bootstrap 置信区间。
        因为 NPS 是两个比例的差，分布不一定是正态的，
        用 Bootstrap（从原始数据中重复随机抽样）来估计最靠谱。

        原理：
        - 从 scores 里有放回地抽取 n 个分数，算一次 NPS
        - 重复 10000 次，得到 10000 个 NPS 值
        - 取第 2.5% 和第 97.5% 作为 95% 置信区间
        """
        n = len(scores)
        scores_arr = np.array(scores)
        nps_samples = np.zeros(n_bootstrap)

        for i in range(n_bootstrap):
            sample = np.random.choice(scores_arr, size=n, replace=True)
            nps_samples[i] = self.compute_nps(sample.tolist())

        alpha = (1 - ci) / 2
        lower = np.percentile(nps_samples, alpha * 100)
        upper = np.percentile(nps_samples, (1 - alpha) * 100)

        return (round(lower, 1), round(upper, 1))

    def nps_by_segment(self, scores: list, segments: list) -> pd.DataFrame:
        """
        按分群计算 NPS。
        例：把用户按"付费/免费"分组，分别算每组的 NPS。
        segments = ["paid", "free", "paid", "free", ...]
        """
        df = pd.DataFrame({"score": scores, "segment": segments})
        results = []
        for seg_name, group in df.groupby("segment"):
            seg_scores = group["score"].tolist()
            nps_val = self.compute_nps(seg_scores)
            dist = self.compute_distribution(seg_scores)
            ci_low, ci_high = self.nps_confidence_interval(seg_scores)
            results.append({
                "segment": seg_name,
                "n": dist["total"],
                "nps": nps_val,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "promoter_pct": dist["promoter_pct"],
                "detractor_pct": dist["detractor_pct"],
            })
        return pd.DataFrame(results).sort_values("nps", ascending=False)

    def nps_trend(self, weekly_scores: list) -> pd.Series:
        """
        NPS 周趋势。
        weekly_scores = [
            [9,8,10,6,...],  # 第1周的分数
            [7,10,9,5,...],  # 第2周的分数
            ...
        ]
        返回每周的 NPS。
        """
        weekly_nps = [self.compute_nps(scores) for scores in weekly_scores]
        return pd.Series(weekly_nps, name="nps")

    def detect_nps_drop(self, weekly_nps: list, threshold: float = 10.0,
                         consecutive_weeks: int = 2) -> list:
        """
        检测 NPS 连续下滑。

        对应 PRD 场景：
        "如果 NPS 连续两周下滑超过 10 个百分点，触发告警"

        返回触发告警的周索引列表。
        """
        alerts = []
        for i in range(consecutive_weeks, len(weekly_nps)):
            # 检查最近 consecutive_weeks 周是否每相邻两周都下滑超过 threshold
            all_drop = True
            for j in range(i - consecutive_weeks + 1, i + 1):
                drop = weekly_nps[j - 1] - weekly_nps[j]
                if drop < threshold:
                    all_drop = False
                    break
            if all_drop:
                alerts.append(i)
        return alerts

# ══════════════════════════════════════════════════════════════
#  2. 评分者一致性评估引擎
# ══════════════════════════════════════════════════════════════

class InterRaterReliability:
    """
    评分者一致性评估引擎。

    场景：GPT-4 和真人老师分别给同一批回答打分。
    你怎么判断 GPT-4 打的分和真人的是否一致？
    光看"一致率"不够——如果大部分题答案是"对"，
    两人都疯狂打"对"，那"一致率"天然就高。
    Cohen's Kappa 扣除了"碰巧一致"的影响。
    """

    def cohens_kappa(self, rater1: list, rater2: list) -> float:
        """
        手写 Cohen's Kappa（禁止用 sklearn）。

        步骤：
        1. 建一个 2×2 的混淆矩阵（两人都说是/一人说是一人说否/等）
        2. 算实际一致率 Po = (两人都说是 + 两人都说否) / 总数
        3. 算碰巧一致率 Pe = 两人各自说"是"的概率乘积 + 各自说"否"的概率乘积
        4. κ = (Po - Pe) / (1 - Pe)

        例：
                Rater2=是  Rater2=否
        Rater1=是     50          5
        Rater1=否     10         35

        Po = (50+35)/100 = 0.85
        Rater1 说是的概率 = (50+5)/100 = 0.55
        Rater2 说是的概率 = (50+10)/100 = 0.60
        碰巧都是"是" = 0.55×0.60 = 0.33
        碰巧都是"否" = 0.45×0.40 = 0.18
        Pe = 0.33+0.18 = 0.51
        κ = (0.85-0.51)/(1-0.51) = 0.69
        """
        # 找出所有类别
        categories = sorted(set(rater1 + rater2))
        n_cat = len(categories)
        n = len(rater1)

        if n == 0:
            return 1.0

        # 建混淆矩阵
        matrix = {}
        for i in range(n):
            pair = (rater1[i], rater2[i])
            matrix[pair] = matrix.get(pair, 0) + 1

        # Po: 对角线元素（两人一致）的总和
        po = sum(matrix.get((c, c), 0) for c in categories) / n

        # Pe: 每种分类的"碰巧一致"概率之和
        pe = 0.0
        for c in categories:
            p_r1 = sum(1 for x in rater1 if x == c) / n
            p_r2 = sum(1 for x in rater2 if x == c) / n
            pe += p_r1 * p_r2

        if pe == 1.0:
            return 1.0

        kappa = (po - pe) / (1 - pe)
        return round(kappa, 4)

    def kappa_interpretation(self, kappa_value: float) -> str:
        """Kappa 值的人类可读解读"""
        if kappa_value < 0:
            return "Poor (worse than chance)"
        elif kappa_value < 0.21:
            return "Slight agreement"
        elif kappa_value < 0.41:
            return "Fair agreement"
        elif kappa_value < 0.61:
            return "Moderate agreement"
        elif kappa_value < 0.81:
            return "Substantial agreement"
        else:
            return "Almost perfect agreement"

    def find_disagreement_cases(self, rater1: list, rater2: list,
                                 threshold: int = 2,
                                 item_ids: list = None) -> pd.DataFrame:
        """
        找出两人打分差距 ≥ threshold 的条目，供人工复核。

        对应 PRD 场景：
        GPT-4 打分和真人老师差距 ≥ 2 分的题目，
        需要人工介入看看到底谁对，用来改进 prompt。
        """
        if item_ids is None:
            item_ids = list(range(1, len(rater1) + 1))

        rows = []
        for i, (r1, r2, item_id) in enumerate(zip(rater1, rater2, item_ids)):
            diff = abs(r1 - r2)
            if diff >= threshold:
                rows.append({
                    "item_id": item_id,
                    "index": i,
                    "rater1": r1,
                    "rater2": r2,
                    "diff": diff,
                })
        if len(rows) == 0:
            return pd.DataFrame()
        return pd.DataFrame(rows).sort_values("diff", ascending=False)

# ══════════════════════════════════════════════════════════════
#  3. 留存与转化分析引擎
# ══════════════════════════════════════════════════════════════

class RetentionAnalyzer:
    """
    留存与转化分析引擎。

    核心概念——队列（Cohort）：
    "1月1日注册的这100个人"就是一个队列。
    你追踪他们在 D1、D7、D30 分别还有多少人在活跃。
    """

    def __init__(self, events: pd.DataFrame):
        """
        events 需要包含: user_id, timestamp, event_type
        必须有 'signup' 类型的事件来标记用户首次注册时间。
        """
        self.events = events.copy()
        self.events["date"] = pd.to_datetime(self.events["timestamp"]).dt.date

        # 提取每个用户的注册日期
        signups = self.events[self.events["event_type"] == "signup"]
        self.user_cohorts = signups.groupby("user_id")["date"].min().to_dict()

    def day_n_retention(self, cohort_date, day_n: int) -> float:
        """
        指定队列在 Day N 的留存率。

        例：cohort_date="2024-10-01", day_n=7
        找出 10/1 注册的所有用户，看他们 10/8 那天有没有活跃。
        """
        cohort_date = pd.Timestamp(cohort_date).date()
        target_date = cohort_date + pd.Timedelta(days=day_n)

        # Day N 当天有事件且 event_type 不是 signup 的用户
        active_on_day = self.events[
            (self.events["date"] == target_date) &
            (self.events["event_type"] != "signup")
        ]["user_id"].unique()

        # 这个队列的用户（在 cohort_date 注册的）
        cohort_users = [
            uid for uid, signup_date in self.user_cohorts.items()
            if signup_date == cohort_date
        ]

        if len(cohort_users) == 0:
            return 0.0

        retained = len(set(cohort_users) & set(active_on_day))
        return round(retained / len(cohort_users), 4)

    def retention_curve(self, cohort_date, max_days: int = 30) -> pd.Series:
        """
        一条完整的留存曲线：Day 1 到 Day 30 每天的留存率。
        """
        points = []
        for day in range(1, max_days + 1):
            rate = self.day_n_retention(cohort_date, day)
            points.append(rate)
        return pd.Series(points, index=range(1, max_days + 1), name=f"cohort_{cohort_date}")

    def compare_cohorts(self, cohort_a, cohort_b, max_days: int = 30) -> dict:
        """
        比较两个队列的留存。

        返回两个队列各自的留存曲线 + 统计检验结果。
        用 Mann-Whitney U 检验来判断两个队列的留存分布
        是否有显著差异。
        """
        curve_a = self.retention_curve(cohort_a, max_days)
        curve_b = self.retention_curve(cohort_b, max_days)

        stat, p_value = mannwhitneyu(curve_a.values, curve_b.values,
                                      alternative="two-sided")

        return {
            "cohort_a": str(cohort_a),
            "cohort_b": str(cohort_b),
            "curve_a": curve_a,
            "curve_b": curve_b,
            "mean_a": round(curve_a.mean(), 4),
            "mean_b": round(curve_b.mean(), 4),
            "u_statistic": round(stat, 2),
            "p_value": round(p_value, 4),
            "significant": p_value < 0.05,
        }

    def conversion_funnel(self, steps: list) -> pd.DataFrame:
        """
        转化漏斗分析。

        steps = [
            ("visited_pricing", "访问定价页"),
            ("started_trial", "开始试用"),
            ("added_payment", "添加支付方式"),
            ("completed_purchase", "完成购买"),
        ]

        每步返回：进入人数、转化人数、转化率、流失率。
        """
        results = []
        prev_users = None

        for i, (event_type, label) in enumerate(steps):
            step_users = set(
                self.events[self.events["event_type"] == event_type]["user_id"].unique()
            )

            entered = len(step_users) if prev_users is None else len(prev_users)
            converted = len(step_users)

            rate = round(converted / entered, 4) if entered > 0 else 0.0
            if i > 0:
                drop_rate = round((entered - converted) / entered, 4) if entered > 0 else 0.0
            else:
                drop_rate = 0.0

            results.append({
                "step": i + 1,
                "label": label,
                "event_type": event_type,
                "entered": entered,
                "converted": converted,
                "conversion_rate": rate,
                "drop_rate": drop_rate,
            })

            prev_users = step_users

        return pd.DataFrame(results)

# ══════════════════════════════════════════════════════════════
#  4. 李克特量表分析引擎
# ══════════════════════════════════════════════════════════════

class LikertAnalyzer:
    """
    李克特量表分析引擎。

    李克特量表就是 1-5 分的满意度调查题。
    这个引擎分析：分数分布、内部一致性、组间差异。
    """

    def descriptive_stats(self, responses: list) -> dict:
        """
        单个题目的完整描述性统计。

        返回：样本量、均值、中位数、众数、标准差、
              最小/最大值、四分位数（Q1/Q3）、偏度、峰度
        """
        arr = np.array(responses)
        n = len(arr)

        if n == 0:
            return {}

        mean = np.mean(arr)
        median = np.median(arr)
        std = np.std(arr, ddof=1)  # 样本标准差（除以 n-1）

        # 众数
        values, counts = np.unique(arr, return_counts=True)
        mode = int(values[np.argmax(counts)])

        q1 = np.percentile(arr, 25)
        q3 = np.percentile(arr, 75)

        # 偏度（skewness）：>0 右偏，<0 左偏，≈0 对称
        skew = np.sum(((arr - mean) / std) ** 3) * n / ((n - 1) * (n - 2)) if n > 2 and std > 0 else 0

        # 峰度（kurtosis）：> 3 尖峰，< 3 扁平
        kurt = (np.sum(((arr - mean) / std) ** 4) * n * (n + 1) /
                ((n - 1) * (n - 2) * (n - 3)) -
                (3 * (n - 1) ** 2) / ((n - 2) * (n - 3))) if n > 3 and std > 0 else 0

        return {
            "n": n,
            "mean": round(mean, 2),
            "median": round(median, 2),
            "mode": mode,
            "std": round(std, 2),
            "min": int(arr.min()),
            "max": int(arr.max()),
            "q1": round(q1, 2),
            "q3": round(q3, 2),
            "iqr": round(q3 - q1, 2),
            "skewness": round(skew, 3),
            "kurtosis": round(kurt, 3),
        }

    def distribution(self, responses: list) -> pd.Series:
        """
        各分值（1-5）的频数和百分比。
        """
        dist = pd.Series(responses).value_counts().sort_index()
        dist_pct = (dist / len(responses) * 100).round(1)
        result = pd.DataFrame({"count": dist, "percentage": dist_pct})
        # 确保 1~5 都在
        for score in range(1, 6):
            if score not in result.index:
                result.loc[score] = [0, 0.0]
        return result.sort_index()

    def cronbachs_alpha(self, items: np.ndarray) -> float:
        """
        手写 Cronbach's α（禁止用库）。

        items: 二维数组，形状 = (人数 × 题目数)
        每行是一个人对所有题目的打分，每列是一道题。

        公式：
        α = (k / (k-1)) × (1 - Σ(var_i) / var_total)

        其中 k = 题目数
              var_i = 第 i 题的方差（人与人之间的差异）
              var_total = 每个人的总分（所有题目加起来）的方差

        直观理解：
        - 如果每道题的方差都很大（每个人每道题打分差异大）
          但总分的方差很小（每个人的总分差不多）
          → 题目之间在互相抵消 → α 低 → 不一致

        - 如果每道题的方差和总分的方差比例合理
          → 说明所有题目在测同一个方向 → α 高 → 一致
        """
        k = items.shape[1]  # 题目数
        if k <= 1:
            return 1.0

        # 每道题的方差
        item_variances = np.var(items, axis=0, ddof=1)

        # 每个人的总分（行求和）
        total_scores = np.sum(items, axis=1)
        total_variance = np.var(total_scores, ddof=1)

        if total_variance == 0:
            return 1.0

        alpha = (k / (k - 1)) * (1 - np.sum(item_variances) / total_variance)
        return round(alpha, 4)

    def cronbachs_alpha_interpretation(self, alpha: float) -> str:
        """α 值解读"""
        if alpha >= 0.9:
            return "Excellent"
        elif alpha >= 0.8:
            return "Good"
        elif alpha >= 0.7:
            return "Acceptable"
        elif alpha >= 0.6:
            return "Questionable"
        elif alpha >= 0.5:
            return "Poor"
        else:
            return "Unacceptable"

    def compare_groups(self, group_a: list, group_b: list) -> dict:
        """
        两组李克特评分的 Mann-Whitney U 检验对比。

        例：比较付费用户和免费用户对某道题的满意度评分。
        Mann-Whitney U 是非参数检验，不假设数据正态分布，
        适合李克特量表（数据是离散的 1-5 分，不可能是正态的）。
        """
        stat, p_value = mannwhitneyu(group_a, group_b, alternative="two-sided")
        return {
            "mean_a": round(np.mean(group_a), 2),
            "mean_b": round(np.mean(group_b), 2),
            "median_a": round(np.median(group_a), 2),
            "median_b": round(np.median(group_b), 2),
            "n_a": len(group_a),
            "n_b": len(group_b),
            "u_statistic": round(stat, 2),
            "p_value": round(p_value, 4),
            "significant": p_value < 0.05,
        }

# ============================================================
#  主程序
# ============================================================
if __name__ == "__main__":
    import os
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # ══════════════════════════════════════════════════════════
    #  Part A: NPS
    # ══════════════════════════════════════════════════════════
    print("=" * 60)
    print("PART A: NPS Analysis")
    print("=" * 60)

    # 造一批 NPS 数据：模拟 500 个用户的打分
    np.random.seed(42)
    nps_scores = []
    for _ in range(500):
        # 模拟真实分布：promoters ≈ 35%, passives ≈ 40%, detractors ≈ 25%
        r = np.random.random()
        if r < 0.35:
            nps_scores.append(np.random.choice([9, 10]))
        elif r < 0.75:
            nps_scores.append(np.random.choice([7, 8]))
        else:
            nps_scores.append(np.random.randint(0, 7))

    nps_engine = NPSEngine()

    nps_val = nps_engine.compute_nps(nps_scores)
    dist = nps_engine.compute_distribution(nps_scores)
    ci = nps_engine.nps_confidence_interval(nps_scores)

    print(f"\nNPS Score: {nps_val}")
    print(f"95% CI: [{ci[0]}, {ci[1]}]")
    print(f"\nDistribution:")
    print(f"  Promoters:  {dist['promoters']} ({dist['promoter_pct']}%)")
    print(f"  Passives:   {dist['passives']} ({dist['passive_pct']}%)")
    print(f"  Detractors: {dist['detractors']} ({dist['detractor_pct']}%)")

    # 验收: NPS 下滑检测
    # 造 8 周数据：前 4 周稳定，第 5-7 周连续下滑
    np.random.seed(123)
    weekly_data = []
    base_scores = [9, 10, 8, 7, 6]  # 高分段为主
    for week in range(8):
        if week < 4:
            # 前 4 周：NPS ≈ 20~30
            scores = list(np.random.choice(base_scores, size=100))
        elif week == 4:
            # 第 5 周：下滑
            scores = list(np.random.choice([7, 8, 6, 5, 4], size=100))
        elif week == 5:
            # 第 6 周：再下滑
            scores = list(np.random.choice([5, 4, 3, 2], size=100))
        elif week == 6:
            # 第 7 周：再下滑
            scores = list(np.random.choice([3, 2, 1, 0], size=100))
        else:
            # 第 8 周：回升
            scores = list(np.random.choice(base_scores, size=100))
        weekly_data.append(scores)

    weekly_nps = nps_engine.nps_trend(weekly_data)
    print(f"\nWeekly NPS trend:")
    for i, val in enumerate(weekly_nps):
        print(f"  Week {i+1}: {val}")

    alerts = nps_engine.detect_nps_drop(weekly_nps.tolist(), threshold=10.0, consecutive_weeks=2)
    print(f"\nNPS Drop Alerts (consecutive 2 weeks, drop > 10):")
    if alerts:
        for a in alerts:
            print(f"  Alert at Week {a+1}!")
    else:
        print("  No alerts triggered")

    # ══════════════════════════════════════════════════════════
    #  Part B: Cohen's Kappa
    # ══════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("PART B: Inter-Rater Reliability")
    print("=" * 60)

    irr = InterRaterReliability()

    # 模拟 GPT-4 和真人老师对 200 道题的评分（1-5 分）
    np.random.seed(99)
    rater_teacher = []
    rater_gpt = []
    for _ in range(200):
        # 真人老师的"真实"打分
        true_score = np.random.choice([1, 2, 3, 4, 5], p=[0.05, 0.10, 0.30, 0.35, 0.20])
        rater_teacher.append(true_score)

        # GPT-4：80% 概率和真人一致，20% 概率偏移 ±1
        if np.random.random() < 0.80:
            rater_gpt.append(true_score)
        else:
            offset = np.random.choice([-1, 1])
            gpt_score = max(1, min(5, true_score + offset))
            rater_gpt.append(gpt_score)

    kappa = irr.cohens_kappa(rater_teacher, rater_gpt)
    interpretation = irr.kappa_interpretation(kappa)

    # 看一致率 vs Kappa
    raw_agreement = sum(1 for a, b in zip(rater_teacher, rater_gpt) if a == b) / 200

    print(f"\nCohen's Kappa (200 items, 5 categories):")
    print(f"  κ = {kappa}")
    print(f"  Interpretation: {interpretation}")
    print(f"  Raw agreement: {raw_agreement:.1%}")
    print(f"  ('Raw agreement' is always higher — Kappa removes chance)")

    # 验收：完全一致 → κ ≈ 1.0
    perfect = irr.cohens_kappa([1, 2, 3, 1, 2, 3], [1, 2, 3, 1, 2, 3])
    print(f"\n[Check] Perfect agreement κ: {perfect} (expect 1.0)")

    # 验收：随机 → κ ≈ 0
    np.random.seed(7)
    random_a = list(np.random.randint(1, 6, 500))
    random_b = list(np.random.randint(1, 6, 500))
    random_kappa = irr.cohens_kappa(random_a, random_b)
    print(f"[Check] Random agreement κ: {random_kappa} (expect ~0)")

    # 找出分歧案例
    items = [f"Q{i:03d}" for i in range(1, 201)]
    disagreements = irr.find_disagreement_cases(
        rater_teacher, rater_gpt, threshold=2, item_ids=items
    )
    print(f"\nDisagreement cases (diff ≥ 2): {len(disagreements)} out of 200")
    if len(disagreements) > 0:
        print(disagreements.head(5).to_string(index=False))

    # ══════════════════════════════════════════════════════════
    #  Part C: 留存分析 & 转化漏斗
    # ══════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("PART C: Retention & Conversion")
    print("=" * 60)

    # 用之前生成的 events.csv
    try:
        import os
        df = pd.read_csv("events.csv")
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        print(f"\nLoaded {len(df):,} events from events.csv")

        ra = RetentionAnalyzer(df)

        # 找两个有足够用户的队列日期
        signup_dates = (
            df[df["event_type"] == "signup"]
            .assign(date=lambda x: pd.to_datetime(x["timestamp"]).dt.date)
            .groupby("date")
            .size()
            .sort_values(ascending=False)
        )

        print(f"Top 5 signup dates:")
        for d, cnt in signup_dates.head(5).items():
            print(f"  {d}: {cnt} users")

        top_dates = signup_dates.head(3).index.tolist()
        if len(top_dates) >= 2:
            d_a, d_b = str(top_dates[0]), str(top_dates[1])

            # D1/D7/D14/D30 留存
            print(f"\nRetention for cohort {d_a}:")
            for day_n in [1, 7, 14, 30]:
                rate = ra.day_n_retention(d_a, day_n)
                print(f"  Day {day_n:2d}: {rate:.1%}")

            # 留存曲线（前 14 天）
            curve = ra.retention_curve(d_a, max_days=14)
            print(f"\nRetention curve (14 days): {d_a}")
            for day, rate in curve.items():
                print(f"  Day {day:2d}: {rate:.1%}")

            # 对比两个队列
            if d_b:
                compare = ra.compare_cohorts(d_a, d_b, max_days=14)
                print(f"\nCohort comparison: {d_a} vs {d_b}")
                print(f"  Mean retention A: {compare['mean_a']:.1%}")
                print(f"  Mean retention B: {compare['mean_b']:.1%}")
                print(f"  p-value: {compare['p_value']:.4f}")
                print(f"  Significant: {compare['significant']}")

        # 转化漏斗
        funnel = ra.conversion_funnel([
            ("signup", "注册"),
            ("login", "首次登录"),
            ("feature_use", "使用功能"),
            ("payment", "完成支付"),
        ])
        print(f"\nConversion Funnel:")
        print(funnel.to_string(index=False))

    except FileNotFoundError:
        print("\n⚠ events.csv not found, skipping retention analysis")

    # ══════════════════════════════════════════════════════════
    #  Part D: 李克特量表 & Cronbach's α
    # ══════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("PART D: Likert Scale & Cronbach's Alpha")
    print("=" * 60)

    likert = LikertAnalyzer()

    # 模拟一份 5 道题的满意度问卷，200 个受访者
    np.random.seed(2024)
    n_respondents = 200
    n_items = 5

    # 造"好"问卷：所有题目确实在测同一个东西（用户满意度）
    # 每个受访者有一个"真实满意度"潜变量
    true_satisfaction = np.random.normal(3.5, 0.8, n_respondents)
    good_survey = np.zeros((n_respondents, n_items))
    for i in range(n_respondents):
        for j in range(n_items):
            score = true_satisfaction[i] + np.random.normal(0, 0.4)
            good_survey[i, j] = max(1, min(5, round(score)))

    # 造"差"问卷：有一道题和其他完全不相关（比如乱入了一道"你今天开心吗"）
    bad_survey = good_survey.copy()
    bad_survey[:, 2] = np.random.randint(1, 6, n_respondents)

    alpha_good = likert.cronbachs_alpha(good_survey)
    alpha_bad = likert.cronbachs_alpha(bad_survey)

    print(f"\nCronbach's α:")
    print(f"  Good survey (all items consistent):   α = {alpha_good} → {likert.cronbachs_alpha_interpretation(alpha_good)}")
    print(f"  Bad survey (one item random):          α = {alpha_bad} → {likert.cronbachs_alpha_interpretation(alpha_bad)}")

    # 验收 5: 完全一致 → α ≈ 1
    perfect_items = np.ones((50, 5)) * 4  # 50 人全部给 4 分
    alpha_perfect = likert.cronbachs_alpha(perfect_items)
    print(f"\n[Check] Perfect consistency α: {alpha_perfect} (expect 1.0)")

    # 验收 5: 随机 → α ≈ 0
    random_items = np.random.randint(1, 6, (200, 5))
    alpha_random = likert.cronbachs_alpha(random_items)
    print(f"[Check] Random answers α: {alpha_random} (expect ~0)")

    # 单题描述性统计
    q1_scores = good_survey[:, 0].astype(int).tolist()
    stats = likert.descriptive_stats(q1_scores)
    print(f"\nQ1 Descriptive Statistics:")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    # 分布
    dist_df = likert.distribution(q1_scores)
    print(f"\nQ1 Score Distribution:")
    print(dist_df.to_string())

    # 组间对比：模拟付费 vs 免费
    np.random.seed(8)
    paid_scores = list(np.random.choice([3, 4, 5], size=100, p=[0.2, 0.4, 0.4]))
    free_scores = list(np.random.choice([1, 2, 3, 4, 5], size=100))
    comparison = likert.compare_groups(paid_scores, free_scores)
    print(f"\nPaid vs Free satisfaction comparison:")
    print(f"  Paid:  mean={comparison['mean_a']}, median={comparison['median_a']}, n={comparison['n_a']}")
    print(f"  Free:  mean={comparison['mean_b']}, median={comparison['median_b']}, n={comparison['n_b']}")
    print(f"  p-value: {comparison['p_value']:.4f} ({'Significant' if comparison['significant'] else 'Not significant'})")

    # ══════════════════════════════════════════════════════════
    #  图表
    # ══════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("Generating plots...")
    print("=" * 60)

    # NPS 趋势图
    fig1, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(range(1, 9), weekly_nps.values, "bo-", markersize=8, linewidth=2)
    ax1.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax1.axhline(y=40, color="green", linestyle="--", alpha=0.3, label="Excellent (>40)")
    for a in alerts:
        ax1.axvline(x=a + 1, color="red", linestyle="--", alpha=0.5, linewidth=2)
        ax1.annotate("ALERT", xy=(a + 1, weekly_nps.values[a]),
                     xytext=(a + 1, weekly_nps.values[a] - 15),
                     color="red", fontweight="bold", ha="center",
                     arrowprops=dict(arrowstyle="->", color="red"))
    ax1.set_xlabel("Week")
    ax1.set_ylabel("NPS")
    ax1.set_title("Weekly NPS Trend with Drop Detection")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{base_dir}\\nps_trend.png", dpi=150, bbox_inches="tight")
    print(f"chart saved: {base_dir}\\nps_trend.png")
    plt.show()

    # Cronbach's α 对比图
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    alphas = [alpha_good, alpha_bad, alpha_perfect, alpha_random]
    labels = ["Good Survey", "Bad Survey\n(1 random item)", "Perfect\n(all same)", "Random"]
    colors = ["#2ECC71", "#E74C3C", "#3498DB", "#95A5A6"]
    bars = ax2.bar(labels, alphas, color=colors, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, alphas):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                 f"{val:.3f}", ha="center", fontweight="bold", fontsize=11)
    ax2.axhline(y=0.7, color="orange", linestyle="--", linewidth=1.5, label="Acceptable threshold (0.7)")
    ax2.set_ylabel("Cronbach's α")
    ax2.set_title("Cronbach's Alpha: Internal Consistency Comparison")
    ax2.set_ylim(0, 1.15)
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(f"{base_dir}\\cronbach_alpha.png", dpi=150, bbox_inches="tight")
    print(f"chart saved: {base_dir}\\cronbach_alpha.png")
    plt.show()

    # 李克特分布图
    fig3, ax3 = plt.subplots(figsize=(8, 5))
    score_counts = pd.Series(q1_scores).value_counts().sort_index()
    ax3.bar(score_counts.index, score_counts.values, color="#3498DB", edgecolor="white", linewidth=1.5)
    ax3.set_xlabel("Score")
    ax3.set_ylabel("Count")
    ax3.set_title("Likert Scale Distribution (Q1)")
    ax3.set_xticks([1, 2, 3, 4, 5])
    ax3.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(f"{base_dir}\\likert_distribution.png", dpi=150, bbox_inches="tight")
    print(f"chart saved: {base_dir}\\likert_distribution.png")
    plt.show()

    print("\n" + "=" * 60)
    print("Module 5 complete")
    print("=" * 60)