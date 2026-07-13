# -*- coding: utf-8 -*-
"""
模块 2：A/B 实验引擎
包含：样本量计算 / Welch's t-test / 卡方检验 / Cohen's d / Bootstrap 置信区间 / Bonferroni 校正
"""
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

class ABExperimentEngine:
    """A/B 实验全流程引擎"""

    def __init__(self, rng_seed: int = 42):
        self.rng = np.random.default_rng(rng_seed)

    # ============================================================
    #  1. 样本量计算（实验前）
    # ============================================================

    def sample_size_proportion(
        self,
        baseline_rate: float,
        mde: float,
        alpha: float = 0.05,
        power: float = 0.80
    ) -> dict:
        """
        比例型指标的样本量计算（如转化率、留存率）

        参数：
          baseline_rate: 对照组当前的转化率（如 free→starter = 10% = 0.10）
          mde: 最小可检测效应（Minimum Detectable Effect），你想检测多大的提升
               如 2% → mde=0.02（注意：是绝对值，不是相对值）
          alpha: 显著性水平，默认 0.05
          power: 统计功效，默认 0.80

        公式：
          n_per_group = (Z_alpha + Z_beta)^2 × (p1(1-p1) + p2(1-p2)) / (p2 - p1)^2

        直觉：
          - 效应越小 → 分母越小 → 需要更多样本
          - 功效越高 → Z_beta 越大 → 需要更多样本
          - 如果你的转化率只有 1%，想检测 0.1% 的提升 → 需要几万人
        """
        p1 = baseline_rate
        p2 = baseline_rate + mde

        z_alpha = scipy_stats.norm.ppf(1 - alpha / 2)  # 双尾检验
        z_beta = scipy_stats.norm.ppf(power)

        numerator = (z_alpha + z_beta) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2))
        denominator = (p2 - p1) ** 2

        if denominator == 0:
            return {"error": "MDE 为 0，无差异则无需检验"}

        n_per_group = int(np.ceil(numerator / denominator))

        return {
            "baseline_rate": p1,
            "target_rate": p2,
            "mde_absolute": mde,
            "mde_relative": round(mde / p1 * 100, 1),
            "alpha": alpha,
            "power": power,
            "n_per_group": n_per_group,
            "total_needed": n_per_group * 2,
            "interpretation": (
                f"每组需要 {n_per_group} 个用户，"
                f"总共 {n_per_group * 2} 个用户。\n"
                f"这意味着在 α={alpha}、功效={power*100}% 的条件下，\n"
                f"如果实验组转化率确实从 {p1:.1%} 提升到 {p2:.1%}，\n"
                f"你有 {power*100}% 的概率检测到这个差异。"
            )
        }

    def sample_size_continuous(
        self,
        baseline_mean: float,
        baseline_std: float,
        mde: float,
        alpha: float = 0.05,
        power: float = 0.80
    ) -> dict:
        """
        连续型指标的样本量计算（如 DAU、登录次数）

        公式：
          n_per_group = 2 × (Z_alpha + Z_beta)^2 × σ^2 / MDE^2

        直觉：
          - 方差 σ² 越大（数据越不稳定）→ 需要更多样本来压制噪声
          - MDE 越小 → 分母越小 → 需要更多样本
        """
        z_alpha = scipy_stats.norm.ppf(1 - alpha / 2)
        z_beta = scipy_stats.norm.ppf(power)

        numerator = 2 * (z_alpha + z_beta) ** 2 * baseline_std ** 2
        denominator = mde ** 2

        if denominator == 0:
            return {"error": "MDE 为 0"}

        n_per_group = int(np.ceil(numerator / denominator))

        return {
            "baseline_mean": baseline_mean,
            "baseline_std": baseline_std,
            "mde": mde,
            "alpha": alpha,
            "power": power,
            "n_per_group": n_per_group,
            "total_needed": n_per_group * 2,
        }

    # ============================================================
    #  2. Welch's t-test（连续型指标）
    # ============================================================

    def welch_ttest(self, control: np.ndarray, treatment: np.ndarray, alpha: float = 0.05) -> dict:
        """
        Welch's t-test（不假设两组方差相等）

        参数：
          control: 对照组数据（如：对照组每个用户的 DAU）
          treatment: 实验组数据

        原理：
          1. 假设两组均值相等（H0）
          2. 算 t = (mean_diff) / sqrt(var_c/n_c + var_t/n_t)
          3. 算自由度（Welch-Satterthwaite 公式）
          4. 用 t 分布算 p 值
          5. p < 0.05 → 拒绝 H0 → 差异显著

        自由度公式（Welch-Satterthwaite）：
          df = (s1²/n1 + s2²/n2)² /
               [ (s1²/n1)²/(n1-1) + (s2²/n2)²/(n2-1) ]

        为什么不用普通 t-test：
          - 普通 t-test 假设两组方差相等，不稳健
          - Welch 版各自算各自的方差，更安全
        """
        n1, n2 = len(control), len(treatment)
        mean1, mean2 = np.mean(control), np.mean(treatment)
        var1, var2 = np.var(control, ddof=1), np.var(treatment, ddof=1)

        # t 统计量
        se = np.sqrt(var1 / n1 + var2 / n2)
        if se == 0:
            return {"error": "标准误为 0，两组数据完全相同或方差为 0"}

        t_stat = (mean2 - mean1) / se

        # Welch-Satterthwaite 自由度
        num = (var1 / n1 + var2 / n2) ** 2
        denom = (var1 / n1) ** 2 / (n1 - 1) + (var2 / n2) ** 2 / (n2 - 1)
        df = num / denom

        # 双尾 p 值
        p_value = 2 * scipy_stats.t.sf(abs(t_stat), df)

        significant = p_value < alpha

        return {
            "test_type": "Welch's t-test (two-sided)",
            "control_n": n1,
            "treatment_n": n2,
            "control_mean": round(mean1, 4),
            "treatment_mean": round(mean2, 4),
            "mean_diff": round(mean2 - mean1, 4),
            "t_statistic": round(t_stat, 4),
            "degrees_of_freedom": round(df, 2),
            "p_value": round(p_value, 6),
            "alpha": alpha,
            "significant": significant,
            "interpretation": (
                f"p = {p_value:.6f} {'<' if significant else '>'} α = {alpha}，"
                f"差异{'显著' if significant else '不显著'}。\n"
                f"对照组均值 = {mean1:.4f}，实验组均值 = {mean2:.4f}，"
                f"差异 = {mean2 - mean1:.4f}"
            )
        }

    # ============================================================
    #  3. 卡方检验（比例型指标）
    # ============================================================

    def chi_square_test(
        self,
        control_converted: int,
        control_total: int,
        treatment_converted: int,
        treatment_total: int,
        alpha: float = 0.05
    ) -> dict:
        """
        卡方独立性检验（2×2 列联表）

        参数：
          control_converted: 对照组转化人数
          control_total: 对照组总人数
          treatment_converted: 实验组转化人数
          treatment_total: 实验组总人数

        原理：
          1. 列一个 2×2 表：
                   转化    未转化
             对照组  a       b
             实验组  c       d
          2. 算期望值（假设没有差异的话每格应该多少）
             期望 = 行合计 × 列合计 / 总计
          3. χ² = Σ (观察值 - 期望值)² / 期望值
          4. 用卡方分布（自由度=1）算 p 值

        直觉：
          - χ² 越大 → 观察值和期望值差距越大 → 越不像"没差异"
          - p < 0.05 → 两组的转化率有显著差异
        """
        a = control_converted
        b = control_total - control_converted
        c = treatment_converted
        d = treatment_total - treatment_converted

        # 构造观测矩阵
        observed = np.array([[a, b], [c, d]])

        # 手写卡方统计量
        row_totals = observed.sum(axis=1)
        col_totals = observed.sum(axis=0)
        total = observed.sum()

        expected = np.outer(row_totals, col_totals) / total
        chi2 = np.sum((observed - expected) ** 2 / expected)

        # 自由度 = (行数-1) × (列数-1) = 1
        p_value = scipy_stats.chi2.sf(chi2, 1)

        control_rate = a / control_total
        treatment_rate = c / treatment_total
        significant = p_value < alpha

        # 用 scipy 验证
        chi2_scipy, p_scipy, _, _ = scipy_stats.chi2_contingency(observed, correction=False)
        match = abs(chi2 - chi2_scipy) < 0.01 and abs(p_value - p_scipy) < 0.01

        return {
            "test_type": "Chi-Square Test (2×2)",
            "control_rate": round(control_rate, 4),
            "treatment_rate": round(treatment_rate, 4),
            "rate_diff": round(treatment_rate - control_rate, 4),
            "chi2_statistic": round(chi2, 4),
            "p_value": round(p_value, 6),
            "alpha": alpha,
            "significant": significant,
            "scipy_match": match,
            "interpretation": (
                f"χ² = {chi2:.4f}, p = {p_value:.6f}，"
                f"手写与 scipy 结果{'一致' if match else '不一致'}。\n"
                f"对照组转化率 = {control_rate:.2%}，"
                f"实验组转化率 = {treatment_rate:.2%}，"
                f"差异{'显著' if significant else '不显著'}。"
            )
        }

    # ============================================================
    #  4. 效应量（Cohen's d）
    # ============================================================

    def cohens_d(self, control: np.ndarray, treatment: np.ndarray) -> dict:
        """
        Cohen's d 效应量

        公式：
          d = (mean1 - mean2) / s_pooled

          其中 s_pooled = sqrt(( (n1-1)×s1² + (n2-1)×s2² ) / (n1+n2-2))

        解释：
          d ≈ 0.2 → 小效果
          d ≈ 0.5 → 中等效果
          d ≥ 0.8 → 大效果

        为什么需要效应量：
          p 值只告诉你"是不是碰运气"，不告诉你"差异有多大"。
          两组各 100 万人，差异 0.001 → p < 0.001（显著！）
          但 0.001 有意义吗？d 会诚实地说 d = 0.01 → 几乎不存在。
        """
        n1, n2 = len(control), len(treatment)
        s1, s2 = np.std(control, ddof=1), np.std(treatment, ddof=1)

        # 合并标准差
        s_pooled = np.sqrt(((n1 - 1) * s1 ** 2 + (n2 - 1) * s2 ** 2) / (n1 + n2 - 2))

        if s_pooled == 0:
            return {"error": "合并标准差为 0，无法计算效应量"}

        d = (np.mean(treatment) - np.mean(control)) / s_pooled
        abs_d = abs(d)

        if abs_d < 0.2:
            magnitude = "可忽略 (negligible)"
        elif abs_d < 0.5:
            magnitude = "小 (small)"
        elif abs_d < 0.8:
            magnitude = "中等 (medium)"
        else:
            magnitude = "大 (large)"

        return {
            "cohens_d": round(d, 4),
            "absolute_d": round(abs_d, 4),
            "magnitude": magnitude,
            "pooled_std": round(s_pooled, 4),
            "control_mean": round(np.mean(control), 4),
            "treatment_mean": round(np.mean(treatment), 4),
        }

    # ============================================================
    #  5. Bootstrap 置信区间
    # ============================================================

    def bootstrap_ci(
        self,
        control: np.ndarray,
        treatment: np.ndarray,
        n_bootstrap: int = 10000,
        ci_level: float = 0.95
    ) -> dict:
        """
        Bootstrap 置信区间

        原理：
          1. 假设你的数据代表了真实分布的"代理"
          2. 从数据中有放回地重抽 n 次（每组的 size 不变）
          3. 每次算一次均值差
          4. 重复 10000 次，得到 10000 个均值差
          5. 排序，取第 2.5% 和 97.5% 位置 → 95% CI

        为什么不用正态分布假设：
          不假设数据来自正态分布 → 更通用、更稳健
        """
        n1, n2 = len(control), len(treatment)
        diffs = np.zeros(n_bootstrap)

        for i in range(n_bootstrap):
            sample_c = self.rng.choice(control, size=n1, replace=True)
            sample_t = self.rng.choice(treatment, size=n2, replace=True)
            diffs[i] = np.mean(sample_t) - np.mean(sample_c)

        alpha = 1 - ci_level
        lower = np.percentile(diffs, alpha / 2 * 100)
        upper = np.percentile(diffs, (1 - alpha / 2) * 100)
        significant = lower > 0 or upper < 0  # 区间不跨零 = 显著

        return {
            "ci_level": ci_level,
            "ci_lower": round(lower, 6),
            "ci_upper": round(upper, 6),
            "bootstrap_mean_diff": round(np.mean(diffs), 6),
            "significant": significant,
            "n_bootstrap": n_bootstrap,
            "interpretation": (
                f"{ci_level*100:.0f}% 置信区间 = [{lower:.4f}, {upper:.4f}]\n"
                f"区间{'不跨零' if significant else '跨零'} → 差异{'显著' if significant else '不显著'}"
            )
        }

    # ============================================================
    #  6. Bonferroni 多重比较校正
    # ============================================================

    def bonferroni_correct(self, p_values: list, metric_names: list = None) -> pd.DataFrame:
        """
        Bonferroni 多重比较校正

        原理：
          如果你同时测 20 个指标，每个都是 α=0.05，即使全都没效果，
          假阳性概率 = 1 - 0.95^20 ≈ 64%！

          Bonferroni 做法：
            α_adjusted = 0.05 / k
          只有 p < α_adjusted 才算显著。

        代价：
          非常保守 → 可能漏掉真效果（假阴性）→ 适合"宁可保守也不要误判"的场景
        """
        k = len(p_values)
        alpha_adj = 0.05 / k

        if metric_names is None:
            metric_names = [f"指标 {i+1}" for i in range(k)]

        rows = []
        for name, p in zip(metric_names, p_values):
            sig = p < alpha_adj
            rows.append({
                "metric": name,
                "p_value": round(p, 6),
                "bonferroni_threshold": round(alpha_adj, 6),
                "significant": sig
            })

        return pd.DataFrame(rows)

    # ============================================================
    #  7. 完整实验报告生成
    # ============================================================

    def full_report(
        self,
        control: np.ndarray,
        treatment: np.ndarray,
        metric_name: str = "指标",
        alpha: float = 0.05
    ) -> dict:
        """
        一键生成完整实验报告：t-test + 效应量 + Bootstrap CI + 结论
        """
        t_result = self.welch_ttest(control, treatment, alpha)
        d_result = self.cohens_d(control, treatment)
        ci_result = self.bootstrap_ci(control, treatment)

        return {
            "metric": metric_name,
            "sample_sizes": f"对照组={len(control)}, 实验组={len(treatment)}",
            "ttest": t_result,
            "effect_size": d_result,
            "bootstrap_ci": ci_result,
            "conclusion": (
                f"【{metric_name}】\n"
                f"  对照组均值: {t_result['control_mean']:.4f}\n"
                f"  实验组均值: {t_result['treatment_mean']:.4f}\n"
                f"  p 值: {t_result['p_value']:.6f}\n"
                f"  Cohen's d: {d_result['cohens_d']:.4f} ({d_result['magnitude']})\n"
                f"  Bootstrap 95% CI: [{ci_result['ci_lower']:.4f}, {ci_result['ci_upper']:.4f}]\n"
                f"  → 差异{'显著' if t_result['significant'] else '不显著'}"
            )
        }

# ============================================================
#  8. 模拟实验数据生成器
# ============================================================

def generate_experiment_data(engine: ABExperimentEngine, n_per_group: int = 1000, true_effect: float = 0.0) -> tuple:
    """
    生成模拟的 A/B 实验数据

    参数：
      n_per_group: 每组人数
      true_effect: 真实效应（实验组比对照组高多少）
        0.0 = 完全没效果（H0 为真）
        0.3 = 实验组有 0.3 个标准差的提升

    返回：(control_data, treatment_data)
    """
    # 对照组：均值 100，标准差 15（类似 IQ 分布）
    control = engine.rng.normal(100, 15, n_per_group)
    # 实验组：对照组 + 效应
    treatment = engine.rng.normal(100 + true_effect * 15, 15, n_per_group)
    return control, treatment

# ============================================================
#  主程序
# ============================================================
if __name__ == "__main__":
    engine = ABExperimentEngine(rng_seed=42)

    # ── 1. 样本量计算 ──
    print("=" * 60)
    print("1. 样本量计算")
    print("=" * 60)

    ss_prop = engine.sample_size_proportion(
        baseline_rate=0.10,  # 当前 free→starter 转化率 10%
        mde=0.02,            # 想检测 2% 的绝对提升
        alpha=0.05,
        power=0.80
    )
    for k, v in ss_prop.items():
        print(f"  {k}: {v}")

    print(f"\n  --- 连续型示例 ---")
    ss_cont = engine.sample_size_continuous(
        baseline_mean=100,
        baseline_std=15,
        mde=3.0,  # 想检测 3 个单位的均值提升
    )
    for k, v in ss_cont.items():
        print(f"  {k}: {v}")

    # ── 2. 生成实验数据 ──
    print("\n" + "=" * 60)
    print("2. 生成实验数据 + Welch's t-test")
    print("=" * 60)

    # 场景 A：实验组真实有效（提升 0.3 个标准差 = 4.5 个单位）
    c_good, t_good = generate_experiment_data(engine, n_per_group=500, true_effect=0.3)
    print("\n【场景 A：实验组有效（true_effect=0.3σ）】")
    result_good = engine.full_report(c_good, t_good, metric_name="DAU")
    print(result_good["conclusion"])

    # 场景 B：实验组完全没效果
    c_null, t_null = generate_experiment_data(engine, n_per_group=500, true_effect=0.0)
    print("\n【场景 B：实验组无效果（true_effect=0.0）】")
    result_null = engine.full_report(c_null, t_null, metric_name="DAU")
    print(result_null["conclusion"])

    # ── 3. 卡方检验（在 events.csv 上做真实实验） ──
    print("\n" + "=" * 60)
    print("3. 卡方检验（模拟按钮颜色实验）")
    print("=" * 60)

    # 模拟：对照组 800 人（蓝色按钮），60 人转化；实验组 800 人（橙色按钮），82 人转化
    chi_result = engine.chi_square_test(
        control_converted=60, control_total=800,
        treatment_converted=82, treatment_total=800,
    )
    for k, v in chi_result.items():
        print(f"  {k}: {v}")

    # ── 4. Bonferroni 演示 ──
    print("\n" + "=" * 60)
    print("4. Bonferroni 多重比较校正")
    print("=" * 60)

    # 模拟 8 个指标的 p 值（其中只有 1 个真的有效果）
    p_values = [0.03, 0.45, 0.12, 0.01, 0.60, 0.08, 0.22, 0.35]
    metric_names = [
        "DAU", "留存率", "转化率", "ARPU",
        "登录次数", "功能使用数", "客服工单量", "NPS"
    ]
    df_bonf = engine.bonferroni_correct(p_values, metric_names)
    print(df_bonf.to_string(index=False))
    print(f"\n未校正时：{sum(1 for p in p_values if p < 0.05)} 个指标显著")
    print(f"Bonferroni 校正后：{df_bonf['significant'].sum()} 个指标显著")

    print("\n" + "=" * 60)
    print("模块 2 全部完成 ✓")
    print("=" * 60)