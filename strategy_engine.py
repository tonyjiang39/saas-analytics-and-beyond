# -*- coding: utf-8 -*-
"""
模块 4：策略优化引擎
Thompson Sampling 多臂老虎机 + 贝叶斯概率追踪器
"""
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from scipy.stats import beta as beta_dist
from collections import deque

class ThompsonSamplingEngine:
    """
    Thompson Sampling 多臂老虎机策略引擎

    核心思想：
    - 每个 arm（渠道/策略）维护一个 Beta(α, β) 分布，代表对其转化率的"信念"
    - 每次决策时，从每个 arm 的分布中采样，选值最大的
    - 观测真实结果后，更新该 arm 的 α 或 β
    - 自动平衡探索与利用：不确定的 arm 分布宽 → 偶尔抽到高值 → 被尝试
    """

    def __init__(self, arms: list):
        """
        arms: 策略名称列表，如 ['LinkedIn', 'Google', 'Blog', 'Email']
        每个 arm 初始化为 Beta(1, 1) —— 完全平坦的先验
        """
        self.arms = list(arms)
        # 状态字典：{ 'arm_name': {'alpha': 1, 'beta': 1, 'successes': 0, 'failures': 0} }
        self.state = {}
        for arm in self.arms:
            self.state[arm] = {
                "alpha": 1,
                "beta": 1,
                "successes": 0,
                "failures": 0,
            }
        self.history = []  # 每轮的 (arm, reward)

    # ============================================================
    #  核心：选择 & 更新
    # ============================================================

    def select_arm(self) -> str:
        """
        从每个 arm 的 Beta(α, β) 后验中采样，返回采样值最大的 arm 名称。
        这就是 Thompson Sampling 的决策核心。
        """
        samples = {}
        for arm in self.arms:
            a = self.state[arm]["alpha"]
            b = self.state[arm]["beta"]
            samples[arm] = np.random.beta(a, b)
        best_arm = max(samples, key=samples.get)
        return best_arm

    def update(self, arm: str, reward: bool):
        """
        观测到一次结果后，更新该 arm 的 Beta 分布。
        reward=True  → 转化了（成功）→ α += 1
        reward=False → 没转化（失败）→ β += 1
        """
        if reward:
            self.state[arm]["alpha"] += 1
            self.state[arm]["successes"] += 1
        else:
            self.state[arm]["beta"] += 1
            self.state[arm]["failures"] += 1
        self.history.append((arm, reward))

    # ============================================================
    #  统计输出
    # ============================================================

    def get_posterior_stats(self) -> pd.DataFrame:
        """返回每个 arm 的后验均值、95% 可信区间、总尝试次数、观测转化率"""
        rows = []
        for arm in self.arms:
            s = self.state[arm]
            a, b = s["alpha"], s["beta"]
            total = s["successes"] + s["failures"]
            mean = a / (a + b)
            ci_low = beta_dist.ppf(0.025, a, b)
            ci_high = beta_dist.ppf(0.975, a, b)
            obs_rate = s["successes"] / total if total > 0 else 0.0
            rows.append({
                "arm": arm,
                "alpha": a,
                "beta": b,
                "posterior_mean": round(mean, 4),
                "ci_2.5%": round(ci_low, 4),
                "ci_97.5%": round(ci_high, 4),
                "trials": total,
                "observed_rate": round(obs_rate, 4),
            })
        return pd.DataFrame(rows)

    # ============================================================
    #  上帝视角仿真
    # ============================================================

    def run_simulation(
        self, true_probs: dict, n_rounds: int = 1000
    ) -> dict:
        """
        上帝视角：你知道每个 arm 的真实转化率 true_probs。
        跑 n_rounds 轮，看 Thompson Sampling 的表现。
        返回：选择历史、累计遗憾、最优 arm 选择率曲线
        """
        # 重置状态
        for arm in self.arms:
            self.state[arm] = {"alpha": 1, "beta": 1, "successes": 0, "failures": 0}
        self.history = []

        best_arm = max(true_probs, key=true_probs.get)
        best_prob = true_probs[best_arm]

        choices = []
        regrets = []
        cumulative_regret = 0.0

        for t in range(1, n_rounds + 1):
            chosen = self.select_arm()
            choices.append(chosen)

            # 根据真实概率模拟结果
            actual_reward = np.random.random() < true_probs[chosen]
            self.update(chosen, actual_reward)

            # 遗憾 = 最优 arm 的期望 - 实际获得的奖励
            instant_regret = best_prob - (1.0 if actual_reward else 0.0)
            cumulative_regret += instant_regret
            regrets.append(cumulative_regret)

        # 计算最优 arm 选择率（滑动窗口）
        best_arm_rate = []
        window = max(n_rounds // 20, 50)
        for t in range(1, n_rounds + 1):
            start = max(0, t - window)
            rate = choices[start:t].count(best_arm) / (t - start)
            best_arm_rate.append(rate)

        return {
            "choices": choices,
            "regrets": regrets,
            "best_arm_rate": best_arm_rate,
            "final_stats": self.get_posterior_stats(),
            "best_arm": best_arm,
            "best_prob": best_prob,
        }

    def compute_regret(self, true_best_prob: float) -> list:
        """根据 history 计算累计遗憾曲线"""
        regrets = []
        cum = 0.0
        for _, reward in self.history:
            instant = true_best_prob - (1.0 if reward else 0.0)
            cum += instant
            regrets.append(cum)
        return regrets

    # ============================================================
    #  滑动窗口 Thompson Sampling
    # ============================================================

    def enable_sliding_window(self, window_size: int = 100):
        """
        切换到滑动窗口模式：启用后，每次 update 会把旧数据从 Beta
        参数中"减去"（近似），只保留最近 window_size 次观测的影响。
        用于应对策略效果随时间变化（非平稳环境）。
        """
        self._window_mode = True
        self._window_size = window_size
        for arm in self.arms:
            self.state[arm]["window"] = deque()

    def sliding_window_update(self, arm: str, reward: bool):
        """
        滑动窗口更新：新数据加入，最旧的数据被移除。
        移除时从 Beta 参数中反向扣除（α -= 1 或 β -= 1）。
        """
        if not hasattr(self, "_window_mode"):
            self.enable_sliding_window()

        s = self.state[arm]
        window = s["window"]
        window.append(reward)

        # 正向更新
        if reward:
            s["alpha"] += 1
            s["successes"] += 1
        else:
            s["beta"] += 1
            s["failures"] += 1

        # 移除过期数据
        if len(window) > self._window_size:
            old_reward = window.popleft()
            if old_reward:
                s["alpha"] = max(1, s["alpha"] - 1)
                s["successes"] = max(0, s["successes"] - 1)
            else:
                s["beta"] = max(1, s["beta"] - 1)
                s["failures"] = max(0, s["failures"] - 1)

        self.history.append((arm, reward))

    # ============================================================
    #  可视化
    # ============================================================

    def plot_posterior_distributions(self, save_path: str = None):
        """画出所有 arm 的 Beta 后验分布叠加图"""
        fig, ax = plt.subplots(figsize=(10, 6))

        x = np.linspace(0, 1, 500)
        colors = plt.cm.Set2(np.linspace(0, 1, len(self.arms)))

        for arm, color in zip(self.arms, colors):
            s = self.state[arm]
            a, b = s["alpha"], s["beta"]
            y = beta_dist.pdf(x, a, b)
            mean = a / (a + b)
            ax.plot(x, y, color=color, linewidth=2, label=f"{arm} (α={a}, β={b}, mean={mean:.3f})")
            ax.axvline(x=mean, color=color, linestyle="--", alpha=0.4)

        ax.set_xlabel("Estimated Conversion Rate")
        ax.set_ylabel("Probability Density")
        ax.set_title("Thompson Sampling: Posterior Beta Distributions")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"chart saved: {save_path}")
        plt.show()

    def plot_simulation_results(self, sim_result: dict, save_path: str = None):
        """画出仿真的三条曲线：选择分布 / 累计遗憾 / 最优选择率"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        n = len(sim_result["choices"])

        # 图1：各 arm 选择比例（每 50 轮统计一次）
        ax1 = axes[0]
        window = max(n // 20, 50)
        for arm in self.arms:
            rates = []
            for t in range(window, n + 1, window):
                rate = sim_result["choices"][t - window:t].count(arm) / window
                rates.append(rate)
            ax1.plot(range(window, n + 1, window), rates, label=arm, linewidth=1.5,
                     marker="o", markersize=3)
        ax1.set_xlabel("Round")
        ax1.set_ylabel("Selection Rate")
        ax1.set_title("Arm Selection Over Time")
        ax1.legend(fontsize=8)
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(0, 1)

        # 图2：累计遗憾（对数横轴）
        ax2 = axes[1]
        ax2.plot(range(1, n + 1), sim_result["regrets"], color="#E74C3C", linewidth=1.5)
        ax2.set_xlabel("Round")
        ax2.set_ylabel("Cumulative Regret")
        ax2.set_title("Cumulative Regret")
        ax2.grid(True, alpha=0.3)

        # 图3：最优 arm 选择率
        ax3 = axes[2]
        ax3.plot(range(1, n + 1), sim_result["best_arm_rate"], color="#2ECC71", linewidth=1.5)
        ax3.axhline(y=0.85, color="gray", linestyle="--", alpha=0.5, label="85% threshold")
        ax3.set_xlabel("Round")
        ax3.set_ylabel("Best Arm Selection Rate")
        ax3.set_title(f"Best Arm Selection Rate (window={max(n//20, 50)})")
        ax3.legend(fontsize=8)
        ax3.grid(True, alpha=0.3)
        ax3.set_ylim(0, 1.05)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"chart saved: {save_path}")
        plt.show()

class BayesianProbabilityTracker:
    """
    贝叶斯概率追踪引擎

    核心思想：
    - 任何"是/否"事件的发生概率，都可以用 Beta 分布来追踪
    - 每次观测后，简单地把 α 或 β 加 1，后验就自动更新
    - 支持遗忘机制：长期不观测 → 不确定性自然增加

    典型应用：
    - 学生知识点掌握度追踪（做对题目 → 掌握概率上升）
    - 用户转化概率估计
    - 功能激活率追踪
    - A/B 测试的实时贝叶斯决策
    """

    def __init__(self, item_names: list):
        """
        item_names: 要追踪的条目名称列表
        每个 item 初始化为 Beta(1, 1) —— 完全无信息先验
        """
        self.items = {}
        for name in item_names:
            self.items[name] = {
                "alpha": 1,
                "beta": 1,
                "history": [],       # 完整观测历史
            }

    # ============================================================
    #  核心更新
    # ============================================================

    def update(self, item: str, success: bool):
        """
        一次观测后的后验更新。
        success=True  → α += 1（做对了/转化了）
        success=False → β += 1（做错了/没转化）
        """
        if success:
            self.items[item]["alpha"] += 1
        else:
            self.items[item]["beta"] += 1
        self.items[item]["history"].append(success)

    # ============================================================
    #  查询接口
    # ============================================================

    def get_mastery_probability(self, item: str) -> float:
        """当前掌握概率（后验均值）= α / (α + β)"""
        s = self.items[item]
        return s["alpha"] / (s["alpha"] + s["beta"])

    def get_credible_interval(self, item: str, prob: float = 0.95) -> tuple:
        """
        后验可信区间。
        与频率学派的"置信区间"不同：
        - 置信区间：如果重复实验无数次，95% 的区间会包含真值
        - 可信区间：真值有 95% 的概率落在这个区间里（更直观）
        """
        s = self.items[item]
        a, b = s["alpha"], s["beta"]
        alpha_tail = (1 - prob) / 2
        low = beta_dist.ppf(alpha_tail, a, b)
        high = beta_dist.ppf(1 - alpha_tail, a, b)
        return (round(low, 4), round(high, 4))

    def get_summary(self) -> pd.DataFrame:
        """所有追踪项的汇总表"""
        rows = []
        for name, s in self.items.items():
            a, b = s["alpha"], s["beta"]
            n = len(s["history"])
            successes = sum(s["history"]) if s["history"] else 0
            ci_low, ci_high = self.get_credible_interval(name)
            rows.append({
                "item": name,
                "alpha": a,
                "beta": b,
                "mastery_prob": round(a / (a + b), 4),
                "ci_2.5%": ci_low,
                "ci_97.5%": ci_high,
                "observations": n,
                "success_rate": round(successes / n, 4) if n > 0 else 0,
            })
        return pd.DataFrame(rows)

    # ============================================================
    #  遗忘机制
    # ============================================================

    def add_forgetting(self, item: str, decay_rate: float = 0.01):
        """
        模拟知识遗忘：
        α *= (1 - decay_rate)
        β *= (1 - decay_rate)

        效果：α 和 β 都变小 → 分布变宽 → 不确定性增加
        保留比例信息（α/(α+β) 基本不变），但"确定程度"下降。

        打个比方：
        - 初始 Beta(10, 2): 均值 83%，很窄 — "我很确定他掌握了"
        - 遗忘 100 步后 Beta(≈3.7, ≈0.7): 均值还是 83%，但很宽 — "他以前会，但现在我不太确定了"
        """
        s = self.items[item]
        s["alpha"] = max(1.0, s["alpha"] * (1 - decay_rate))
        s["beta"] = max(1.0, s["beta"] * (1 - decay_rate))

    # ============================================================
    #  仿真
    # ============================================================

    def simulate_mastery_trajectory(
        self, item: str, true_prob: float, n_trials: int = 50
    ) -> pd.DataFrame:
        """
        模拟一条掌握度轨迹：
        - 初始 Beta(1, 1)
        - 每轮根据 true_prob 生成结果（对/错），更新后验
        - 记录每轮的后验均值

        返回 DataFrame：行 = 轮次，列 = [trial, result, posterior_mean, ci_low, ci_high]
        """
        # 重置该项
        self.items[item] = {"alpha": 1, "beta": 1, "history": []}

        records = []
        for t in range(1, n_trials + 1):
            result = np.random.random() < true_prob
            self.update(item, result)
            mean = self.get_mastery_probability(item)
            ci_low, ci_high = self.get_credible_interval(item)
            records.append({
                "trial": t,
                "result": 1 if result else 0,
                "posterior_mean": round(mean, 4),
                "ci_low": ci_low,
                "ci_high": ci_high,
            })

        return pd.DataFrame(records)

    def simulate_with_forgetting(
        self, item: str, true_prob: float, n_phases: int = 3,
        trials_per_phase: int = 20, decay_rate: float = 0.02
    ) -> pd.DataFrame:
        """
        模拟"学习→遗忘→再学习"的过程：
        - Phase 1: 连续做题（观测），掌握度上升
        - Phase 2: 不做题（纯遗忘），不确定性增加
        - Phase 3: 重新做题，掌握度回升

        这个模拟对应「双生伙伴」项目的核心场景：
        知识点掌握度的 BKT（贝叶斯知识追踪）。
        """
        # 重置
        self.items[item] = {"alpha": 1, "beta": 1, "history": []}

        records = []
        trial = 0

        for phase in range(n_phases):
            if phase % 2 == 0:
                # 学习阶段：做题目
                for _ in range(trials_per_phase):
                    trial += 1
                    result = np.random.random() < true_prob
                    self.update(item, result)
                    mean = self.get_mastery_probability(item)
                    ci_low, ci_high = self.get_credible_interval(item)
                    records.append({
                        "trial": trial,
                        "phase": f"Learning {phase // 2 + 1}",
                        "event": "correct" if result else "wrong",
                        "posterior_mean": round(mean, 4),
                        "ci_low": ci_low,
                        "ci_high": ci_high,
                        "ci_width": round(ci_high - ci_low, 4),
                    })
            else:
                # 遗忘阶段：只衰减，不做题
                for _ in range(trials_per_phase):
                    trial += 1
                    self.add_forgetting(item, decay_rate)
                    mean = self.get_mastery_probability(item)
                    ci_low, ci_high = self.get_credible_interval(item)
                    records.append({
                        "trial": trial,
                        "phase": f"Forgetting {phase // 2 + 1}",
                        "event": "decay",
                        "posterior_mean": round(mean, 4),
                        "ci_low": ci_low,
                        "ci_high": ci_high,
                        "ci_width": round(ci_high - ci_low, 4),
                    })

        return pd.DataFrame(records)

    # ============================================================
    #  可视化
    # ============================================================

    def plot_trajectory(self, trajectory: pd.DataFrame, item_name: str,
                        save_path: str = None):
        """画出掌握度追踪轨迹"""
        fig, ax = plt.subplots(figsize=(12, 5))

        xs = trajectory["trial"].values
        means = trajectory["posterior_mean"].values
        ci_low = trajectory["ci_low"].values
        ci_high = trajectory["ci_high"].values

        ax.plot(xs, means, color="#2C3E50", linewidth=2, label="Posterior Mean")
        ax.fill_between(xs, ci_low, ci_high, color="#3498DB", alpha=0.2,
                        label="95% Credible Interval")

        # 标记对/错
        if "event" in trajectory.columns:
            correct_idx = trajectory[trajectory["event"] == "correct"].index
            wrong_idx = trajectory[trajectory["event"] == "wrong"].index
            decay_idx = trajectory[trajectory["event"] == "decay"].index

            ax.scatter(correct_idx, means[correct_idx], color="#2ECC71",
                       marker="o", s=20, alpha=0.6, label="Correct")
            ax.scatter(wrong_idx, means[wrong_idx], color="#E74C3C",
                       marker="x", s=30, alpha=0.6, label="Wrong")
            if len(decay_idx) > 0:
                ax.scatter(decay_idx, means[decay_idx], color="#F39C12",
                           marker="s", s=15, alpha=0.4, label="Forgetting")

        ax.axhline(y=0.8, color="green", linestyle="--", alpha=0.3, label="Mastery threshold (0.8)")
        ax.set_xlabel("Trial")
        ax.set_ylabel("Mastery Probability")
        ax.set_title(f"Bayesian Mastery Tracking: {item_name}")
        ax.legend(fontsize=8, loc="lower right")
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"chart saved: {save_path}")
        plt.show()

# ============================================================
#  主程序
# ============================================================
if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # ══════════════════════════════════════════════════════════
    #  Part A: Thompson Sampling 仿真
    # ══════════════════════════════════════════════════════════
    print("=" * 60)
    print("PART A: Thompson Sampling Simulation")
    print("=" * 60)

    # 四个营销渠道，真实转化率只有"上帝"知道
    arms = ["LinkedIn", "Google Ads", "Blog Partnership", "Email"]
    true_probs = {"LinkedIn": 0.03, "Google Ads": 0.07, "Blog Partnership": 0.04, "Email": 0.02}

    print("\nScenario: 4 marketing channels with unknown conversion rates")
    print(f"True rates (unknown to algorithm): {true_probs}")
    print(f"Best arm: {max(true_probs, key=true_probs.get)} ({max(true_probs.values())})\n")

    # 跑仿真
    ts = ThompsonSamplingEngine(arms)
    sim = ts.run_simulation(true_probs, n_rounds=1000)

    print("─" * 40)
    print("Final state after 1000 rounds:")
    print(sim["final_stats"].to_string(index=False))

    # 验收项 1: 最优 arm 选择率
    final_rate = sim["best_arm_rate"][-1]
    print(f"\n[Check 1] Best arm selection rate (final window): {final_rate:.2%}")
    print(f"  -> {'PASS' if final_rate >= 0.85 else 'FAIL'} (threshold: 85%)")

    # 验收项 2: 累计遗憾增长率
    regret_first_half = sim["regrets"][499] - sim["regrets"][0]
    regret_second_half = sim["regrets"][999] - sim["regrets"][500]
    print(f"\n[Check 2] Regret growth: first 500 rounds = {regret_first_half:.1f}, "
          f"second 500 rounds = {regret_second_half:.1f}")
    print(f"  -> {'PASS' if regret_second_half < regret_first_half else 'FAIL'} "
          f"(should slow down)")

    # ══════════════════════════════════════════════════════════
    #  Part B: 滑动窗口 Thompson Sampling（非平稳环境）
    # ══════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("PART B: Sliding Window TS — Adapting to Change")
    print("=" * 60)

    print("\nScenario: After round 300, channel effectiveness reverses!")
    print("  Phase 1 (rounds 1-300): Google Ads is best (7%)")
    print("  Phase 2 (rounds 301-600): Email becomes best (8%), Google drops to 2%")

    ts_sw = ThompsonSamplingEngine(arms)
    ts_sw.enable_sliding_window(window_size=150)

    sw_choices = []
    for t in range(1, 601):
        chosen = ts_sw.select_arm()

        # 第 300 轮后反转
        if t <= 300:
            prob = true_probs[chosen]  # 原始概率
        else:
            # 反转：Google 变差，Email 变好
            reversed_probs = {"LinkedIn": 0.03, "Google Ads": 0.02,
                              "Blog Partnership": 0.04, "Email": 0.08}
            prob = reversed_probs[chosen]

        reward = np.random.random() < prob
        ts_sw.sliding_window_update(chosen, reward)
        sw_choices.append(chosen)

    # 验收项 5: 反转后的适应速度
    # Phase 2 中前 50 轮的 Email 选择率 vs 后 50 轮
    first_50_email = sw_choices[300:350].count("Email") / 50
    last_50_email = sw_choices[550:600].count("Email") / 50
    print(f"\n[Check 5] Email selection rate after reversal:")
    print(f"  Rounds 301-350: {first_50_email:.2%}")
    print(f"  Rounds 551-600: {last_50_email:.2%}")
    print(f"  -> Adaptation: {'PASS' if last_50_email > first_50_email else 'NEEDS REVIEW'}")

    # ══════════════════════════════════════════════════════════
    #  Part C: 贝叶斯概率追踪器
    # ══════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("PART C: Bayesian Probability Tracker")
    print("=" * 60)

    # 模拟"一元二次方程"知识点的掌握度追踪
    tracker = BayesianProbabilityTracker(["Quadratic Equations", "Linear Functions"])
    print("\nSimulating mastery tracking for 'Quadratic Equations'...")
    print("True mastery probability: 0.75 (student gets 75% of questions right)\n")

    traj = tracker.simulate_mastery_trajectory("Quadratic Equations", true_prob=0.75, n_trials=50)

    # 验收项 3: 后验收敛
    final_mean = traj["posterior_mean"].iloc[-1]
    ci_low, ci_high = tracker.get_credible_interval("Quadratic Equations")
    print(f"[Check 3] After 50 trials:")
    print(f"  Posterior mean: {final_mean:.4f} (expected: ~0.75)")
    print(f"  95% Credible Interval: [{ci_low}, {ci_high}]")
    print(f"  -> {'PASS' if 0.60 <= final_mean <= 0.80 else 'NEEDS REVIEW'} (target: [0.60, 0.80])")

    # ══════════════════════════════════════════════════════════
    #  Part D: 学习→遗忘→再学习 模拟
    # ══════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("PART D: Learn → Forget → Relearn (BKT Simulation)")
    print("=" * 60)

    bkt_tracker = BayesianProbabilityTracker(["Math_Mastery"])
    forget_traj = bkt_tracker.simulate_with_forgetting(
        "Math_Mastery", true_prob=0.75, n_phases=3,
        trials_per_phase=20, decay_rate=0.02
    )

    # 验收项 4: 遗忘效果
    # 找到遗忘阶段结束时的 α+β
    alpha_beta_sums = []
    a, b_local = 1, 1
    for _, row in forget_traj.iterrows():
        if row["event"] == "correct":
            a += 1
        elif row["event"] == "wrong":
            b_local += 1
        else:  # decay
            a = max(1.0, a * 0.98)
            b_local = max(1.0, b_local * 0.98)
        alpha_beta_sums.append((a, b_local, a + b_local))

    initial_total = alpha_beta_sums[19][2]   # Phase 1 结束
    after_forget_total = alpha_beta_sums[39][2]  # Phase 2 结束
    print(f"\n[Check 4] Forgetting effect:")
    print(f"  α+β after learning phase: {initial_total:.1f}")
    print(f"  α+β after forgetting phase: {after_forget_total:.1f}")
    print(f"  -> {'PASS' if after_forget_total < initial_total * 0.8 else 'NEEDS REVIEW'} "
          f"(should significantly decrease)")

    # ══════════════════════════════════════════════════════════
    #  图表
    # ══════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("Generating plots...")
    print("=" * 60)

    ts.plot_posterior_distributions(save_path=f"{base_dir}\\posterior_distributions.png")
    ts.plot_simulation_results(sim, save_path=f"{base_dir}\\ts_simulation.png")

    tracker.plot_trajectory(traj, "Quadratic Equations",
                            save_path=f"{base_dir}\\mastery_trajectory.png")

    bkt_tracker.plot_trajectory(forget_traj, "Math Mastery (with Forgetting)",
                                save_path=f"{base_dir}\\bkt_forgetting.png")

    # ══════════════════════════════════════════════════════════
    #  最终汇总
    # ══════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("Module 4 Summary")
    print("=" * 60)

    # TS 最终状态
    print("\nThompson Sampling - Final Arm Estimates vs Truth:")
    for _, row in sim["final_stats"].iterrows():
        truth = true_probs[row["arm"]]
        est = row["posterior_mean"]
        print(f"  {row['arm']:20s}: true={truth:.3f}, estimated={est:.4f}, "
              f"trials={int(row['trials'])}")

    print(f"\nBayesian Tracker - Final Mastery Estimate:")
    summary = tracker.get_summary()
    print(summary.to_string(index=False))

    print(f"\nForgetting Simulation - Key Moments:")
    print(f"  Phase 1 end (learning):  mean={forget_traj.iloc[19]['posterior_mean']:.4f}, "
          f"CI width={forget_traj.iloc[19]['ci_width']:.4f}")
    print(f"  Phase 2 end (forgetting): mean={forget_traj.iloc[39]['posterior_mean']:.4f}, "
          f"CI width={forget_traj.iloc[39]['ci_width']:.4f}")
    print(f"  Phase 3 end (relearning): mean={forget_traj.iloc[59]['posterior_mean']:.4f}, "
          f"CI width={forget_traj.iloc[59]['ci_width']:.4f}")

    print("\n" + "=" * 60)
    print("Module 4 complete")
    print("=" * 60)