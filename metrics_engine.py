# -*- coding: utf-8 -*-
"""
模块 1：MetricsEngine — SaaS 核心指标计算引擎
从 events.csv 中计算 DAU、百分位数、留存队列、漏斗分析、异常检测、周报
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

class MetricsEngine:
    """SaaS 核心指标计算引擎"""

    def __init__(self, events: pd.DataFrame):
        """
        events 必须包含列: timestamp, user_id, event_type, properties
        """
        self.events = events.copy()
        self.events["date"] = pd.to_datetime(self.events["timestamp"]).dt.date
        self.all_dates = sorted(self.events["date"].unique())
        self.all_users = self.events["user_id"].unique()

    # ============================================================
    #  基础统计
    # ============================================================

    def daily_active_users(self, start: str = None, end: str = None) -> pd.Series:
        """
        每日 DAU（Daily Active Users）
        原理：按天分组，对 user_id 去重计数
        """
        df = self.events.copy()
        if start:
            df = df[df["date"] >= pd.Timestamp(start).date()]
        if end:
            df = df[df["date"] <= pd.Timestamp(end).date()]
        return df.groupby("date")["user_id"].nunique().sort_index()

    def compute_p50_p90_p99(self, metric_col: str) -> dict:
        """
        手写百分位数（禁用 np.percentile，验收时与它对比）
        原理：
          1. 排序数组
          2. P50 = 第 50% 位置的值，如果有 N 个元素，位置 = 0.50 * (N-1)
          3. 如果位置不是整数，线性插值（两个相邻值之间按比例取）
        例如：[1,3,5,7,9]，P99 位置=0.99*4=3.96 → 在 index 3(7) 和 4(9) 之间，偏 96%
        → 7 + 0.96*(9-7) = 8.92
        """
        arr = np.sort(metric_col.dropna().values)
        n = len(arr)
        result = {}

        def percentile(p):
            """手写单个百分位数"""
            pos = p / 100.0 * (n - 1)
            lo = int(np.floor(pos))
            hi = int(np.ceil(pos))
            if lo == hi:
                return float(arr[lo])
            frac = pos - lo
            return float(arr[lo]) + frac * (float(arr[hi]) - float(arr[lo]))

        for p in [50, 90, 99]:
            result[f"p{p}"] = percentile(p)

        return result

    def weekly_retention_cohort(self, cohort_date: str, n_weeks: int = 12) -> pd.DataFrame:
        """
        周留存队列矩阵
        原理：
          - cohort_date 这周新增的用户 = 基准周
          - 第 0 周留存 = 100%
          - 第 N 周留存 = 在第 N 周仍然活跃的队列用户数 / 队列总人数
        """
        cohort_start = pd.Timestamp(cohort_date).date()
        cohort_end = cohort_start + timedelta(days=6)

        # 找到这个队列里注册的用户
        signups = self.events[self.events["event_type"] == "signup"]
        cohort_users = signups[
            (signups["date"] >= cohort_start) & (signups["date"] <= cohort_end)
        ]["user_id"].unique()
        n_cohort = len(cohort_users)
        if n_cohort == 0:
            return pd.DataFrame()

        rows = []
        for w in range(n_weeks + 1):
            week_start = cohort_start + timedelta(weeks=w)
            week_end = week_start + timedelta(days=6)
            active_in_week = self.events[
                (self.events["user_id"].isin(cohort_users))
                & (self.events["date"] >= week_start)
                & (self.events["date"] <= week_end)
            ]["user_id"].nunique()
            rows.append({
                "cohort": str(cohort_start),
                "week": w,
                "retained": active_in_week,
                "retention_rate": round(active_in_week / n_cohort, 4)
            })

        return pd.DataFrame(rows)

    # ============================================================
    #  趋势分析
    # ============================================================

    def metric_trend(self, metric_series: pd.Series, window: int = 7) -> pd.Series:
        """
        滑动窗口移动平均
        原理：
          - 取过去 N 天的均值，每天窗口向前滑一格
          - 作用：消除单日波动噪音，让趋势浮出水面
          - 例：7日MA，第 7 天的值 = 第 1-7 天的均值
        """
        return metric_series.rolling(window=window, min_periods=1).mean()

    def detect_anomaly(self, metric_series: pd.Series, threshold_std: float = 3.0) -> list:
        """
        3σ 异常检测
        原理：
          - 计算整个序列的均值 μ 和标准差 σ
          - 任何一天的值偏离 μ 超过 3σ → 标记为异常
          - 假设数据服从正态分布，偏离 3σ 以上的概率只有 0.3%
          - 返回异常日期列表
        """
        mu = metric_series.mean()
        sigma = metric_series.std()
        anomalies = []
        for date, val in metric_series.items():
            if abs(val - mu) > threshold_std * sigma:
                anomalies.append(str(date))
        return anomalies

    # ============================================================
    #  漏斗分析
    # ============================================================

    def funnel_analysis(self, stages: list, date_range: tuple = None) -> pd.DataFrame:
        """
        漏斗分析
        原理：
          - stages = 一系列事件名，如 ['signup','upgrade','payment']
          - 第 1 步 = 有多少人触发了 signup
          - 第 2 步 = 这些 signup 的人里，有多少人后来触发了 upgrade
          - 转化率 = 当前步人数 / 上一步人数
          - 流失率 = 1 - 转化率
        """
        df = self.events.copy()
        if date_range:
            start, end = pd.Timestamp(date_range[0]).date(), pd.Timestamp(date_range[1]).date()
            df = df[(df["date"] >= start) & (df["date"] <= end)]

        rows = []
        prev_users = set()

        for i, stage in enumerate(stages):
            stage_users = set(df[df["event_type"] == stage]["user_id"].unique())

            if i == 0:
                entering = len(stage_users)
                converted = entering
                conversion_rate = 1.0
            else:
                # 必须在上一步的用户集合里
                qualified = stage_users & prev_users
                entering = len(prev_users)
                converted = len(qualified)
                conversion_rate = round(converted / entering, 4) if entering > 0 else 0.0

            rows.append({
                "stage": stage,
                "entering": entering,
                "converted": converted,
                "conversion_rate": conversion_rate,
                "dropoff_rate": round(1 - conversion_rate, 4)
            })
            prev_users = stage_users

        return pd.DataFrame(rows)

    # ============================================================
    #  SLA 计算
    # ============================================================

    def compute_availability(self, start: str, end: str) -> float:
        """
        服务可用性
        原理：正常运行时间 / 总时间
        这里简化：没有事件的时间段 = 可能宕机（实际生产中会用监控数据）
        我们假设每天都必须有至少 1 个事件才叫"那天服务正常"
        """
        start_d = pd.Timestamp(start).date()
        end_d = pd.Timestamp(end).date()
        total_days = (end_d - start_d).days + 1
        days_with_events = self.events[
            (self.events["date"] >= start_d) & (self.events["date"] <= end_d)
        ]["date"].nunique()
        return round(days_with_events / total_days, 4)

    def p99_latency_trend(self, start: str, end: str) -> pd.Series:
        """
        每日 P99 延迟趋势
        原理：
          - events 中没有模拟"延迟"数据，所以我们用 login 事件的
            每小时分布来模拟"响应延迟"。
          - 实际项目中，延迟数据来自 API 网关日志。
          - 这里演示：每天活跃用户数的倒数作为"系统负载"指标
        """
        dau = self.daily_active_users(start, end)
        # 模拟延迟：负载越高，延迟越高（反比关系 + 噪声）
        rng = np.random.default_rng(42)
        latency = 0.5 + (1.5 / (dau / dau.max())) + rng.normal(0, 0.1, size=len(dau))
        latency = np.clip(latency, 0.1, None)
        return pd.Series(latency, index=dau.index)

    # ============================================================
    #  报告生成
    # ============================================================

    def generate_weekly_report(self, week_ending: str) -> dict:
        """
        生成结构化周报 JSON
        包含：DAU 均值、新增用户、功能使用 Top5、升级数、NPS 等 10+ 指标
        """
        end_date = pd.Timestamp(week_ending).date()
        start_date = end_date - timedelta(days=6)

        df = self.events[
            (self.events["date"] >= start_date) & (self.events["date"] <= end_date)
        ]

        dau = df.groupby("date")["user_id"].nunique()
        signups = len(df[df["event_type"] == "signup"]["user_id"].unique())
        upgrades = len(df[df["event_type"] == "upgrade"])
        payments = len(df[df["event_type"] == "payment"])
        cancels = len(df[df["event_type"] == "cancel"])
        tickets = len(df[df["event_type"] == "support_ticket"])

        # NPS
        nps_data = df[df["event_type"] == "nps_response"]
        if len(nps_data) > 0:
            scores = nps_data["properties"].apply(lambda x: eval(x)["score"] if isinstance(x, str) else x["score"])
            promoters = (scores >= 9).sum()
            detractors = (scores <= 6).sum()
            nps = round((promoters - detractors) / len(scores) * 100, 1)
        else:
            nps = None

        # 功能使用 Top 5
        features = df[df["event_type"] == "feature_use"]
        if len(features) > 0:
            feature_counts = features["properties"].apply(
                lambda x: eval(x)["feature"] if isinstance(x, str) else x["feature"]
            ).value_counts().head(5).to_dict()
        else:
            feature_counts = {}

        report = {
            "report_week": f"{start_date} ~ {end_date}",
            "avg_dau": round(dau.mean(), 1),
            "peak_dau": int(dau.max()),
            "new_signups": signups,
            "upgrades": upgrades,
            "payments": payments,
            "cancels": cancels,
            "support_tickets": tickets,
            "nps": nps,
            "nps_sample_size": len(nps_data),
            "top_5_features": feature_counts,
        }

        # 与上周对比（如果有上周数据）
        prev_start = start_date - timedelta(days=7)
        prev_end = start_date - timedelta(days=1)
        prev_df = self.events[
            (self.events["date"] >= prev_start) & (self.events["date"] <= prev_end)
        ]
        if len(prev_df) > 0:
            prev_dau_mean = prev_df.groupby("date")["user_id"].nunique().mean()
            report["dau_wow_change"] = round(
                (report["avg_dau"] - prev_dau_mean) / prev_dau_mean * 100, 1
            )
        else:
            report["dau_wow_change"] = None

        return report

    # ============================================================
    #  可视化
    # ============================================================

    def plot_dashboard(self, save_path: str = None):
        """画一个综合仪表盘：DAU 趋势 + 事件分布饼图 + 漏斗"""
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))

        # 子图 1：DAU 趋势
        dau = self.daily_active_users()
        dau_ma = self.metric_trend(dau, window=7)
        ax1 = axes[0]
        ax1.plot(dau.index, dau.values, alpha=0.3, color="steelblue", linewidth=1, label="Daily")
        ax1.plot(dau_ma.index, dau_ma.values, color="steelblue", linewidth=2, label="7-day MA")
        anomalies = self.detect_anomaly(dau)
        if anomalies:
            anomaly_dates = pd.to_datetime(anomalies).date
            anomaly_vals = [dau[d] for d in anomaly_dates if d in dau.index]
            ax1.scatter(anomaly_dates, anomaly_vals, color="red", s=50, zorder=5, label="Anomaly (3\u03c3)")
        ax1.set_title("DAU Trend")
        ax1.legend(fontsize=8)
        ax1.tick_params(axis="x", rotation=45)
        ax1.set_ylabel("Active Users")

        # 子图 2：事件类型分布
        ax2 = axes[1]
        event_counts = self.events["event_type"].value_counts()
        colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974", "#64B5CD"]
        ax2.pie(event_counts.values, labels=event_counts.index, autopct="%1.1f%%",
                colors=colors[:len(event_counts)], textprops={"fontsize": 8})
        ax2.set_title("Event Distribution")

        # 子图 3：漏斗（signup → login → upgrade → payment）
        ax3 = axes[3] if len(axes) > 3 else axes[2]
        funnel_data = self.funnel_analysis(["signup", "login", "upgrade", "payment"])
        stages = funnel_data["stage"].tolist()
        values = funnel_data["entering"].tolist()
        # 归一化高度
        max_val = values[0]
        heights = [v / max_val for v in values]
        colors_funnel = ["#4C72B0", "#55A868", "#CCB974", "#C44E52"]
        bars = ax3.bar(stages, heights, color=colors_funnel[:len(stages)])
        for bar, v, cr in zip(bars, values, funnel_data["conversion_rate"]):
            ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() / 2,
                     f"{v}\n({cr:.1%})", ha="center", va="center", fontsize=8, color="white")
        ax3.set_title("Conversion Funnel")
        ax3.set_ylabel("Rate (vs Step 1)")

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"仪表盘已保存至: {save_path}")

        plt.show()

# ============================================================
#  主程序入口
# ============================================================
if __name__ == "__main__":
    # 1. 加载数据
    print("加载 events.csv ...")
    import os
    df = pd.read_csv("events.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["date"] = pd.to_datetime(df["timestamp"]).dt.date
    print(f"已加载 {len(df):,} 条事件\n")

    # 2. 初始化引擎
    engine = MetricsEngine(df)

    # 3. 运行全部指标并打印
    print("=" * 60)
    print("DAU 前 5 天 + 后 5 天")
    print("=" * 60)
    dau = engine.daily_active_users()
    print(dau.head(5).to_string())
    print("...")
    print(dau.tail(5).to_string())

    print("\n" + "=" * 60)
    print("P50 / P90 / P99（以 login 事件每小时数量模拟负载）")
    print("=" * 60)
    login_per_day = df[df["event_type"] == "login"].groupby(df["date"]).size()
    percentiles = engine.compute_p50_p90_p99(login_per_day)
    for k, v in percentiles.items():
        print(f"  {k}: {v:.1f} logins/day")

    print("\n" + "=" * 60)
    print("留存队列（2024-10-01 队列，前 4 周）")
    print("=" * 60)
    cohort = engine.weekly_retention_cohort("2024-10-01", n_weeks=4)
    print(cohort.to_string())

    print("\n" + "=" * 60)
    print("漏斗分析")
    print("=" * 60)
    funnel = engine.funnel_analysis(["signup", "login", "upgrade", "payment"])
    print(funnel.to_string())

    print("\n" + "=" * 60)
    print("异常检测（DAU 3σ）")
    print("=" * 60)
    anomalies = engine.detect_anomaly(dau)
    print(f"检测到 {len(anomalies)} 个异常日期: {anomalies[:5]}...")

    print("\n" + "=" * 60)
    print("周报（2024-12-31）")
    print("=" * 60)
    report = engine.generate_weekly_report("2024-12-31")
    import json
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))

    print("\n" + "=" * 60)
    print("可用性（2024-10-01 ~ 2024-12-31）")
    print("=" * 60)
    avail = engine.compute_availability("2024-10-01", "2024-12-31")
    print(f"服务可用性: {avail:.2%}")

    # 4. 画图
    engine.plot_dashboard(
        save_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard.png")
    )