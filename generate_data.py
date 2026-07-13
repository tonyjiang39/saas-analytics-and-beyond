# -*- coding: utf-8 -*-
"""
数据生成器：模拟一家 SaaS 公司 3 个月的用户事件流
生成 signup / login / feature_use / payment / cancel / nps_response 等事件
"""
import numpy as np
import pandas as pd
import os
from datetime import datetime, timedelta

# ── 可调参数 ──
N_USERS = 5000
START_DATE = "2024-10-01"
END_DATE = "2024-12-31"
PLANS = ["free", "starter", "pro", "enterprise"]
PLAN_WEIGHTS = [0.55, 0.25, 0.15, 0.05]
CHURN_RATE_PER_DAY = 0.008
FEATURE_USE_MEAN = 2.5
LOGIN_MEAN = 1.3

rng = np.random.default_rng(42)

def _h():
    return int(rng.integers(0, 23))

def _m():
    return int(rng.integers(0, 59))

# ── 1. 生成用户注册事件 ──
dates = pd.date_range(START_DATE, END_DATE, freq="D")
daily_new_users = rng.poisson(lam=N_USERS / len(dates), size=len(dates))
daily_new_users = np.clip(daily_new_users, 20, None)

signup_events = []
user_plan = {}
user_signup_date = {}

uid = 0
for day_idx, date in enumerate(dates):
    count = int(daily_new_users[day_idx])
    for _ in range(count):
        uid += 1
        user_id = f"user_{uid:05d}"
        plan = rng.choice(PLANS, p=PLAN_WEIGHTS)
        user_plan[user_id] = plan
        user_signup_date[user_id] = date
        signup_events.append({
            "timestamp": date + timedelta(hours=_h(), minutes=_m()),
            "user_id": user_id,
            "event_type": "signup",
            "properties": {"plan": plan}
        })

print(f"生成 {len(signup_events)} 个注册用户 (uid=1 ~ {uid})")

# ── 2. 生成每天的持续活跃事件 ──
events = list(signup_events)
all_user_ids = list(user_plan.keys())

user_active = {uid: True for uid in all_user_ids}

for date in dates:
    for uid in all_user_ids:
        if not user_active[uid]:
            continue
        if date < user_signup_date[uid]:
            continue

        days_since_signup = (date - user_signup_date[uid]).days
        if days_since_signup > 0 and rng.random() < CHURN_RATE_PER_DAY * days_since_signup:
            user_active[uid] = False
            events.append({
                "timestamp": date + timedelta(hours=23, minutes=59),
                "user_id": uid,
                "event_type": "cancel",
                "properties": {"plan": user_plan[uid], "days_active": days_since_signup}
            })
            continue

        plan = user_plan[uid]

        # 登录事件
        login_lam = LOGIN_MEAN * (1.5 if plan in ["pro", "enterprise"] else 1.0)
        n_logins = int(rng.poisson(login_lam))
        for _ in range(n_logins):
            events.append({
                "timestamp": date + timedelta(hours=_h(), minutes=_m()),
                "user_id": uid,
                "event_type": "login",
                "properties": {"plan": plan}
            })

        # 功能使用事件
        n_features = int(rng.poisson(FEATURE_USE_MEAN * (2.0 if plan in ["pro", "enterprise"] else 1.0)))
        feature_names = ["dashboard", "report", "export", "collaboration", "api_call", "search"]
        for _ in range(n_features):
            events.append({
                "timestamp": date + timedelta(hours=_h(), minutes=_m()),
                "user_id": uid,
                "event_type": "feature_use",
                "properties": {"plan": plan, "feature": rng.choice(feature_names)}
            })

        # 付费事件
        if plan != "free" and rng.random() < 0.03:
            mean_map = {"starter": 2.0, "pro": 3.5, "enterprise": 5.0}
            events.append({
                "timestamp": date + timedelta(hours=_h()),
                "user_id": uid,
                "event_type": "payment",
                "properties": {
                    "plan": plan,
                    "amount": round(float(rng.lognormal(mean=mean_map[plan], sigma=0.5)), 2)
                }
            })

        # 升级事件
        if plan == "free" and rng.random() < 0.005:
            new_plan = rng.choice(["starter", "pro"], p=[0.7, 0.3])
            user_plan[uid] = new_plan
            events.append({
                "timestamp": date + timedelta(hours=_h()),
                "user_id": uid,
                "event_type": "upgrade",
                "properties": {"from": "free", "to": new_plan}
            })

        # NPS 响应
        if rng.random() < 0.002:
            events.append({
                "timestamp": date + timedelta(hours=_h()),
                "user_id": uid,
                "event_type": "nps_response",
                "properties": {"score": int(rng.integers(0, 11)), "plan": plan}
            })

        # 客服工单
        if rng.random() < 0.003:
            events.append({
                "timestamp": date + timedelta(hours=_h()),
                "user_id": uid,
                "event_type": "support_ticket",
                "properties": {
                    "plan": plan,
                    "category": rng.choice(["billing", "bug", "feature_request", "onboarding"])
                }
            })

# ── 3. 组装 DataFrame 并保存 ──
df = pd.DataFrame(events)
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)

output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "events.csv")
df.to_csv(output_path, index=False)

print(f"\n总事件数: {len(df):,}")
print(f"时间范围: {df['timestamp'].min()} ~ {df['timestamp'].max()}")
print(f"唯一用户数: {df['user_id'].nunique()}")
print(f"\n各事件类型数量:")
print(df["event_type"].value_counts().to_string())
print(f"\n已保存至: {output_path}")