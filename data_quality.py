# -*- coding: utf-8 -*-
"""
模块 6：关联模式挖掘与数据质量治理
Apriori / Lift / Jaccard / 余弦相似度 / 分层抽样 / 数据校验
"""
import numpy as np
import pandas as pd
from itertools import combinations

# ══════════════════════════════════════════════════════════════
#  1. 数据质量治理引擎
# ══════════════════════════════════════════════════════════════

class DataQualityEngine:
    """
    数据质量管控引擎。

    真实生产环境中，你收到的数据永远是脏的：
    - 同一个人注册两次（重复）
    - 同一笔交易被记录了两次
    - 金额是负数或者大得离谱
    - 关键字段是空的

    这个引擎帮你系统性检测和清理这些问题。
    """

    # ── 相似度计算 ──

    @staticmethod
    def jaccard_similarity(set_a: set, set_b: set) -> float:
        """
        Jaccard 相似度 = |A ∩ B| / |A ∪ B|

        例：
        A = {1, 2, 3, 4}
        B = {3, 4, 5, 6}
        交集={3,4}=2, 并集={1,2,3,4,5,6}=6
        Jaccard = 2/6 = 0.333

        取值 0~1，1 = 完全一致。
        """
        if len(set_a) == 0 and len(set_b) == 0:
            return 1.0
        intersection = len(set_a & set_b)
        union = len(set_a | set_b)
        if union == 0:
            return 0.0
        return round(intersection / union, 4)

    @staticmethod
    def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """
        手写余弦相似度。

        公式：cos = (A·B) / (|A| × |B|)

        A·B = a1×b1 + a2×b2 + ...（点积）
        |A|  = sqrt(a1² + a2² + ...)（长度）

        例：
        A = [1, 0, 1]
        B = [0, 1, 1]
        A·B = 1×0 + 0×1 + 1×1 = 1
        |A| = √2, |B| = √2
        cos = 1 / (√2 × √2) = 0.5

        取值 -1 到 1，1 = 方向完全一致，0 = 正交（无关），-1 = 完全相反。
        """
        dot = np.dot(vec_a, vec_b)
        norm_a = np.sqrt(np.sum(vec_a ** 2))
        norm_b = np.sqrt(np.sum(vec_b ** 2))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return round(dot / (norm_a * norm_b), 4)

    # ── 重复检测 ──

    def detect_duplicates(self, df: pd.DataFrame, key_cols: list,
                          fuzzy_threshold: float = 0.9) -> pd.DataFrame:
        """
        重复检测：先在 key_cols 上精确匹配，再用 Jaccard 做模糊匹配。

        返回疑似重复的 pair 列表。

        例：key_cols = ["user_id", "email"]
        精确匹配 → 直接找相同的组合
        模糊匹配 → 对两个用户的行为集合做 Jaccard ≥ 0.9
        """
        pairs = []

        # 精确匹配
        if key_cols:
            exact_dupes = df[df.duplicated(subset=key_cols, keep=False)]
            exact_groups = exact_dupes.groupby(key_cols).groups
            for key, indices in exact_groups.items():
                idx_list = list(indices)
                for i in range(len(idx_list)):
                    for j in range(i + 1, len(idx_list)):
                        pairs.append({
                            "idx_a": idx_list[i],
                            "idx_b": idx_list[j],
                            "match_type": "exact",
                            "similarity": 1.0,
                            "key": str(key),
                        })

        # 模糊匹配：对非 key 列做 Jaccard
        if fuzzy_threshold < 1.0:
            other_cols = [c for c in df.columns if c not in key_cols]
            if other_cols:
                n = len(df)
                for i in range(n):
                    for j in range(i + 1, n):
                        # 跳过已经在精确匹配里的
                        already_matched = any(
                            (p["idx_a"] == i and p["idx_b"] == j) for p in pairs
                        )
                        if already_matched:
                            continue
                        set_i = set(str(df.iloc[i][c]) for c in other_cols)
                        set_j = set(str(df.iloc[j][c]) for c in other_cols)
                        sim = self.jaccard_similarity(set_i, set_j)
                        if sim >= fuzzy_threshold:
                            pairs.append({
                                "idx_a": i,
                                "idx_b": j,
                                "match_type": "fuzzy",
                                "similarity": sim,
                                "key": f"jaccard={sim:.3f}",
                            })

        return pd.DataFrame(pairs)

    # ── 数据完整性校验 ──

    def validate_data_integrity(self, df: pd.DataFrame,
                                rules: dict) -> pd.DataFrame:
        """
        数据完整性校验。

        rules 格式：
        {
            "user_id": {"not_null": True, "unique": True},
            "timestamp": {"not_null": True, "range": ("2024-01-01", "2025-12-31")},
            "amount": {"not_null": True, "gte": 0, "lte": 10000},
        }

        返回所有违反规则的记录。
        """
        violations = []

        for col, rule in rules.items():
            if col not in df.columns:
                violations.append({
                    "column": col,
                    "rule": "exists",
                    "violations": "COLUMN_NOT_FOUND",
                    "indices": [],
                })
                continue

            # not_null
            if rule.get("not_null"):
                null_idx = df[df[col].isna()].index.tolist()
                if null_idx:
                    violations.append({
                        "column": col,
                        "rule": "not_null",
                        "violations": len(null_idx),
                        "indices": null_idx,
                    })

            # unique
            if rule.get("unique"):
                dup_idx = df[df.duplicated(subset=[col], keep=False)].index.tolist()
                if dup_idx:
                    violations.append({
                        "column": col,
                        "rule": "unique",
                        "violations": len(set(dup_idx)),
                        "indices": dup_idx,
                    })

            # range
            if rule.get("range"):
                low, high = rule["range"]
                out_of_range = df[
                    (df[col] < low) | (df[col] > high)
                ].index.tolist()
                if out_of_range:
                    violations.append({
                        "column": col,
                        "rule": "range",
                        "rule_detail": f"[{low}, {high}]",
                        "violations": len(out_of_range),
                        "indices": out_of_range,
                    })

            # gte / lte
            for op in ["gte", "lte", "gt", "lt"]:
                if op in rule:
                    val = rule[op]
                    op_map = {
                        "gte": lambda s: s < val,
                        "lte": lambda s: s > val,
                        "gt": lambda s: s <= val,
                        "lt": lambda s: s >= val,
                    }
                    bad_idx = df[op_map[op](df[col])].index.tolist()
                    if bad_idx:
                        violations.append({
                            "column": col,
                            "rule": op,
                            "rule_detail": f"{op}={val}",
                            "violations": len(bad_idx),
                            "indices": bad_idx,
                        })

        return pd.DataFrame(violations)

    # ── 冲突解决 ──

    def resolve_conflicts(self, df: pd.DataFrame,
                          key_cols: list,
                          strategy: str = "latest") -> pd.DataFrame:
        """
        冲突解决：同一个 key 有多条记录时，保留哪条？

        strategy:
          "latest" → 保留最后出现的（默认）
          "first"  → 保留第一次出现的
          "merge"  → 把多条记录的字段合并（取非空值）
        """
        if strategy == "latest":
            return df.drop_duplicates(subset=key_cols, keep="last")
        elif strategy == "first":
            return df.drop_duplicates(subset=key_cols, keep="first")
        elif strategy == "merge":
            return df.groupby(key_cols, as_index=False).first()
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

    # ── 分层抽样 ──

    def stratified_sampling(self, df: pd.DataFrame, strata_col: str,
                            sample_size: int) -> pd.DataFrame:
        """
        分层抽样：按 strata_col 各层等比例抽取。

        例：df 有 1000 行，paid=300 人，free=700 人
        sample_size=100
        → paid 抽 30 人，free 抽 70 人

        返回抽样结果，附带每层的抽样比例和误差。
        """
        samples = []
        stats = []

        for label, group in df.groupby(strata_col):
            n_group = len(group)
            proportion = n_group / len(df)
            n_sample = max(1, int(round(sample_size * proportion)))

            # 如果该层人数不够抽，就全抽
            n_sample = min(n_sample, n_group)

            sampled = group.sample(n=n_sample, random_state=42)
            samples.append(sampled)

            actual_proportion = n_sample / sample_size
            error = abs(actual_proportion - proportion)

            stats.append({
                "stratum": label,
                "population_size": n_group,
                "population_pct": round(proportion * 100, 2),
                "sampled": n_sample,
                "sampled_pct": round(actual_proportion * 100, 2),
                "error_pct": round(error * 100, 2),
            })

        result = pd.concat(samples, ignore_index=True)
        stats_df = pd.DataFrame(stats)

        print(f"Stratified sampling: {len(df)} → {len(result)} rows")
        print(stats_df.to_string(index=False))

        return result

# ══════════════════════════════════════════════════════════════
#  2. 关联规则挖掘引擎（手写 Apriori）
# ══════════════════════════════════════════════════════════════

class AssociationRuleMiner:
    """
    关联规则挖掘引擎。

    手写 Apriori 算法（禁止用 mlxtend）。

    核心概念：
    - Support（支持度）：P(A∩B)，多少人同时做了 A 和 B
    - Confidence（置信度）：P(B|A)，做了 A 的人里有多少也做了 B
    - Lift（提升度）：Confidence / P(B)，做 A 之后做 B 的概率是瞎猜的多少倍

    Apriori 的核心思想（剪枝）：
    如果一个集合不频繁，那么包含它的任何更大的集合也绝不频繁。
    → 算到不频繁的集合直接砍掉，不去尝试它的大集合，大幅减少计算量。
    """

    def __init__(self, transactions: list):
        """
        transactions: 列表的列表
        每一行是一个用户的行为集合
        例：[["login", "feature_use", "payment"], ["login", "feature_use"], ...]
        """
        self.transactions = transactions
        self.n_transactions = len(transactions)

    # ── 单项频率 ──

    def compute_item_frequencies(self) -> dict:
        """计算每个单项在所有 transaction 中出现的次数"""
        freq = {}
        for txn in self.transactions:
            for item in txn:
                freq[item] = freq.get(item, 0) + 1
        return freq

    # ── 核心：Apriori 算法 ──

    def apriori(self, min_support: float = 0.01,
                min_confidence: float = 0.5) -> pd.DataFrame:
        """
        手写 Apriori 算法，返回关联规则表。

        步骤：
        1. 找所有频繁 1-项集（单个行为，support ≥ min_support）
        2. 用频繁 1-项集组合成候选 2-项集，扫描数据，筛掉不频繁的
        3. 用频繁 2-项集组合成候选 3-项集，重复...
        4. 从每一个频繁 k-项集（k ≥ 2）中生成规则，计算 confidence 和 lift
        """
        min_count = int(self.n_transactions * min_support)
        print(f"min_support={min_support}, min_count={min_count}/{self.n_transactions}")

        # 第一步：频繁 1-项集
        item_freq = self.compute_item_frequencies()
        L1 = {frozenset([item]): count
              for item, count in item_freq.items()
              if count >= min_count}

        print(f"Frequent 1-itemsets: {len(L1)}")

        if not L1:
            return pd.DataFrame()

        # 存储所有频繁项集
        all_frequent = dict(L1)
        prev_frequent = L1

        k = 2
        while prev_frequent:
            # 生成候选 k-项集：把 k-1 的频繁项集两两拼接
            candidates = self._generate_candidates(prev_frequent, k)

            if not candidates:
                break

            # 扫描数据，统计每个候选项的出现次数
            candidate_counts = {}
            for txn in self.transactions:
                txn_set = set(txn)
                for cand in candidates:
                    if cand.issubset(txn_set):
                        candidate_counts[cand] = candidate_counts.get(cand, 0) + 1

            # 筛掉 < min_count 的
            Lk = {cand: count for cand, count in candidate_counts.items()
                  if count >= min_count}

            print(f"Frequent {k}-itemsets: {len(Lk)}")

            if Lk:
                all_frequent.update(Lk)
                prev_frequent = Lk
                k += 1
            else:
                break

        # 从频繁项集中生成规则
        rules = []
        for itemset, count_ab in all_frequent.items():
            if len(itemset) < 2:
                continue

            # 对所有 ≥2 的频繁项集，枚举所有可能的 → 右边拆分
            items = list(itemset)
            for r in range(1, len(items)):
                for ante_indices in combinations(range(len(items)), r):
                    ante = frozenset(items[i] for i in ante_indices)
                    cons = itemset - ante

                    # 计算指标
                    support_ab = count_ab / self.n_transactions
                    count_a = all_frequent.get(ante, 0)
                    count_b = all_frequent.get(cons, 0)

                    if count_a == 0:
                        continue
                    confidence = count_ab / count_a

                    if confidence < min_confidence:
                        continue

                    support_b = count_b / self.n_transactions if count_b > 0 else 0
                    lift = confidence / support_b if support_b > 0 else float("inf")

                    rules.append({
                        "antecedent": "{" + ", ".join(sorted(ante)) + "}",
                        "consequent": "{" + ", ".join(sorted(cons)) + "}",
                        "support_ab": round(support_ab, 4),
                        "confidence": round(confidence, 4),
                        "lift": round(lift, 2),
                        "count_ab": count_ab,
                        "count_a": count_a,
                        "count_b": count_b,
                    })

        rules_df = pd.DataFrame(rules)
        if len(rules_df) > 0:
            rules_df = rules_df.sort_values("lift", ascending=False)
            rules_df = rules_df.reset_index(drop=True)

        return rules_df

    def _generate_candidates(self, frequent_prev: dict, k: int) -> set:
        """
        从频繁 (k-1)-项集中生成候选 k-项集。

        拼接原则：两个 (k-1)-项集如果前 k-2 个元素相同，
        就可以拼接成一个 k-项集。
        """
        prev_itemsets = list(frequent_prev.keys())
        candidates = set()

        for i in range(len(prev_itemsets)):
            for j in range(i + 1, len(prev_itemsets)):
                a = sorted(prev_itemsets[i])
                b = sorted(prev_itemsets[j])

                # 前 k-2 个元素相同才能拼接
                if a[:k - 2] == b[:k - 2]:
                    candidates.add(frozenset(a + b))

        return candidates

    # ── Lift 计算 ──

    def compute_lift(self, support_ab: float, support_a: float,
                     support_b: float) -> float:
        """
        Lift(A → B) = P(B|A) / P(B) = P(A∩B) / (P(A) × P(B))

        > 1: A 和 B 正相关（做了 A 增加了做 B 的概率）
        = 1: A 和 B 独立（做不做 A 对 B 没影响）
        < 1: A 和 B 负相关（做了 A 反而降低了做 B 的概率）
        """
        if support_a == 0 or support_b == 0:
            return 0.0
        return round(support_ab / (support_a * support_b), 4)

    # ── 行为模式挖掘 ──

    def find_behavioral_patterns(self, events: pd.DataFrame,
                                  min_support: float = 0.05,
                                  min_confidence: float = 0.5) -> pd.DataFrame:
        """
        从事件流中挖掘高频行为共现规则。

        把每个用户的"事件类型集合"当成一笔"交易"，
        用 Apriori 找哪些事件经常一起发生。

        对应 PRD 的「情绪-科目-时段关联」场景：
        换成具体的用户行为就是 "使用功能X + 周末" → "升级付费" 这种规则。
        """
        # 按 user_id 聚合事件类型
        user_behaviors = events.groupby("user_id")["event_type"].apply(
            lambda x: sorted(set(x))
        ).tolist()

        print(f"User behavior sets: {len(user_behaviors)}")
        self.transactions = user_behaviors
        self.n_transactions = len(user_behaviors)
        return self.apriori(min_support=min_support, min_confidence=min_confidence)

    # ── 过滤高价值规则 ──

    def filter_interesting_rules(self, rules: pd.DataFrame,
                                  min_lift: float = 1.5,
                                  min_support: float = 0.01) -> pd.DataFrame:
        """
        从规则中筛选真正有意义的高 lift 规则。

        一个高 lift 但极低 support 的规则（比如只有 3 个用户适用）
        可能只是巧合，筛掉。
        """
        if len(rules) == 0:
            return rules
        return rules[(rules["lift"] >= min_lift) &
                     (rules["support_ab"] >= min_support)]

# ============================================================
#  主程序
# ============================================================
if __name__ == "__main__":
    import os
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # ══════════════════════════════════════════════════════════
    #  Part A: 相似度计算
    # ══════════════════════════════════════════════════════════
    print("=" * 60)
    print("PART A: Similarity Metrics")
    print("=" * 60)

    dq = DataQualityEngine()

    # 验收 1: Jaccard — 相同集合 → 1.0
    s1 = {1, 2, 3, 4, 5}
    s2 = {1, 2, 3, 4, 5}
    jac_same = dq.jaccard_similarity(s1, s2)
    print(f"\n[Check] Jaccard (identical sets): {jac_same} (expect 1.0)")

    # 验收 1: Jaccard — 无交集 → 0.0
    s3 = {1, 2, 3}
    s4 = {4, 5, 6}
    jac_diff = dq.jaccard_similarity(s3, s4)
    print(f"[Check] Jaccard (no overlap):   {jac_diff} (expect 0.0)")

    # 验收 1: Jaccard — 部分重叠
    s5 = {1, 2, 3, 4}
    s6 = {3, 4, 5, 6}
    jac_partial = dq.jaccard_similarity(s5, s6)
    print(f"[Check] Jaccard (partial):       {jac_partial} (expect ~0.333)")

    # 验收 2: 余弦相似度 — 相同向量 → 1.0
    v1 = np.array([1, 2, 3])
    v2 = np.array([1, 2, 3])
    cos_same = dq.cosine_similarity(v1, v2)
    print(f"\n[Check] Cosine (identical): {cos_same} (expect 1.0)")

    # 验收 2: 余弦相似度 — 正交 → 0.0
    v3 = np.array([1, 0, 0])
    v4 = np.array([0, 1, 0])
    cos_orth = dq.cosine_similarity(v3, v4)
    print(f"[Check] Cosine (orthogonal): {cos_orth} (expect 0.0)")

    # ══════════════════════════════════════════════════════════
    #  Part B: 数据校验 & 分层抽样
    # ══════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("PART B: Data Validation & Stratified Sampling")
    print("=" * 60)

    # 造一份"脏数据"
    np.random.seed(7)
    dirty_data = pd.DataFrame({
        "user_id": ["U001", "U002", "U003", "U004", "U005",
                    "U001", "U007", None, "U009", "U010"],  # U001 重复 + 一个 None
        "amount": [50, 200, -10, 500, 3000, 75, 400, 250, 99999, 100],  # 负数 + 超限
        "plan": ["paid", "free", "paid", "free", "paid",
                 "paid", "free", "paid", "free", "free"],
    })

    print("\nDirty data sample:")
    print(dirty_data.to_string())

    # 数据校验
    rules = {
        "user_id": {"not_null": True, "unique": True},
        "amount": {"not_null": True, "gte": 0, "lte": 10000},
    }
    violations = dq.validate_data_integrity(dirty_data, rules)
    print(f"\nIntegrity violations found: {len(violations)}")
    for _, row in violations.iterrows():
        print(f"  Column '{row['column']}': {row['rule']} → {row['violations']} violation(s)")

    # 冲突解决
    cleaned = dq.resolve_conflicts(dirty_data, key_cols=["user_id"], strategy="latest")
    print(f"\nAfter conflict resolution: {len(cleaned)} rows (was {len(dirty_data)})")

    # 验收 6: 分层抽样 — 每层误差 < 1%
    df_big = pd.DataFrame({
        "plan": ["paid"] * 300 + ["free"] * 700,
        "score": np.random.randint(1, 100, 1000),
    })
    sample = dq.stratified_sampling(df_big, strata_col="plan", sample_size=100)
    paid_in_sample = (sample["plan"] == "paid").sum()
    error = abs(paid_in_sample / 100 - 0.30)
    print(f"\n[Check] Stratified sampling error: {error:.2%}")
    print(f"  -> {'PASS' if error < 0.01 else 'NEEDS REVIEW'} (threshold: <1%)")

    # ══════════════════════════════════════════════════════════
    #  Part C: Apriori 关联规则（小规模验证）
    # ══════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("PART C: Apriori — Small Scale Verification")
    print("=" * 60)

    # 手工造 5 笔"交易"，用于验证算法正确性
    toy_transactions = [
        ["login", "feature_use", "payment"],
        ["login", "feature_use", "support"],
        ["login", "payment"],
        ["login", "feature_use", "payment"],
        ["feature_use", "support"],
    ]

    miner_small = AssociationRuleMiner(toy_transactions)
    rules_small = miner_small.apriori(min_support=0.3, min_confidence=0.5)

    print(f"\nToy dataset ({len(toy_transactions)} transactions):")
    for i, txn in enumerate(toy_transactions):
        print(f"  User {i+1}: {txn}")

    print(f"\nApriori rules found: {len(rules_small)}")
    if len(rules_small) > 0:
        print(rules_small.to_string(index=False))

    # 验收 3: 验证 login → payment
    # support(login)=4/5=0.8, support(payment)=3/5=0.6
    # support(login+payment)=3/5=0.6
    # confidence = 0.6/0.8 = 0.75
    # lift = 0.75/0.6 = 1.25
    login_payment_rules = rules_small[
        (rules_small["antecedent"].str.contains("login")) &
        (rules_small["consequent"].str.contains("payment"))
    ]
    if len(login_payment_rules) > 0:
        r = login_payment_rules.iloc[0]
        print(f"\n[Check] login → payment:")
        print(f"  Expected: support=0.6, confidence=0.75, lift=1.25")
        print(f"  Got:      support={r['support_ab']}, confidence={r['confidence']}, lift={r['lift']}")

    # 验收 4: 独立事件 → lift ≈ 1
    support_login = 4 / 5
    support_payment = 3 / 5
    support_both = 3 / 5
    lift_val = miner_small.compute_lift(support_both, support_login, support_payment)
    print(f"\n[Check] Lift for login + payment: {lift_val} (expect 1.25)")

    # 构造完全独立的事件对
    support_a = 0.3
    support_b = 0.5
    support_ab = 0.15  # 独立：0.3 × 0.5 = 0.15
    lift_independent = miner_small.compute_lift(support_ab, support_a, support_b)
    print(f"[Check] Lift for independent events: {lift_independent} (expect 1.0)")

    # ══════════════════════════════════════════════════════════
    #  Part D: 从 events.csv 挖掘真实行为模式
    # ══════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("PART D: Behavioral Pattern Mining (from events.csv)")
    print("=" * 60)

    try:
        import os
        df = pd.read_csv("events.csv")
        print(f"\nLoaded {len(df):,} events, {df['user_id'].nunique():,} users")

        miner = AssociationRuleMiner([])  # transactions 在 find_behavioral_patterns 里动态生成

        rules_df = miner.find_behavioral_patterns(
            df, min_support=0.05, min_confidence=0.5
        )

        print(f"\nTotal association rules found: {len(rules_df)}")

        if len(rules_df) > 0:
            # 筛选高 lift 规则
            interesting = miner.filter_interesting_rules(
                rules_df, min_lift=1.5, min_support=0.05
            )
            print(f"High-lift rules (lift ≥ 1.5, support ≥ 5%): {len(interesting)}")
            if len(interesting) > 0:
                print("\nTop rules:")
                print(interesting.head(15).to_string(index=False))
            else:
                print("  (No rules pass the high-lift filter)")

            # 所有规则按 lift 排序的 top 10
            print(f"\nTop 10 rules by lift:")
            print(rules_df.head(10).to_string(index=False))
        else:
            print("No rules found with current parameters.")

    except FileNotFoundError:
        print("\n[Warning] events.csv not found, skipping behavioral mining")

    # ══════════════════════════════════════════════════════════
    #  Part E: 数据去重演示
    # ══════════════════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("PART E: Duplicate Detection Demo")
    print("=" * 60)

    # 造一批有重复的数据
    demo_df = pd.DataFrame({
        "user_id": ["A", "B", "C", "A", "D", "E", "C"],
        "email": ["a@x.com", "b@x.com", "c@x.com", "a@x.com", "d@x.com", "e@x.com", "c@x.com"],
        "feature_a": [1, 2, 3, 1, 5, 6, 3],
        "feature_b": [10, 20, 30, 10, 50, 60, 30],
    })
    print("\nDemo data:")
    print(demo_df.to_string())

    dupes = dq.detect_duplicates(demo_df, key_cols=["user_id", "email"])
    print(f"\nExact duplicates found: {len(dupes)}")
    if len(dupes) > 0:
        print(dupes.to_string(index=False))

    print("\n" + "=" * 60)
    print("Module 6 complete")
    print("=" * 60)
    print("\nAll 6 modules finished! The SaaS Analytics Platform is complete.")