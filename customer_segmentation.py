# -*- coding: utf-8 -*-
"""
模块 3：客户智能分群与流失预测引擎
RFM / K-Means / DBSCAN / 逻辑回归 / 随机森林 / 完整评估
"""
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)

class CustomerSegmentation:
    """客户分群引擎"""

    def __init__(self, events: pd.DataFrame, reference_date: str = "2024-12-31"):
        self.events = events.copy()
        self.events["date"] = pd.to_datetime(self.events["timestamp"]).dt.date
        self.ref_date = pd.Timestamp(reference_date).date()
        self.user_features = None

    # ============================================================
    #  特征工程：从 events.csv 提取每个用户的行为特征
    # ============================================================

    def build_features(self) -> pd.DataFrame:
        df = self.events

        cutoff = self.ref_date - pd.Timedelta(days=90)
        recent = df[df["date"] >= cutoff]

        features = {}

        for uid, group in recent.groupby("user_id"):
            f = {}

            logins = group[group["event_type"] == "login"]
            if len(logins) > 0:
                last_login = logins["date"].max()
                f["recency_days"] = (self.ref_date - last_login).days
            else:
                f["recency_days"] = 999

            f["active_days"] = group[group["event_type"].isin(["login", "feature_use"])]["date"].nunique()

            payments = group[group["event_type"] == "payment"]
            if len(payments) > 0:
                amounts = payments["properties"].apply(
                    lambda x: eval(x)["amount"] if isinstance(x, str) else x["amount"]
                )
                f["total_spent"] = amounts.sum()
            else:
                f["total_spent"] = 0.0

            f["feature_uses"] = len(group[group["event_type"] == "feature_use"])
            f["support_tickets"] = len(group[group["event_type"] == "support_ticket"])

            # 修复：去掉 .date()，ref_date 已经是 date 对象，pd.Timedelta 可以直接运算
            recent_30 = group[group["date"] >= (self.ref_date - pd.Timedelta(days=30))]
            f["churned"] = 1 if len(recent_30) == 0 else 0

            signup_info = group[group["event_type"] == "signup"]
            if len(signup_info) > 0:
                plan_raw = signup_info.iloc[0]["properties"]
                plan = eval(plan_raw)["plan"] if isinstance(plan_raw, str) else plan_raw["plan"]
                f["is_paying"] = 1 if plan != "free" else 0
            else:
                f["is_paying"] = 0

            features[uid] = f

        self.user_features = pd.DataFrame.from_dict(features, orient="index")
        self.user_features.index.name = "user_id"
        print(f"特征表构建完成：{len(self.user_features)} 个用户 x {len(self.user_features.columns)} 个特征")
        return self.user_features

    # ============================================================
    #  安全分箱工具：自动处理大量重复值导致的 qcut 报错
    # ============================================================

    def _safe_qcut(self, series: pd.Series, q: int,
                   labels_ascending: bool = True) -> pd.Series:
        """
        安全的五档分箱。
        labels_ascending=True  → 标签 1,2,3,...（值越小越差）
        labels_ascending=False → 标签 n,n-1,...,1（值越大越差，用于 R 反转）
        """
        try:
            result = pd.qcut(series, q=q, labels=list(range(1, q + 1)),
                             duplicates="drop")
        except ValueError:
            # qcut 掉分位点后边界不够，退化为 retbins + cut
            _, bins = pd.qcut(series, q=q, duplicates="drop", retbins=True)
            n_labels = len(bins) - 1
            if labels_ascending:
                dynamic_labels = list(range(1, n_labels + 1))
            else:
                dynamic_labels = list(range(n_labels, 0, -1))
            result = pd.cut(series, bins=bins, labels=dynamic_labels,
                            include_lowest=True)
        return result.astype(int)

    # ============================================================
    #  3A-1：RFM 分析
    # ============================================================

    def rfm_analysis(self) -> pd.DataFrame:
        if self.user_features is None:
            self.build_features()

        df = self.user_features.copy()

        # R: recency 越小越好 → 反转后分箱，分数越高越好
        df["R_score"] = self._safe_qcut(
            -df["recency_days"], q=5, labels_ascending=False
        )
        # F: active_days 越多越好
        df["F_score"] = self._safe_qcut(
            df["active_days"], q=5, labels_ascending=True
        )
        # M: total_spent 越多越好
        df["M_score"] = self._safe_qcut(
            df["total_spent"], q=5, labels_ascending=True
        )

        df["RFM_score"] = (
            df["R_score"].astype(str)
            + df["F_score"].astype(str)
            + df["M_score"].astype(str)
        ).astype(int)

        return df[[
            "recency_days", "active_days", "total_spent",
            "R_score", "F_score", "M_score", "RFM_score", "churned"
        ]].sort_values("RFM_score", ascending=False)

    # ============================================================
    #  3A-2：K-Means 聚类
    # ============================================================

    def kmeans_cluster(self, n_clusters: int = 4) -> dict:
        if self.user_features is None:
            self.build_features()

        cluster_cols = ["recency_days", "active_days", "total_spent",
                        "feature_uses", "support_tickets"]
        X = self.user_features[cluster_cols].copy()

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        inertias = []
        sil_scores = []
        k_range = range(2, 11)

        for k in k_range:
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = km.fit_predict(X_scaled)
            inertias.append(km.inertia_)
            sil_scores.append(silhouette_score(X_scaled, labels))

        km_final = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = km_final.fit_predict(X_scaled)

        self.user_features["cluster"] = cluster_labels
        profiles = self.user_features.groupby("cluster")[cluster_cols].mean().round(1)
        profiles["size"] = self.user_features.groupby("cluster").size()
        profiles["churn_rate"] = self.user_features.groupby("cluster")["churned"].mean().round(3)

        return {
            "k_range": list(k_range),
            "inertias": inertias,
            "silhouette_scores": sil_scores,
            "best_k_silhouette": k_range[np.argmax(sil_scores)],
            "labels": cluster_labels,
            "profiles": profiles,
        }

    # ============================================================
    #  3A-3：DBSCAN 密度聚类
    # ============================================================

    def dbscan_cluster(self, eps: float = 0.8, min_samples: int = 10) -> dict:
        if self.user_features is None:
            self.build_features()

        cluster_cols = ["recency_days", "active_days", "total_spent",
                        "feature_uses", "support_tickets"]
        X = self.user_features[cluster_cols].copy()

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        db = DBSCAN(eps=eps, min_samples=min_samples)
        labels = db.fit_predict(X_scaled)

        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = list(labels).count(-1)

        self.user_features["dbscan_label"] = labels

        profiles = self.user_features.groupby("dbscan_label")[cluster_cols].mean().round(1)
        profiles["size"] = self.user_features.groupby("dbscan_label").size()

        return {
            "n_clusters": n_clusters,
            "n_noise": n_noise,
            "noise_ratio": round(n_noise / len(labels), 3),
            "labels": labels,
            "profiles": profiles,
        }

    # ============================================================
    #  可视化
    # ============================================================

    def plot_segmentation(self, kmeans_result: dict, save_path: str = None):
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))

        ax1 = axes[0]
        ax1.plot(kmeans_result["k_range"], kmeans_result["inertias"], "bo-", markersize=6)
        ax1.set_xlabel("K")
        ax1.set_ylabel("Inertia")
        ax1.set_title("Elbow Method")
        ax1.grid(True, alpha=0.3)

        ax2 = axes[1]
        ax2.plot(kmeans_result["k_range"], kmeans_result["silhouette_scores"], "go-", markersize=6)
        best_k = kmeans_result["best_k_silhouette"]
        ax2.axvline(x=best_k, color="red", linestyle="--", alpha=0.5,
                    label=f"Best K={best_k}")
        ax2.set_xlabel("K")
        ax2.set_ylabel("Silhouette Score")
        ax2.set_title("Silhouette")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        ax3 = axes[2]
        cluster_cols = ["recency_days", "active_days", "total_spent",
                        "feature_uses", "support_tickets"]
        X = self.user_features[cluster_cols]
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        labels = kmeans_result["labels"]

        scatter = ax3.scatter(X_scaled[:, 0], X_scaled[:, 1],
                              c=labels, cmap="viridis", alpha=0.5, s=15)
        ax3.set_xlabel("Recency (standardized)")
        ax3.set_ylabel("Active Days (standardized)")
        ax3.set_title(f"K-Means (K={len(set(labels))})")
        plt.colorbar(scatter, ax=ax3, label="Cluster")

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"chart saved: {save_path}")
        plt.show()

class ChurnPredictor:
    """流失预测引擎"""

    def __init__(self, features: pd.DataFrame):
        self.features = features.copy()
        self.X_train = self.X_test = None
        self.y_train = self.y_test = None
        self.scaler = StandardScaler()
        self.lr_model = None
        self.rf_model = None

    def prepare_data(self, test_size: float = 0.2):
        exclude = ["churned", "cluster", "dbscan_label",
                   "R_score", "F_score", "M_score", "RFM_score"]
        feature_cols = [c for c in self.features.columns if c not in exclude]

        X = self.features[feature_cols].fillna(0)
        y = self.features["churned"]

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )

        self.X_train = pd.DataFrame(
            self.scaler.fit_transform(self.X_train),
            columns=feature_cols,
            index=self.X_train.index
        )
        self.X_test = pd.DataFrame(
            self.scaler.transform(self.X_test),
            columns=feature_cols,
            index=self.X_test.index
        )

        print(f"train: {len(self.X_train)} samples | test: {len(self.X_test)} samples")
        print(f"churn rate: train {self.y_train.mean():.1%} | test {self.y_test.mean():.1%}")

    def train_logistic_regression(self) -> dict:
        self.lr_model = LogisticRegression(max_iter=1000, random_state=42)
        self.lr_model.fit(self.X_train, self.y_train)

        y_pred = self.lr_model.predict(self.X_test)
        y_prob = self.lr_model.predict_proba(self.X_test)[:, 1]

        report = classification_report(self.y_test, y_pred, output_dict=True)
        cm = confusion_matrix(self.y_test, y_pred)
        auc = roc_auc_score(self.y_test, y_prob)

        importance = pd.Series(
            np.abs(self.lr_model.coef_[0]),
            index=self.X_train.columns
        ).sort_values(ascending=False)

        print(f"\n=== Logistic Regression ===")
        print(f"AUC: {auc:.4f}")
        print(f"Accuracy: {report['accuracy']:.4f}")
        print(f"Precision (churn): {report['1']['precision']:.4f}")
        print(f"Recall (churn): {report['1']['recall']:.4f}")
        print(f"F1 (churn): {report['1']['f1-score']:.4f}")
        print(f"\nConfusion Matrix:\n{cm}")
        print(f"\nTop 5 Features:")
        for feat, imp in importance.head(5).items():
            print(f"  {feat}: {imp:.4f}")

        return {
            "model": "Logistic Regression",
            "auc": auc,
            "report": report,
            "confusion_matrix": cm,
            "feature_importance": importance,
        }

    def train_random_forest(self, n_estimators: int = 100) -> dict:
        self.rf_model = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=8,
            random_state=42, n_jobs=-1
        )
        self.rf_model.fit(self.X_train, self.y_train)

        y_pred = self.rf_model.predict(self.X_test)
        y_prob = self.rf_model.predict_proba(self.X_test)[:, 1]

        report = classification_report(self.y_test, y_pred, output_dict=True)
        cm = confusion_matrix(self.y_test, y_pred)
        auc = roc_auc_score(self.y_test, y_prob)

        importance = pd.Series(
            self.rf_model.feature_importances_,
            index=self.X_train.columns
        ).sort_values(ascending=False)

        print(f"\n=== Random Forest ===")
        print(f"AUC: {auc:.4f}")
        print(f"Accuracy: {report['accuracy']:.4f}")
        print(f"Precision (churn): {report['1']['precision']:.4f}")
        print(f"Recall (churn): {report['1']['recall']:.4f}")
        print(f"F1 (churn): {report['1']['f1-score']:.4f}")
        print(f"\nConfusion Matrix:\n{cm}")
        print(f"\nTop 5 Features:")
        for feat, imp in importance.head(5).items():
            print(f"  {feat}: {imp:.4f}")

        return {
            "model": "Random Forest",
            "auc": auc,
            "report": report,
            "confusion_matrix": cm,
            "feature_importance": importance,
        }

    def plot_roc_comparison(self, save_path: str = None):
        if self.lr_model is None or self.rf_model is None:
            print("please train both models first")
            return

        fig, ax = plt.subplots(figsize=(8, 6))

        for model, name, color in [
            (self.lr_model, "Logistic Regression", "#4C72B0"),
            (self.rf_model, "Random Forest", "#55A868"),
        ]:
            y_prob = model.predict_proba(self.X_test)[:, 1]
            fpr, tpr, _ = roc_curve(self.y_test, y_prob)
            auc = roc_auc_score(self.y_test, y_prob)
            ax.plot(fpr, tpr, color=color, linewidth=2, label=f"{name} (AUC={auc:.3f})")

        ax.plot([0, 1], [0, 1], "k--", alpha=0.3, label="Random (AUC=0.5)")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate (Recall)")
        ax.set_title("ROC Curve Comparison")
        ax.legend()
        ax.grid(True, alpha=0.3)

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"ROC chart saved: {save_path}")
        plt.show()

# ============================================================
#  主程序
# ============================================================
if __name__ == "__main__":
    print("loading events.csv ...")
    import os
    df = pd.read_csv("events.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    print(f"loaded {len(df):,} events\n")

    # ── 1. 特征工程 ──
    print("=" * 60)
    print("1. Feature Engineering")
    print("=" * 60)
    seg = CustomerSegmentation(df, reference_date="2024-12-31")
    features = seg.build_features()
    print(features.describe().round(2).to_string())

    # ── 2. RFM ──
    print("\n" + "=" * 60)
    print("2. RFM Analysis (Top 10 + Bottom 10)")
    print("=" * 60)
    rfm = seg.rfm_analysis()
    print("\n=== RFM TOP 10 ===")
    print(rfm.head(10).to_string())
    print(f"\n=== RFM BOTTOM 10 ===")
    print(rfm.tail(10).to_string())

    # ── 3. K-Means ──
    print("\n" + "=" * 60)
    print("3. K-Means (K=4)")
    print("=" * 60)
    km_result = seg.kmeans_cluster(n_clusters=4)
    print(f"\nElbow data:")
    for k, inertia in zip(km_result["k_range"], km_result["inertias"]):
        print(f"  K={k}: inertia={inertia:.1f}")
    print(f"\nBest K (silhouette): {km_result['best_k_silhouette']}")
    print(f"\nCluster profiles:")
    print(km_result["profiles"].to_string())

    # ── 4. DBSCAN ──
    print("\n" + "=" * 60)
    print("4. DBSCAN")
    print("=" * 60)
    db_result = seg.dbscan_cluster(eps=0.8, min_samples=10)
    print(f"clusters found: {db_result['n_clusters']}, noise ratio: {db_result['noise_ratio']:.1%}")
    print(f"\nCluster profiles:")
    print(db_result["profiles"].to_string())

    # ── 5. Churn Prediction ──
    print("\n" + "=" * 60)
    print("5. Churn Prediction")
    print("=" * 60)
    cp = ChurnPredictor(features)
    cp.prepare_data(test_size=0.2)

    lr_result = cp.train_logistic_regression()
    rf_result = cp.train_random_forest(n_estimators=100)

    # ── 6. Compare ──
    print("\n" + "=" * 60)
    print("6. Model Comparison")
    print("=" * 60)
    print(f"Logistic Regression AUC: {lr_result['auc']:.4f}")
    print(f"Random Forest AUC:       {rf_result['auc']:.4f}")
    winner = "Logistic Regression" if lr_result["auc"] >= rf_result["auc"] else "Random Forest"
    print(f"-> Winner: {winner}")

    # ── 7. Plots ──
    base_dir = os.path.dirname(os.path.abspath(__file__))
    seg.plot_segmentation(km_result, save_path=f"{base_dir}\\segmentation.png")
    cp.plot_roc_comparison(save_path=f"{base_dir}\\roc_curve.png")

    print("\n" + "=" * 60)
    print("Module 3 complete")
    print("=" * 60)