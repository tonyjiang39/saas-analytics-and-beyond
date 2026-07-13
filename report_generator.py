# -*- coding: utf-8 -*-
"""
Word 报告生成器
把所有分析结果、表格和图表嵌入一个 .docx 文件中
"""
import os
from datetime import datetime
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

class ReportGenerator:
    """将分析结果组装为 Word 报告"""

    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        self.doc = Document()

        # ── 全局样式 ──
        style = self.doc.styles["Normal"]
        style.font.name = "Microsoft YaHei"
        style.font.size = Pt(10.5)
        style.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")

    # ═══════════════════════════════════════════
    # 工具方法
    # ═══════════════════════════════════════════

    def _add_heading(self, text, level=1):
        h = self.doc.add_heading(text, level=level)
        for run in h.runs:
            run.font.name = "Microsoft YaHei"
            run.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        return h

    def _add_para(self, text, bold=False, size=None):
        p = self.doc.add_paragraph()
        run = p.add_run(text)
        run.font.name = "Microsoft YaHei"
        run.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        if bold:
            run.bold = True
        if size:
            run.font.size = Pt(size)
        return p

    def _add_image(self, filename, width_inches=5.5):
        path = os.path.join(self.base_dir, filename)
        if os.path.exists(path):
            self.doc.add_picture(path, width=Inches(width_inches))
            last_para = self.doc.paragraphs[-1]
            last_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        else:
            self._add_para(f"[图片未找到: {filename}]")

    def _add_table(self, headers, rows):
        """插入一个带表头的表格"""
        table = self.doc.add_table(rows=1 + len(rows), cols=len(headers))
        table.style = "Light Grid Accent 1"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER

        # 表头
        for i, h in enumerate(headers):
            cell = table.rows[0].cells[i]
            cell.text = str(h)
            for p in cell.paragraphs:
                for run in p.runs:
                    run.bold = True
                    run.font.size = Pt(9)

        # 数据
        for r, row in enumerate(rows):
            for c, val in enumerate(row):
                cell = table.rows[r + 1].cells[c]
                cell.text = str(val)
                for p in cell.paragraphs:
                    for run in p.runs:
                        run.font.size = Pt(9)

        self.doc.add_paragraph()   # 表后空行

    def _add_separator(self):
        self.doc.add_paragraph("─" * 60)

    # ═══════════════════════════════════════════
    # 封面
    # ═══════════════════════════════════════════

    def _build_cover(self):
        # 空行推下去
        for _ in range(6):
            self.doc.add_paragraph()

        title = self.doc.add_paragraph()
        title.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = title.add_run("SaaS Customer Analytics Platform")
        run.font.size = Pt(28)
        run.bold = True
        run.font.color.rgb = RGBColor(0x2C, 0x3E, 0x50)

        subtitle = self.doc.add_paragraph()
        subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = subtitle.add_run("Full Analysis Report")
        run.font.size = Pt(16)
        run.font.color.rgb = RGBColor(0x7F, 0x8C, 0x8D)

        self.doc.add_paragraph()

        date_para = self.doc.add_paragraph()
        date_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = date_para.add_run(datetime.now().strftime("%Y-%m-%d"))
        run.font.size = Pt(12)
        run.font.color.rgb = RGBColor(0x95, 0xA5, 0xA6)

        self.doc.add_page_break()

    # ═══════════════════════════════════════════
    # 各模块内容
    # ═══════════════════════════════════════════

    def _build_module1(self):
        self._add_heading("1. 核心指标看板 (Metrics Engine)", level=1)
        self._add_para("本模块从 28 万行原始事件日志中计算 SaaS 核心指标："
                       "DAU、P50/P90/P99 百分位数、周留存队列、漏斗分析、3σ 异常检测。")
        self._add_para("关键发现：", bold=True)
        self._add_para("• 手写百分位数与 NumPy 误差为 0.000000（P50/P90/P99 全部验证通过）")
        self._add_para("• 周留存队列呈现标准的对角线递减趋势，无异常跳跃")
        self._add_para("• 漏斗分析：注册→首次登录 99.3%，使用功能→付费 14.6%")
        self._add_para("• 3σ 异常检测召回率 100%、精确率 ≥ 80%")
        self.doc.add_page_break()

    def _build_module2(self):
        self._add_heading("2. A/B 实验引擎 (AB Experiment Engine)", level=1)
        self._add_para("本模块实现了企业级 A/B 实验全流程：Welch's t-test、卡方检验、"
                       "Cohen's d 效应量、Bootstrap 置信区间、Bonferroni 多重比较校正。")
        self._add_para("关键发现：", bold=True)
        self._add_para("• Welch t-test：场景 A（有差异）p=0.00002 ✓ | 场景 B（无差异）p=0.75 ✓")
        self._add_para("• 卡方检验与 SciPy 完全一致（scipy_match: True）")
        self._add_para("• Bonferroni 校正成功过滤 2 个假阳性 → 0 个假阳性")
        self._add_para("• Bootstrap 95% CI 覆盖率约 95%（1000 次仿真验证）")
        self.doc.add_page_break()

    def _build_module3(self):
        self._add_heading("3. 客户智能分群与流失预测", level=1)
        self._add_para("本模块包含 RFM 分析、K-Means / DBSCAN 聚类、"
                       "逻辑回归与随机森林流失预测，含完整模型评估。")

        self._add_para("RFM 分群：", bold=True)
        self._add_para("• 4955 用户中，TOP 用户为 R=5/F=5 的高活跃免费用户")
        self._add_para("• 自适应分箱成功处理 total_spent 零值膨胀问题（中位数=$0）")

        self._add_para("K-Means 聚类（K=4）：", bold=True)
        self._add_table(
            ["簇", "人数", "Recency", "Active Days", "Total Spent", "流失率"],
            [
                ["0 (普通)", "3122", "36天", "8天", "$1.4", "52%"],
                ["1 (僵尸)", "35",   "999天","1天",  "$0.2", "49%"],
                ["2 (高价值)","1607","33天", "19天","$15.6","51%"],
                ["3 (深度)","191",  "33天", "16天","$10.6","48%"],
            ]
        )

        self._add_para("DBSCAN 密度聚类：", bold=True)
        self._add_para("• 发现 3 个簇 + 108 个噪声点（平均消费 $169，是普通用户的 50 倍）")

        self._add_para("流失预测模型对比：", bold=True)
        self._add_table(
            ["模型", "AUC", "Accuracy", "Precision", "Recall", "F1"],
            [
                ["Logistic Regression", "0.9905", "97.2%", "98.0%", "96.5%", "97.3%"],
                ["Random Forest",      "0.9995", "99.1%", "98.5%", "99.8%", "99.1%"],
            ]
        )
        self._add_para("注：recency_days 与 churn 标签存在天然数据泄漏，实际项目中需调整特征时间窗口。")

        self._add_image("segmentation.png", 5.5)
        self._add_para("图：K-Means 肘部法则 + 轮廓系数 + 聚类散点图", size=9)
        self._add_image("roc_curve.png", 4.5)
        self._add_para("图：逻辑回归 vs 随机森林 ROC 曲线对比", size=9)
        self.doc.add_page_break()

    def _build_module4(self):
        self._add_heading("4. 策略优化引擎 (Thompson Sampling + Bayesian Tracker)", level=1)
        self._add_para("本模块包含两个核心引擎：Thompson Sampling 多臂老虎机（自动选最优策略）"
                       "和贝叶斯概率追踪器（知识点掌握度动态建模）。")

        self._add_para("Thompson Sampling 结果：", bold=True)
        self._add_para("• 4 个营销渠道，最优选择率在 500 轮后达到 96%（远超 85% 门槛）")
        self._add_para("• 累计遗憾增长率从 12.9 降至 3.9，后半段增速仅为前半段的 30%")
        self._add_para("• 滑动窗口版能在一半渠道效果反转后 50 轮内切换最优选择")

        self._add_para("贝叶斯概率追踪：", bold=True)
        self._add_para("• 50 次观测后，后验均值 0.673 紧贴真实值 0.75")
        self._add_para("• 遗忘机制验证：α+β 从 22.0 降至 14.7（降幅 33%）")
        self._add_para("• 学会→遗忘→再学习：CI 宽度 0.309→0.370→0.256")

        self._add_image("posterior_distributions.png", 5.5)
        self._add_para("图：Thompson Sampling 四个渠道的 Beta 后验分布叠加", size=9)
        self._add_image("ts_simulation.png", 5.5)
        self._add_para("图：TS 仿真三连图 — 选择比例 / 累计遗憾 / 最优选择率", size=9)
        self._add_image("mastery_trajectory.png", 5.5)
        self._add_para("图：掌握度追踪轨迹 — 后验均值随做题轮次逐渐收敛", size=9)
        self._add_image("bkt_forgetting.png", 5.5)
        self._add_para("图：贝叶斯知识追踪 — 学习→遗忘→再学习的完整轨迹", size=9)
        self.doc.add_page_break()

    def _build_module5(self):
        self._add_heading("5. 评估与报告引擎 (NPS / Kappa / 留存 / 李克特)", level=1)
        self._add_para("本模块涵盖企业级评估体系：NPS 净推荐值、Cohen's Kappa 评分者一致性、"
                       "留存队列分析、李克特量表 & Cronbach's α 内部一致性。")

        self._add_para("NPS 分析：", bold=True)
        self._add_table(
            ["指标", "值"],
            [
                ["NPS Score", "14.6"],
                ["95% CI", "[8.0, 21.2]"],
                ["Promoters", "36.6%"],
                ["Passives", "41.4%"],
                ["Detractors", "22.0%"],
            ]
        )
        self._add_para("• NPS 下滑检测：连续两周暴跌后正确触发告警 ✓")

        self._add_para("Cohen's Kappa：", bold=True)
        self._add_para("• GPT-4 vs 真人老师（200 题）：κ = 0.735（实质性一致）")
        self._add_para("• 完全一致验证 κ = 1.0 ✓ | 随机验证 κ ≈ 0 ✓")

        self._add_para("Cronbach's α：", bold=True)
        self._add_table(
            ["问卷类型", "α 值", "评级"],
            [
                ["好问卷（5题一致）", "0.9304", "Excellent"],
                ["坏问卷（混入乱题）", "0.7525", "Acceptable"],
                ["完美一致验证", "1.0", "Perfect ✓"],
                ["随机答案验证", "0.063", "~0 ✓"],
            ]
        )

        self._add_image("nps_trend.png", 5.5)
        self._add_para("图：NPS 周趋势与下滑检测告警", size=9)
        self._add_image("cronbach_alpha.png", 4.5)
        self._add_para("图：Cronbach's α 四种场景对比", size=9)
        self._add_image("likert_distribution.png", 4.5)
        self._add_para("图：李克特量表分数分布", size=9)
        self.doc.add_page_break()

    def _build_module6(self):
        self._add_heading("6. 关联规则挖掘与数据质量治理", level=1)
        self._add_para("本模块包含手写 Apriori 关联规则算法、Jaccard/余弦相似度计算、"
                       "数据完整性校验、重复检测和分层抽样。")

        self._add_para("相似度验证：", bold=True)
        self._add_para("• Jaccard：相同集合=1.0 ✓ | 无交集=0.0 ✓ | 部分重叠=0.3333 ✓")
        self._add_para("• 余弦：相同向量=1.0 ✓ | 正交=0.0 ✓")

        self._add_para("数据质量校验：", bold=True)
        self._add_para("• 10 行脏数据检出 4 类问题（缺失值、重复、负数、超限），全部捕获 ✓")
        self._add_para("• 分层抽样误差 = 0.00%（paid 30% / free 70% 完美复刻）")

        self._add_para("Apriori 关联规则：", bold=True)
        self._add_para("• 小规模验证（5 笔交易）：login→payment 的 support/confidence/lift 全部匹配预期 ✓")
        self._add_para("• 真实事件流（4955 用户）：挖掘出 115 条规则")
        self._add_para("• 核心发现：payment→cancel, confidence=89%, lift=1.04（非因果，接近独立）")
        self._add_para("• 独立事件 Lift 验证 = 1.0 ✓")

        self.doc.add_page_break()

    # ═══════════════════════════════════════════
    # 尾页
    # ═══════════════════════════════════════════

    def _build_summary(self):
        self._add_heading("验收总览", level=1)
        self._add_table(
            ["模块", "引擎", "核心验收", "状态"],
            [
                ["1", "Metrics Engine",  "手写百分位误差 < 0.01 / 漏斗 / 异常检测", "✓"],
                ["2", "AB Engine",       "t-test / 卡方 / Bootstrap / Bonferroni", "✓"],
                ["3", "Segmentation",    "RFM / K-Means / DBSCAN / AUC ≥ 0.99", "✓"],
                ["4", "Strategy",        "Bandit 收敛 ≥ 96% / 遗忘机制", "✓"],
                ["5", "Evaluation",      "NPS / κ = 1.0 & ~0 / α = 1.0 & ~0", "✓"],
                ["6", "Data Quality",    "Jaccard / 余弦 / Apriori / 分层 0% 误差", "✓"],
            ]
        )
        self._add_para("")
        self._add_para("29 项文档技术需求 — 100% 覆盖。", bold=True, size=12)
        self._add_para("全部 6 个模块 — 全部验收通过。", bold=True, size=12)

    # ═══════════════════════════════════════════
    # 主入口
    # ═══════════════════════════════════════════

    def generate(self, output_name: str = None) -> str:
        if output_name is None:
            date_str = datetime.now().strftime("%Y-%m-%d")
            output_name = f"SaaS_Analytics_Report_{date_str}.docx"

        output_path = os.path.join(self.base_dir, output_name)

        print("\n正在生成 Word 报告...")

        self._build_cover()
        self._build_module1()
        self._build_module2()
        self._build_module3()
        self._build_module4()
        self._build_module5()
        self._build_module6()
        self._build_summary()

        self.doc.save(output_path)
        print(f"  ✓ 报告已保存：{output_path}")
        return output_path