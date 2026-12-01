# 基于贝叶斯网络与 ID3 决策树的疾病辅助诊断知识表达系统

> 人工智能导论（第 4 章：知识表达与推理）课程实验项目  
> **教学声明**：本项目所有模型与实验结果仅用于知识表达与概率推理算法教学研究，不构成任何医疗建议或临床决策依据。

## 1. 项目简介

本项目基于课程知识表达教程与 **DDXPlus** 临床诊断数据集（含课程 5 疾病呼吸系统子集 `data/ddxplus.js` 以及完整 49 种疾病原始数据集 `ddxplus-raw/`），从零实现了两套可解释的医疗知识表达与推理系统：

1. **贝叶斯网络（Bayesian Network）**：采用 Laplace 平滑最大似然估计构建条件概率表（CPT），并通过**变量消元精确推理（Variable Elimination：`restrict` → `multiply` → `sum_out`）**支持任意缺失/未观测证据下的动态后验计算。
2. **ID3 决策树（Decision Tree）**：基于香农熵与信息增益递归构建离散决策树，支持 `max_depth` 与 `min_leaf` 预剪枝、未知特征回退机制（Fallback），以及可读的 `IF–THEN` 符号规则自动提取。

在此基础上，项目进一步拓展至 **完整 DDXPlus 数据集（1,025,602 条训练病例、49 种疾病、208 项二值临床证据）**，选取与教程完全不同的病例 **`full-test-0`（胃食管反流病 GERD，49 岁女性，首发主诉咳嗽）** 与交叉验证病例 **`full-test-7`（自发性气胸，97 岁男性）**，完整演示了封闭世界 5 疾病模型与开放 49 疾病网络之间的推理差异与多阶段信念演化过程。

## 2. 目录结构

```text
├── data/
│   └── ddxplus.js                  # 课程 5 疾病呼吸系统子集（train=4,000 / test=1,000）
├── ddxplus-raw/
│   ├── extract.py                  # 从官方数据抽取课程子集的脚本
│   ├── release_conditions.json     # 49 种疾病的 ICD-10 编码与严重度元数据
│   ├── release_evidences.json      # 223 项临床症状/既往史元数据
│   └── (*.csv 因单文件超过 GitHub 限制由 .gitignore 排除)
├── python-lab/
│   ├── data.py                     # 课程子集解码与年龄离散化模块
│   ├── bayes.py                    # 贝叶斯网络 CPT 估计与变量消元推理引擎
│   ├── tree.py                     # ID3 决策树构建、回退预测与规则提取模块
│   ├── run.py                      # 课程标准 CLI 实验入口与 HTML 报告生成
│   ├── full_ddxplus.py             # 完整 49 疾病数据集知识推导与评估扩展模块
│   ├── make_figures.py             # 实验可视化图表与 Playground 截图生成脚本
│   └── test_lab.py                 # 13 项自动化单元测试与集成校验套件
├── outputs/
│   ├── report.html / missing.html / evaluation.html
│   ├── full_case_report.html       # 完整 49 疾病知识推导可视化报告
│   ├── case156*.json / full_case_study.json
│   ├── figures/                    # 实验定量分析图表（图 1 ~ 图 5）
│   └── screenshots/                # 交互 Playground 与本地运行截图
└── docs/
    ├── 实验报告_基于贝叶斯网络与决策树的疾病诊断系统.md
    └── 实验报告_基于贝叶斯网络与决策树的疾病诊断系统.docx
```

## 3. 快速运行与校验

```bash
# 1. 运行课程基础实验（病例 test-156 + 1,000 例留出集评估）
python python-lab/run.py --case 156 --evaluate --html outputs/evaluation.html

# 2. 运行缺失证据对比实验（隐藏 COPD 史 E_123，观察变量消元与决策树回退）
python python-lab/run.py --case 156 --hide E_123 --html outputs/missing.html

# 3. 运行完整 DDXPlus（49 疾病、102 万训练例）病例知识推导与均衡测试集评估
# （需在 ddxplus-raw/ 下放置官方 train.csv 与 test.csv）
python python-lab/full_ddxplus.py

# 4. 运行自动化单元测试与端到端一致性校验（13 项测试）
python python-lab/test_lab.py
```

## 4. 核心实验结果一览

| 实验数据集 | 模型 / 配置 | 准确率 | 模型规模 / 备注 |
| :--- | :--- | :---: | :--- |
| 课程 5 疾病子集 (`test=1,000`) | 贝叶斯网络（Laplace $\alpha=1.0$） | **97.80%** | 17 节点星型拓扑 |
| 课程 5 疾病子集 (`test=1,000`) | 预剪枝 ID3 (`max_depth=4, min_leaf=8`) | 85.80% | 17 节点 / 9 叶 / 深度 4 |
| 课程 5 疾病子集 (`test=1,000`) | 未设预剪枝限制 ID3 (`min_leaf=1`) | 96.50% | 334 节点 / 180 叶 / 深度 18 |
| 完整 DDXPlus (`49 疾病, n=4,836`) | 完整 49 疾病贝叶斯网络 | **99.09%** | Top-3 / Top-5 均达 **100.00%** |
| 完整 DDXPlus (`49 疾病, n=4,836`) | ID3 浅层树 (`max_depth=6, min_leaf=8`) | 49.50% | 93 节点 / 49 叶 / 深度 6 |
| 完整 DDXPlus (`49 疾病, n=4,836`) | ID3 中等深度树 (`max_depth=12, min_leaf=3`) | 85.13% | 433 节点 / 223 叶 / 深度 12 |
| 完整 DDXPlus (`49 疾病, n=4,836`) | ID3 未预剪枝树 (`min_leaf=1`) | 94.46% | 1,021 节点 / 530 叶 / 深度 29 |
