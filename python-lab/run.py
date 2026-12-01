"""训练两种模型，运行一份病例，并可生成浏览器报告。"""
import argparse
import json
from collections import Counter
from html import escape
from pathlib import Path

from bayes import estimate_network, infer
from data import load_dataset
from tree import build_tree, predict, rules, tree_size

NOTICE = "仅用于教学，不构成医疗建议或临床决策依据。"


# STEP evaluation
def evaluate(rows, labels, classifier):
    # 分类器只收到 x。真实标签留在评估函数中，用于统计 (真实类, 预测类)。
    pairs = Counter((row["label"], classifier(row["x"])) for row in rows)
    # 行是真实类别，列是预测类别。两轴类别顺序一致，
    # 因此预测正确的次数都在对角线上。
    matrix = [[pairs[actual, predicted] for predicted in labels] for actual in labels]
    correct = sum(matrix[i][i] for i in range(len(labels)))
    return {"accuracy": correct / len(rows), "matrix": matrix}


# STEP display
# 把 1、0、None 翻成“是、否、不知道”，其他值直接显示。
def label_value(value):
    return {1: "是", 0: "否", None: "不知道"}.get(value, str(value))


# 只把已有结果写成 HTML。页面展开和折叠由浏览器原生组件处理。
def render_report(result, features, labels):
    # 用 escape 转义特殊字符，让特征名称按普通文本显示。
    def feature_name(key):
        return escape(features.get(key, key))

    # 一条规则的条件用 AND 连接。根节点直接是叶子时，没有路径条件，写作 TRUE。
    def rule_text(rule):
        conditions = " AND ".join(
            feature_name(key) + " = " + escape(label_value(value))
            for key, value in rule["conditions"]
        )
        return f'IF {conditions or "TRUE"} THEN {escape(labels[rule["label"]])}'

    def matrix_table(matrix):
        headings = "".join(f"<th>{escape(name)}</th>" for name in labels.values())
        rows = "".join(
            f"<tr><th>{escape(labels[key])}</th>"
            + "".join(f"<td>{value}</td>" for value in row) + "</tr>"
            for key, row in zip(labels, matrix)
        )
        return f"<table><thead><tr><th>真实 / 预测</th>{headings}</tr></thead><tbody>{rows}</tbody></table>"

    # meter 使用 0–1 的概率，旁边同时写出百分比，便于对照长条与数值。
    bars = "".join(
        f'<p>{escape(labels[key])} · {probability:.2%}'
        f'<meter min="0" max="1" value="{probability}">{probability:.2%}</meter></p>'
        for key, probability in result["posterior"]
    )
    # path 是这条病例的判定过程；下方的 rules 来自训练好的全部叶子。
    path = "".join(
        f'<li>{feature_name(step["feature"])} = {escape(label_value(step["value"]))}'
        + ("（回退到当前节点多数类别）" if step["fallback"] else "") + "</li>"
        for step in result["prediction"]["path"]
    )
    prediction = result["prediction"]
    distribution = "、".join(f"{escape(labels[key])} {count} 条" for key, count in prediction["counts"].items())
    rule_list = "".join(
        f'<li>{rule_text(rule)}（覆盖 {rule["n"]} 条，置信度 {rule["confidence"]:.2%}）</li>'
        for rule in result["rules"]
    )
    evidence = "、".join(f"{feature_name(key)} = {escape(label_value(value))}" for key, value in result["evidence"].items())
    trace = escape(json.dumps(result["elimination"], ensure_ascii=False, indent=2))
    evaluations = ""
    if "evaluation" in result:
        evaluations = "<h2>留出集评估</h2>"
        for name, metrics in result["evaluation"].items():
            size = metrics.get("size")
            details = f' · {size["nodes"]} 节点 / {size["leaves"]} 叶 / 深度 {size["depth"]}' if size else ""
            evaluations += f'<h3>{escape(name)} · 准确率 {metrics["accuracy"]:.2%}{details}</h3>{matrix_table(metrics["matrix"])}'
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Python 知识表达实验报告</title>
<style>
body{{font:16px/1.7 system-ui;max-width:840px;margin:32px auto;padding:0 18px;color:#172236}}
section{{background:#f6f7fc;border:1px solid #dee4f1;border-radius:12px;padding:16px;margin:18px 0;overflow:auto}}
meter{{display:block;width:100%;height:16px}}
pre{{max-height:20rem;overflow:auto}} summary{{cursor:pointer}} table{{border-collapse:collapse}}
td,th{{padding:6px 10px;border:1px solid #dee4f1;text-align:left}}
</style>
<h1>Python 知识表达实验</h1><p>{NOTICE}</p>
<p>病例 {escape(result["case"])} · 测试标签 {escape(labels[result["gold"]])}</p>
<p>输入证据 · {evidence or "无"}</p>
<section><h2>贝叶斯网络后验分布</h2>{bars}
<p>归一化分母 Z = {result["normalizer"]:.5g}</p>
<details><summary>展开消元顺序和中间因子</summary><pre>{trace}</pre></details></section>
<section><h2>决策树判定路径</h2><ol>{path or "<li>根节点直接给出分类</li>"}</ol>
<p>预测 · {escape(labels[prediction["label"]])}。节点类别分布 · {distribution}。</p>
<details><summary>展开 IF–THEN 规则与覆盖样本数</summary><ul>{rule_list}</ul></details></section>
<section>{evaluations or "<p>运行时加上 --evaluate，即可生成测试集准确率和混淆矩阵。</p>"}</section>
</html>"""


# STEP entry
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, default=156, help="测试集本地行号")
    parser.add_argument("--depth", type=int, default=4, help="树的最大深度")
    parser.add_argument("--min-leaf", type=int, default=8, help="最小叶样本数")
    parser.add_argument("--hide", nargs="+", default=[], metavar="FEATURE", help="将指定特征设为未观测，例如 E_123")
    parser.add_argument("--evaluate", action="store_true", help="运行 1000 例留出集评估")
    parser.add_argument("--html", type=Path, help="输出可离线打开的 HTML 报告")
    # argparse 按上面的类型定义读参数，同时提供 --help。
    args = parser.parse_args()

    train, test, binary_features, labels = load_dataset()
    all_features = dict(binary_features, age="年龄段", sex="性别")
    if not 0 <= args.case < len(test):
        parser.error(f"病例行号须为 0–{len(test) - 1}")
    unknown_keys = set(args.hide) - all_features.keys()
    if unknown_keys:
        parser.error("未知特征：" + "、".join(sorted(unknown_keys)))
    if args.depth < 0 or args.min_leaf < 1:
        parser.error("深度至少为 0，最小叶样本数至少为 1")

    # 只用 train 估计 CPT 和建树。贝叶斯网络用 16 个二值证据，
    # 决策树还可用年龄分组和性别。
    network = estimate_network(train, binary_features, labels)
    tree = build_tree(train, all_features, args.depth, args.min_leaf)
    case = test[args.case]
    # --hide 用于模拟未观测，删除相应键。
    # 保留其余实际观测值，包括表示“否”的 0。
    evidence = {key: value for key, value in case["x"].items() if key not in args.hide}

    def bayes_prediction(x):
        binary_evidence = {key: x[key] for key in binary_features if key in x}
        return infer(network, "Disease", binary_evidence)

    posterior, normalizer, trace = bayes_prediction(evidence)
    result = {
        "notice": NOTICE, "case": case["id"], "gold": case["label"], "evidence": evidence,
        "posterior": posterior, "normalizer": normalizer, "elimination": trace,
        "prediction": predict(tree, evidence), "tree_size": tree_size(tree), "rules": rules(tree),
    }
    # 评估使用完整 test，展示病例的 --hide 设置不影响这些样本。
    # 对照树只取消预剪枝限制，仍在类别纯净或没有正增益时停止。
    if args.evaluate:
        baseline = build_tree(train, all_features, max_depth=None, min_leaf=1)
        # posterior 已按概率降序排列。[0][0][0] 依次取推理结果的
        # 后验列表、该列表第一项 (标签, 概率)，最后取标签。
        result["evaluation"] = {
            "贝叶斯网络": evaluate(test, labels, lambda x: bayes_prediction(x)[0][0][0]),
            "预剪枝决策树": dict(evaluate(test, labels, lambda x: predict(tree, x)["label"]), size=tree_size(tree)),
            "未设预剪枝限制": dict(evaluate(test, labels, lambda x: predict(baseline, x)["label"]), size=tree_size(baseline)),
        }
    # 同一结果可写成可视化网页，也会输出 JSON 供核对或后续分析。
    if args.html:
        args.html.write_text(render_report(result, all_features, labels), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


# 直接执行 run.py 才启动实验。从别的文件导入函数时不会处理命令行。
if __name__ == "__main__":
    main()
