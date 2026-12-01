"""基于完整 DDXPlus 数据集（49 种疾病、208 项二值临床证据）的贝叶斯网络与 ID3 决策树扩展实验。"""
import ast
import csv
import json
import math
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

from bayes import estimate_network, infer
from data import age_group, load_dataset
from tree import build_tree, predict, tree_size

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "ddxplus-raw"
OUT_DIR = ROOT / "outputs"

CONDITION_ZH = {
    "Acute COPD exacerbation / infection": "急性 COPD 加重/感染",
    "Acute dystonic reactions": "急性肌张力障碍反应",
    "Acute laryngitis": "急性喉炎",
    "Acute otitis media": "急性中耳炎",
    "Acute pulmonary edema": "急性肺水肿",
    "Acute rhinosinusitis": "急性鼻窦炎",
    "Allergic sinusitis": "过敏性鼻窦炎",
    "Anaphylaxis": "过敏性休克",
    "Anemia": "贫血",
    "Atrial fibrillation": "心房颤动",
    "Boerhaave": "布尔哈夫综合征（自发性食管破裂）",
    "Bronchiectasis": "支气管扩张",
    "Bronchiolitis": "细支气管炎",
    "Bronchitis": "支气管炎",
    "Bronchospasm / acute asthma exacerbation": "支气管痉挛/哮喘急性发作",
    "Chagas": "恰加斯病",
    "Chronic rhinosinusitis": "慢性鼻窦炎",
    "Cluster headache": "丛集性头痛",
    "Croup": "急性喉气管支气管炎（哮吼）",
    "Ebola": "埃博拉出血热",
    "Epiglottitis": "急性会厌炎",
    "GERD": "胃食管反流病（GERD）",
    "Guillain-Barré syndrome": "吉兰-巴雷综合征",
    "HIV (initial infection)": "HIV 急性初始感染",
    "Influenza": "流行性感冒",
    "Inguinal hernia": "腹股沟疝",
    "Larygospasm": "喉痉挛",
    "Localized edema": "局限性水肿",
    "Myasthenia gravis": "重症肌无力",
    "Myocarditis": "心肌炎",
    "PSVT": "阵发性室上性心动过速",
    "Pancreatic neoplasm": "胰腺肿瘤",
    "Panic attack": "惊恐发作",
    "Pericarditis": "心包炎",
    "Pneumonia": "肺炎",
    "Possible NSTEMI / STEMI": "疑似非ST段/ST段抬高型心肌梗死",
    "Pulmonary embolism": "肺栓塞",
    "Pulmonary neoplasm": "肺部肿瘤",
    "SLE": "系统性红斑狼疮（SLE）",
    "Sarcoidosis": "结节病",
    "Scombroid food poisoning": "鲭鱼类食物中毒",
    "Spontaneous pneumothorax": "自发性气胸",
    "Spontaneous rib fracture": "自发性肋骨骨折",
    "Stable angina": "稳定型心绞痛",
    "Tuberculosis": "肺结核",
    "URTI": "上呼吸道感染（URTI）",
    "Unstable angina": "不稳定型心绞痛",
    "Viral pharyngitis": "病毒性咽炎",
    "Whooping cough": "百日咳",
}

EVIDENCE_ZH = {
    "E_14": "静息时胸痛",
    "E_21": "既往自发性气胸史",
    "E_50": "多汗",
    "E_53": "存在与就诊相关的疼痛",
    "E_66": "明显呼吸困难/气短",
    "E_70": "明显超重/肥胖",
    "E_77": "咳痰",
    "E_78": "过量饮酒或酒精依赖史",
    "E_79": "吸烟史",
    "E_88": "乏力",
    "E_91": "发热感或测得体温升高",
    "E_94": "寒战",
    "E_97": "咽痛",
    "E_98": "食管裂孔疝史",
    "E_123": "慢性阻塞性肺病（COPD）史",
    "E_140": "近期柏油样黑便",
    "E_144": "肌肉酸痛",
    "E_161": "食欲下降或早饱",
    "E_165": "气胸家族史",
    "E_167": "怀疑或处于妊娠期",
    "E_173": "胃灼热感向咽喉反流伴苦味",
    "E_181": "鼻塞/流涕",
    "E_201": "咳嗽",
    "E_214": "喘鸣",
    "E_217": "平卧时症状加重、坐起后缓解",
    "E_218": "体力活动加重、休息后缓解",
    "E_219": "夜间症状加重",
    "E_220": "深吸气时疼痛加重",
    "E_222": "二手烟暴露史",
    "E_41": "近期接触患病人员史",
    "age": "年龄段",
    "sex": "性别",
}


def zh_disease(name):
    return CONDITION_ZH.get(name, name)


def zh_evidence(code, metadata=None):
    if code in EVIDENCE_ZH:
        return f"{EVIDENCE_ZH[code]} ({code})"
    if metadata and code in metadata:
        return f"{metadata[code].get('question_en', code)} ({code})"
    return code


def load_metadata(raw_dir=RAW_DIR):
    conditions = json.loads((Path(raw_dir) / "release_conditions.json").read_text(encoding="utf-8"))
    evidences = json.loads((Path(raw_dir) / "release_evidences.json").read_text(encoding="utf-8"))
    binary_features = sorted(k for k, v in evidences.items() if v.get("data_type") == "B")
    labels = sorted(conditions.keys())
    return conditions, evidences, binary_features, labels


def parse_evidence_tokens(raw_str):
    if not raw_str or len(raw_str) <= 2:
        return []
    return [tok.strip("'") for tok in raw_str[1:-1].split(", ") if tok]


def estimate_full_network(train_csv=RAW_DIR / "train.csv", binary_features=None, labels=None, alpha=1.0):
    """流式统计完整 train.csv（1,025,602 条）构建 49 种疾病的贝叶斯网络。"""
    if binary_features is None or labels is None:
        _, _, binary_features, labels = load_metadata(Path(train_csv).parent)
    if alpha <= 0:
        raise ValueError("平滑系数 alpha 必须为正数")

    bin_set = set(binary_features)
    totals = Counter()
    positive = Counter()
    n_rows = 0

    with open(train_csv, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            n_rows += 1
            disease = row["PATHOLOGY"]
            totals[disease] += 1
            for tok in parse_evidence_tokens(row["EVIDENCES"]):
                if tok in bin_set:
                    positive[disease, tok] += 1

    if n_rows == 0:
        raise ValueError("训练集为空")

    prior = {
        (label,): (totals[label] + alpha) / (n_rows + alpha * len(labels))
        for label in labels
    }
    network = {"Disease": {"parents": (), "domain": tuple(labels), "cpt": prior}}
    for feat in binary_features:
        cpt = {}
        for label in labels:
            p = (positive[label, feat] + alpha) / (totals[label] + 2 * alpha)
            cpt[label, 0] = 1 - p
            cpt[label, 1] = p
        network[feat] = {"parents": ("Disease",), "domain": (0, 1), "cpt": cpt}
    return network, {"train_rows": n_rows, "totals": dict(totals)}


def prepare_fast_scorer(network, binary_features):
    """预计算对数似然比查表结构，与 bayes.infer 数学等价但适合大规模批量测试。"""
    labels = network["Disease"]["domain"]
    prior_cpt = network["Disease"]["cpt"]
    base_log = {}
    delta_log = {}
    for label in labels:
        s0 = math.log(prior_cpt[(label,)])
        for feat in binary_features:
            cpt = network[feat]["cpt"]
            lp0 = math.log(cpt[label, 0])
            lp1 = math.log(cpt[label, 1])
            s0 += lp0
            delta_log[label, feat] = lp1 - lp0
        base_log[label] = s0
    return labels, base_log, delta_log


def fast_rank_diseases(scorer, positive_binary_tokens):
    labels, base_log, delta_log = scorer
    scores = []
    for label in labels:
        sc = base_log[label]
        for feat in positive_binary_tokens:
            sc += delta_log[label, feat]
        scores.append((label, sc))
    scores.sort(key=lambda item: -item[1])
    return scores


def sample_stratified_rows(csv_path, binary_features, labels, per_disease=150):
    """按疾病分层抽取固定数量样本，用于训练与均衡评估 49 疾病 ID3 决策树。"""
    bin_set = set(binary_features)
    buckets = defaultdict(list)
    target_n = len(labels)
    with open(csv_path, encoding="utf-8", newline="") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            disease = row["PATHOLOGY"]
            if disease not in buckets and len(buckets) >= target_n:
                continue
            if len(buckets[disease]) >= per_disease:
                continue
            tokens = {tok for tok in parse_evidence_tokens(row["EVIDENCES"]) if tok in bin_set}
            x = {feat: (1 if feat in tokens else 0) for feat in binary_features}
            age = int(round(float(row["AGE"])))
            x["age"] = age_group(age)
            x["sex"] = "男" if row["SEX"] == "M" else "女"
            buckets[disease].append({"id": f"row-{idx}", "x": x, "label": disease})
            if len(buckets) == target_n and all(len(buckets[k]) >= per_disease for k in labels):
                break
    rows = []
    for label in labels:
        rows.extend(buckets[label])
    return rows


def load_raw_case(test_csv, row_index):
    with open(test_csv, encoding="utf-8", newline="") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            if idx == row_index:
                return {
                    "row_index": idx,
                    "age": int(round(float(row["AGE"]))),
                    "sex": "男" if row["SEX"] == "M" else "女",
                    "pathology": row["PATHOLOGY"],
                    "initial_evidence": row["INITIAL_EVIDENCE"],
                    "evidences": ast.literal_eval(row["EVIDENCES"]),
                    "differential_diagnosis": ast.literal_eval(row["DIFFERENTIAL_DIAGNOSIS"]),
                }
    raise IndexError(f"未找到测试集第 {row_index} 行")


def run_progressive_deduction(network, binary_features, case_info, steps):
    """按临床问诊顺序逐步输入证据，调用 bayes.infer 执行精确变量消元并记录后验轨迹。"""
    bin_set = set(binary_features)
    ev_tokens = set(case_info["evidences"])
    results = []
    for stage_name, ev_dict in steps:
        posterior, normalizer, trace = infer(network, "Disease", ev_dict)
        gold_prob = dict(posterior).get(case_info["pathology"], 0.0)
        results.append({
            "stage": stage_name,
            "observed_count": len(ev_dict),
            "eliminated_count": len(trace),
            "evidence": dict(ev_dict),
            "normalizer": normalizer,
            "gold_prob": gold_prob,
            "top5": [[k, p] for k, p in posterior[:5]],
        })

    # 额外补充全闭世界（所有 208 项二值特征已知）结果
    closed_ev = {feat: (1 if feat in ev_tokens else 0) for feat in binary_features}
    post_closed, z_closed, trace_closed = infer(network, "Disease", closed_ev)
    results.append({
        "stage": "完整闭世界二值证据（208 项全已知）",
        "observed_count": len(closed_ev),
        "eliminated_count": len(trace_closed),
        "evidence": {k: v for k, v in closed_ev.items() if v == 1},
        "normalizer": z_closed,
        "gold_prob": dict(post_closed).get(case_info["pathology"], 0.0),
        "top5": [[k, p] for k, p in post_closed[:5]],
    })
    return results


def evaluate_full_models(network, binary_features, labels, trees, test_csv=RAW_DIR / "test.csv", test_per_disease=100):
    """在 49 种疾病的均衡分层测试集（每病至多 100 例，实际 4,836 例）上评估贝叶斯网络与多种深度 ID3 决策树。"""
    test_rows = sample_stratified_rows(test_csv, binary_features, labels, per_disease=test_per_disease)
    scorer = prepare_fast_scorer(network, binary_features)

    bn_top1 = bn_top3 = bn_top5 = 0
    tree_correct = {name: 0 for name in trees}
    per_disease_bn = Counter()
    per_disease_tot = Counter()

    for row in test_rows:
        gold = row["label"]
        per_disease_tot[gold] += 1
        pos_tokens = [feat for feat in binary_features if row["x"][feat] == 1]
        ranked = fast_rank_diseases(scorer, pos_tokens)
        top5_labels = [k for k, _ in ranked[:5]]
        if top5_labels[0] == gold:
            bn_top1 += 1
            per_disease_bn[gold] += 1
        if gold in top5_labels[:3]:
            bn_top3 += 1
        if gold in top5_labels:
            bn_top5 += 1

        for name, tree_model in trees.items():
            if predict(tree_model, row["x"])["label"] == gold:
                tree_correct[name] += 1

    n = len(test_rows)
    tree_metrics = {
        name: {
            "accuracy": tree_correct[name] / n,
            "correct": tree_correct[name],
            "total": n,
            "size": tree_size(tree_model),
        }
        for name, tree_model in trees.items()
    }
    lowest_diseases = sorted(
        ((d, per_disease_bn[d] / per_disease_tot[d], per_disease_bn[d], per_disease_tot[d]) for d in labels),
        key=lambda item: item[1],
    )[:10]
    return {
        "test_total": n,
        "test_per_disease": test_per_disease,
        "bayesian_network": {
            "top1_accuracy": bn_top1 / n,
            "top3_accuracy": bn_top3 / n,
            "top5_accuracy": bn_top5 / n,
            "top1_correct": bn_top1,
            "lowest_diseases": [
                {"disease": d, "disease_zh": zh_disease(d), "accuracy": acc, "correct": c, "total": t}
                for d, acc, c, t in lowest_diseases
            ],
        },
        "decision_trees": tree_metrics,
    }


def render_full_html(payload, ev_meta):
    case0 = payload["case0"]
    tut = payload["tutorial_model_on_case0"]
    prog = payload["case0_progressive_bn"]
    tpred = payload["case0_tree_predictions"]
    eval_res = payload["evaluation"]

    stage_rows = "".join(
        f"<tr><td>{escape(s['stage'])}</td><td>{s['observed_count']}</td><td>{s['eliminated_count']}</td>"
        f"<td>{s['gold_prob']:.3%}</td>"
        f"<td>{'；'.join(f'{escape(zh_disease(k))} ({p:.2%})' for k, p in s['top5'][:3])}</td></tr>"
        for s in prog
    )

    tree_cards = ""
    for name, pred in tpred.items():
        path_li = "".join(
            f"<li>{escape(zh_evidence(step['feature'], ev_meta))} = {'是' if step['value'] == 1 else ('否' if step['value'] == 0 else str(step['value']))}</li>"
            for step in pred["path"]
        )
        tree_cards += (
            f"<h3>{escape(name)} · 预测：{escape(zh_disease(pred['label']))}（叶样本 {pred['n']}，置信度 {pred['confidence']:.2%}）</h3>"
            f"<ol>{path_li}</ol>"
        )

    eval_rows = (
        f"<tr><td>完整 49 疾病贝叶斯网络（1,025,602 训练例）</td><td>{eval_res['bayesian_network']['top1_accuracy']:.2%}</td>"
        f"<td>Top-3 {eval_res['bayesian_network']['top3_accuracy']:.2%} / Top-5 {eval_res['bayesian_network']['top5_accuracy']:.2%}</td></tr>"
    )
    for name, m in eval_res["decision_trees"].items():
        sz = m["size"]
        eval_rows += (
            f"<tr><td>{escape(name)}</td><td>{m['accuracy']:.2%}</td>"
            f"<td>{sz['nodes']} 节点 / {sz['leaves']} 叶 / 深度 {sz['depth']}</td></tr>"
        )

    diff_rows = "".join(
        f"<tr><td>{escape(zh_disease(d))}</td><td>{p:.2%}</td></tr>"
        for d, p in case0["differential_diagnosis"]
    )

    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>完整 DDXPlus（49 疾病）知识推导实验报告</title>
<style>
body{{font:15px/1.7 "Microsoft YaHei",system-ui;max-width:960px;margin:28px auto;padding:0 18px;color:#172236;background:#fff}}
section{{background:#f6f8fc;border:1px solid #dce3f0;border-radius:12px;padding:16px 20px;margin:16px 0}}
table{{border-collapse:collapse;width:100%;margin-top:8px;background:#fff}}
th,td{{padding:7px 10px;border:1px solid #dce3f0;text-align:left;font-size:14px}}
th{{background:#eef2fa}}
.badge{{display:inline-block;background:#e6efff;color:#1b4dc4;border-radius:6px;padding:2px 8px;font-size:13px;font-weight:600}}
</style>
<h1>完整 DDXPlus（49 种疾病）知识表达与病例推导</h1>
<p><span class="badge">病例 full-test-0</span> 真实标签：<strong>{escape(zh_disease(case0['pathology']))}</strong> · 年龄 {case0['age']} 岁 · 性别 {case0['sex']} · 首发主诉 {escape(zh_evidence(case0['initial_evidence'], ev_meta))}</p>

<section>
<h2>1. 教程 5 疾病子集模型在该病例上的局限（封闭世界对比）</h2>
<p>仅输入与教程重叠的 16 项二值特征（咳嗽=是，其余 15 项=否）：</p>
<ul>
<li>教程贝叶斯网络预测：<strong>{escape(tut['bn_top1'])}</strong>（{tut['bn_top1_prob']:.2%}）</li>
<li>教程预剪枝决策树预测：<strong>{escape(tut['tree_pred'])}</strong></li>
<li>原因：教程子集仅覆盖 5 种呼吸道疾病，不包含胃食管反流病（GERD），也缺少胸痛（E_53）、烧心反酸（E_173）、平卧加重（E_217）等关键鉴别特征。</li>
</ul>
</section>

<section>
<h2>2. 完整 49 疾病贝叶斯网络分步知识推导（变量消元）</h2>
<table>
<thead><tr><th>问诊与证据阶段</th><th>已观测变量</th><th>消元变量数</th><th>GERD 后验</th><th>当前 Top-3 候选诊断</th></tr></thead>
<tbody>{stage_rows}</tbody>
</table>
</section>

<section>
<h2>3. 完整 49 疾病 ID3 决策树判定路径（基于 7,350 例分层训练）</h2>
{tree_cards}
</section>

<section>
<h2>4. DDXPlus 数据集原始参考鉴别诊断分布（含多值/连续疼痛特征）</h2>
<table><thead><tr><th>鉴别诊断疾病</th><th>参考概率</th></tr></thead><tbody>{diff_rows}</tbody></table>
</section>

<section>
<h2>5. 49 种疾病均衡留出集（{eval_res['test_total']:,} 例）总体评估</h2>
<table><thead><tr><th>模型</th><th>Top-1 准确率</th><th>补充指标 / 模型规模</th></tr></thead><tbody>{eval_rows}</tbody></table>
</section>
</html>"""


def run_full_experiment():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _, ev_meta, binary_features, labels = load_metadata()

    print("1/5 加载完整 train.csv 构建 49 疾病贝叶斯网络...", flush=True)
    net_full, train_stats = estimate_full_network(RAW_DIR / "train.csv", binary_features, labels, alpha=1.0)

    print("2/5 分层抽取 7,350 例训练集构建不同深度 ID3 决策树...", flush=True)
    train_sub = sample_stratified_rows(RAW_DIR / "train.csv", binary_features, labels, per_disease=150)
    all_feats = binary_features + ["age", "sex"]
    trees = {
        "ID3 浅层树 (max_depth=6, min_leaf=8)": build_tree(train_sub, all_feats, max_depth=6, min_leaf=8),
        "ID3 中等深度树 (max_depth=12, min_leaf=3)": build_tree(train_sub, all_feats, max_depth=12, min_leaf=3),
        "ID3 未预剪枝树 (max_depth=None, min_leaf=1)": build_tree(train_sub, all_feats, max_depth=None, min_leaf=1),
    }

    print("3/5 读取 full-test-0 (GERD) 与 full-test-7 (自发性气胸) 并对比教程模型...", flush=True)
    case0 = load_raw_case(RAW_DIR / "test.csv", 0)
    case7 = load_raw_case(RAW_DIR / "test.csv", 7)

    # 教程模型对比
    train_tut, _, bin_tut, labels_tut = load_dataset()
    net_tut = estimate_network(train_tut, bin_tut, labels_tut)
    tree_tut = build_tree(train_tut, dict(bin_tut, age="年龄段", sex="性别"), max_depth=4, min_leaf=8)
    ev0_set = set(case0["evidences"])
    x_tut0 = {k: (1 if k in ev0_set else 0) for k in bin_tut}
    x_tut0["age"] = age_group(case0["age"])
    x_tut0["sex"] = case0["sex"]
    post_tut0, _, _ = infer(net_tut, "Disease", {k: x_tut0[k] for k in bin_tut})
    pred_tut0 = predict(tree_tut, x_tut0)

    # Case 0 渐进式贝叶斯推导
    case0_steps = [
        ("Stage 0: 仅先验（无观测证据）", {}),
        ("Stage 1: 首发主诉 咳嗽 (E_201=1)", {"E_201": 1}),
        ("Stage 2: + 存在疼痛 (E_53=1)", {"E_201": 1, "E_53": 1}),
        ("Stage 3: + 明显超重 (E_70=1)", {"E_201": 1, "E_53": 1, "E_70": 1}),
        ("Stage 4: + 过量饮酒史 (E_78=1)", {"E_201": 1, "E_53": 1, "E_70": 1, "E_78": 1}),
        ("Stage 5: + 妊娠可能 (E_167=1) + 黑便 (E_140=1)", {"E_201": 1, "E_53": 1, "E_70": 1, "E_78": 1, "E_167": 1, "E_140": 1}),
        ("Stage 6: + 食管裂孔疝 (E_98=1) + 平卧加重 (E_217=1) + 烧心反酸 (E_173=1)", {
            "E_201": 1, "E_53": 1, "E_70": 1, "E_78": 1, "E_167": 1, "E_140": 1, "E_98": 1, "E_217": 1, "E_173": 1,
        }),
    ]
    case0_prog = run_progressive_deduction(net_full, binary_features, case0, case0_steps)

    # 症状单维度消融（不含既往史，仅靠临床症状逐步推理）
    symptom_only_steps = [
        ("S0: 仅先验", {}),
        ("S1: 咳嗽 (E_201=1)", {"E_201": 1}),
        ("S2: +疼痛 (E_53=1)", {"E_201": 1, "E_53": 1}),
        ("S3: +黑便 (E_140=1)", {"E_201": 1, "E_53": 1, "E_140": 1}),
        ("S4: +平卧加重坐起缓解 (E_217=1)", {"E_201": 1, "E_53": 1, "E_140": 1, "E_217": 1}),
        ("S5: +胃灼热反酸 (E_173=1)", {"E_201": 1, "E_53": 1, "E_140": 1, "E_217": 1, "E_173": 1}),
    ]
    case0_symptom_prog = run_progressive_deduction(net_full, binary_features, case0, symptom_only_steps)

    # Case 0 决策树预测
    x_case0 = {feat: (1 if feat in ev0_set else 0) for feat in binary_features}
    x_case0["age"] = age_group(case0["age"])
    x_case0["sex"] = case0["sex"]
    case0_tree_preds = {name: predict(model, x_case0) for name, model in trees.items()}

    # Case 7 (Spontaneous pneumothorax) 渐进式贝叶斯推导 + 决策树预测
    ev7_set = set(case7["evidences"])
    case7_steps = [
        ("P0: 仅先验", {}),
        ("P1: 静息胸痛 (E_14=1) + 疼痛 (E_53=1)", {"E_14": 1, "E_53": 1}),
        ("P2: + 呼吸困难 (E_66=1) + 深吸气加重 (E_220=1)", {"E_14": 1, "E_53": 1, "E_66": 1, "E_220": 1}),
        ("P3: + COPD史 (E_123=1) + 活动加重 (E_218=1)", {"E_14": 1, "E_53": 1, "E_66": 1, "E_220": 1, "E_123": 1, "E_218": 1}),
        ("P4: + 既往气胸史 (E_21=1) + 家族气胸史 (E_165=1)", {"E_14": 1, "E_53": 1, "E_66": 1, "E_220": 1, "E_123": 1, "E_218": 1, "E_21": 1, "E_165": 1}),
    ]
    case7_prog = run_progressive_deduction(net_full, binary_features, case7, case7_steps)
    x_case7 = {feat: (1 if feat in ev7_set else 0) for feat in binary_features}
    x_case7["age"] = age_group(case7["age"])
    x_case7["sex"] = case7["sex"]
    case7_tree_preds = {name: predict(model, x_case7) for name, model in trees.items()}

    print("4/5 在均衡分层测试集（49 种疾病 × 至多 100 例，共 4,836 例）上评估所有模型...", flush=True)
    eval_res = evaluate_full_models(net_full, binary_features, labels, trees, RAW_DIR / "test.csv", test_per_disease=100)

    payload = {
        "dataset_summary": {
            "train_rows": train_stats["train_rows"],
            "num_diseases": len(labels),
            "num_binary_features": len(binary_features),
            "stratified_tree_train_rows": len(train_sub),
        },
        "case0": case0,
        "tutorial_model_on_case0": {
            "bn_top1": labels_tut[post_tut0[0][0]],
            "bn_top1_prob": post_tut0[0][1],
            "bn_all": [[labels_tut[k], p] for k, p in post_tut0],
            "tree_pred": labels_tut[pred_tut0["label"]],
            "tree_path": pred_tut0["path"],
        },
        "case0_progressive_bn": case0_prog,
        "case0_symptom_only_bn": case0_symptom_prog,
        "case0_tree_predictions": case0_tree_preds,
        "case7": case7,
        "case7_progressive_bn": case7_prog,
        "case7_tree_predictions": case7_tree_preds,
        "evaluation": eval_res,
    }

    print("5/5 导出 JSON 与 HTML 可视化报告...", flush=True)
    (OUT_DIR / "full_case_study.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "full_case_report.html").write_text(render_full_html(payload, ev_meta), encoding="utf-8")
    print("完成！完整评估摘要：")
    print(f"  BN (49疾病): Top-1={eval_res['bayesian_network']['top1_accuracy']:.2%}, "
          f"Top-3={eval_res['bayesian_network']['top3_accuracy']:.2%}, "
          f"Top-5={eval_res['bayesian_network']['top5_accuracy']:.2%}")
    for name, m in eval_res["decision_trees"].items():
        print(f"  {name}: Acc={m['accuracy']:.2%}, Size={m['size']}")


if __name__ == "__main__":
    run_full_experiment()
