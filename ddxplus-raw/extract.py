# -*- coding: utf-8 -*-
"""从 DDXPlus 官方 train/test split 里抽取呼吸道子集，导出成浏览器可用的 JS。"""
import csv, json, ast, random, io, os
from collections import Counter

BASE = os.path.dirname(os.path.abspath(__file__))
OUT  = "/Users/zhangyuxiang/Desktop/worksplace/AIIntroduceCourse/ch4-kr/data/ddxplus.js"

DISEASES = [
    ("URTI",              "上呼吸道感染", "urti"),
    ("Bronchitis",        "支气管炎",     "bron"),
    ("Pneumonia",         "肺炎",         "pneu"),
    ("Influenza",         "流感",         "flu"),
    ("Allergic sinusitis","过敏性鼻窦炎", "sinu"),
]

FEATURES = [
    ("E_181", "鼻塞/流涕",  "symptom"),
    ("E_97",  "咽痛",       "symptom"),
    ("E_201", "咳嗽",       "symptom"),
    ("E_77",  "咳痰",       "symptom"),
    ("E_66",  "呼吸困难",   "symptom"),
    ("E_94",  "寒战",       "symptom"),
    ("E_50",  "多汗",       "symptom"),
    ("E_144", "肌肉酸痛",   "symptom"),
    ("E_161", "食欲下降",   "symptom"),
    ("E_88",  "乏力",       "symptom"),
    ("E_219", "夜间加重",   "symptom"),
    ("E_214", "喘鸣",       "symptom"),
    ("E_79",  "吸烟",       "risk"),
    ("E_123", "COPD 史",    "risk"),
    ("E_222", "二手烟",     "risk"),
    ("E_41",  "接触史",     "risk"),
]

def take(path, per):
    """每种病随机抽 per 条，返回 [(age, sex, di, mask)] 和取样统计。"""
    rnd = random.Random(20260901)
    buckets = {k: [] for k, _, _ in DISEASES}
    idx = {k: i for i, (k, _, _) in enumerate(DISEASES)}
    codes = [c for c, _, _ in FEATURES]
    with io.open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if all(len(b) >= per * 2 for b in buckets.values()):
                break
            p = row["PATHOLOGY"]
            if p not in buckets or len(buckets[p]) >= per * 2:
                continue
            try:
                evs = set(ast.literal_eval(row["EVIDENCES"]))
            except Exception:
                continue
            mask = 0
            for i, c in enumerate(codes):
                if c in evs:
                    mask |= (1 << i)
            try:
                age = int(round(float(row["AGE"])))
            except Exception:
                age = 40
            age = max(0, min(110, age))
            sex = 1 if row["SEX"] == "M" else 0
            buckets[p].append([age, sex, idx[p], mask])
        # 采样
    out = []
    for k, bucket in buckets.items():
        rnd.shuffle(bucket)
        out.extend(bucket[:per])
    rnd.shuffle(out)
    return out, {k: len(v) for k, v in buckets.items()}

train_rows, train_pool = take(os.path.join(BASE, "train.csv"), 800)
test_rows,  test_pool  = take(os.path.join(BASE, "test.csv"),  200)

data = {
    "meta": {
        "name": "DDXPlus",
        "cite": "Tchango et al. DDXPlus: A new dataset for automated medical diagnosis. NeurIPS 2022 Datasets & Benchmarks Track.",
        "license": "按 DDXPlus 原发布协议（CC BY 4.0）",
        "split": "训练集取自官方 train.csv，测试集取自官方 test.csv（互不重叠）",
        "trainRows": len(train_rows),
        "testRows": len(test_rows),
        "perDisease": 800,
        "note": "5 种呼吸道疾病；特征为原始 EVIDENCES 里的 16 个二元项 + 年龄 + 性别",
    },
    "features": [{"k": c, "n": n, "type": t} for c, n, t in FEATURES],
    "diseases": [{"en": e, "n": n, "k": k} for e, n, k in DISEASES],
    "train": train_rows,
    "test": test_rows,
}

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with io.open(OUT, "w", encoding="utf-8") as f:
    f.write("/* DDXPlus 呼吸道子集 —— 由官方 train.csv / test.csv 抽样生成，勿手工编辑 */\n")
    f.write("window.DDXPLUS = ")
    json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    f.write(";\n")

print("训练行:", len(train_rows), " 测试行:", len(test_rows))
print("来源池（train.csv 前 6*per 条里的可用量）:", train_pool)
print("输出:", OUT, f"{os.path.getsize(OUT)/1024:.0f} KB")
