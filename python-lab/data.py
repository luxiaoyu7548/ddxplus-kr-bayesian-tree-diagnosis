"""读取课程子集，拆开特征 x 和标签 label。"""
import json
from pathlib import Path


def age_group(age):
    # ID3 在本实验按离散取值开分支。将连续年龄放入 4 个区间，
    # 例如 18 岁进入“18–39”，40 岁进入“40–64”。
    if age < 18:
        return "未成年"
    if age < 40:
        return "18–39"
    if age < 65:
        return "40–64"
    return "65+"


# 路径以当前文件为基准，因此从其他目录启动命令也能找到数据。
# 返回训练病例、测试病例、证据名称映射和疾病名称映射。
def load_dataset(path=Path(__file__).resolve().parents[1] / "data" / "ddxplus.js"):
    # 课程文件是一段固定包装的 JSON。只解析 JSON，不执行脚本。
    source = Path(path).read_text(encoding="utf-8")
    _, found, payload = source.partition("window.DDXPLUS =")
    if not found:
        raise ValueError("未找到课程数据的 JSON 内容")
    raw = json.loads(payload.strip().removesuffix(";"))
    features = {item["k"]: item["n"] for item in raw["features"]}
    labels = {item["k"]: item["n"] for item in raw["diseases"]}

    # 原始病例存的是疾病索引。字典保持原文件的插入顺序，
    # 将键转成列表后，索引 0 就能查到第一个疾病代码。
    label_keys = list(labels)

    def decode_rows(split):
        rows = []
        for index, (age, sex, label_index, mask) in enumerate(raw[split]):
            # 例如咳嗽排在第 2 位（从 0 开始）。右移 2 位后，
            # 与 1 做按位与即可读取这一位。这里的 0 是文件中的编码值。
            x = {key: (mask >> bit) & 1 for bit, key in enumerate(features)}
            x.update(age=age_group(age), sex="男" if sex else "女")
            # x 是模型输入，label 用于训练或核对结果。分开保存，
            # 预测时只传入 x，避免模型直接读到答案。id 只是本地行号。
            rows.append({"id": f"{split}-{index}", "x": x, "label": label_keys[label_index]})
        return rows

    # 按文件已有的分组解码。读到测试集并不意味着用它来估计参数。
    return decode_rows("train"), decode_rows("test"), features, labels
