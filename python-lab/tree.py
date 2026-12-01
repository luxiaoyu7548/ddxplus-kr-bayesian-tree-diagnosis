"""ID3 决策树训练、预测、规则提取与规模统计模块。"""
from collections import Counter, defaultdict
from math import log2


def entropy(rows):
    counts = Counter(row["label"] for row in rows)
    # 只遍历出现过的类别，因此不会计算 log₂(0)。
    # 若样本都属于同一类别，p=1，熵为 0，表示节点已经纯净。
    proportions = (count / len(rows) for count in counts.values())
    return -sum(p * log2(p) for p in proportions)


def score_split(rows, feature):
    groups = defaultdict(list)
    for row in rows:
        groups[row["x"][feature]].append(row)
    # 分裂后的各组不能简单平均。先用该组样本占比给熵加权，
    # 再用原熵减掉加权熵，得到分裂减少的不确定性。
    remaining = sum(len(group) / len(rows) * entropy(group) for group in groups.values())
    return entropy(rows) - remaining, dict(groups)


# 根节点的深度是 0。max_depth=None 表示不设深度上限。
# min_leaf 是每个候选子集都必须满足的训练样本数门槛。
def build_tree(rows, features, max_depth=4, min_leaf=8):
    if not rows or min_leaf < 1 or (max_depth is not None and max_depth < 0):
        raise ValueError("检查训练集、深度和最小叶样本数")

    def grow(subset, available, depth):
        counts = Counter(row["label"] for row in subset)
        # 内部节点也存多数类，碰到未知值时就用它回退。
        # 计数取负可用 min 找到最多的类别；同票时按疾病代码排序。
        label = min(counts, key=lambda key: (-counts[key], key))
        node = {"label": label, "counts": dict(counts), "n": len(subset)}
        # 标签已经纯净，或继续分裂会超过深度上限时，将当前节点当作叶子。
        if len(counts) == 1 or (max_depth is not None and depth >= max_depth):
            return node
        # 只接受实际划出两个或更多子集、所有子集达到 min_leaf 的分裂。
        # 很小的正增益可能来自浮点误差，因此用 1e-9 作阈值。
        best_gain = 1e-9
        best = None
        for feature in available:
            gain, groups = score_split(subset, feature)
            if len(groups) > 1 and min(map(len, groups.values())) >= min_leaf and gain > best_gain:
                best_gain = gain
                best = feature, groups
        if best is None:
            return node
        feature, groups = best
        # 离散特征一旦在当前路径用过，沿该路径的取值就已经确定。
        # 移除它后，在每个子集里重新评估剩余特征。
        remaining = [key for key in available if key != feature]
        node.update(
            feature=feature, gain=best_gain,
            children={value: grow(group, remaining, depth + 1) for value, group in groups.items()},
        )
        return node

    return grow(rows, list(features), 0)


def predict(node, evidence):
    path = []
    # 只有内部节点有 children。到达叶子时停止并返回它的多数类。
    while "children" in node:
        feature = node["feature"]
        value = evidence.get(feature)
        child = node["children"].get(value)
        # 缺失特征的 get 返回 None，训练中没见过的取值也没有子分支。
        # 把停止位置记在路径里，再回退到当前节点的多数类。
        path.append({"feature": feature, "value": value, "fallback": child is None})
        if child is None:
            break
        node = child
    return {
        "label": node["label"], "path": path, "counts": node["counts"],
        "n": node["n"], "confidence": node["counts"][node["label"]] / node["n"],
        "fallback": bool(path and path[-1]["fallback"]),
    }


# 每到一个叶子就输出一条规则。沿边追加 (特征, 取值)，
# 用新元组保存条件，避免一个分支的路径污染另一个分支。
def rules(node, conditions=()):
    if "children" not in node:
        return [{
            "conditions": conditions, "label": node["label"], "n": node["n"],
            # 规则置信度是到达该叶的训练样本中多数类的比例。
            "confidence": node["counts"][node["label"]] / node["n"],
        }]
    return [
        rule for value, child in node["children"].items()
        for rule in rules(child, conditions + ((node["feature"], value),))
    ]


def tree_size(node):
    if "children" not in node:
        return {"nodes": 1, "leaves": 1, "depth": 0}
    # 每棵子树独立统计；深度取最长子路径，再加从当前节点向下的这条边。
    children = [tree_size(child) for child in node["children"].values()]
    return {
        "nodes": 1 + sum(child["nodes"] for child in children),
        "leaves": sum(child["leaves"] for child in children),
        "depth": 1 + max(child["depth"] for child in children),
    }
