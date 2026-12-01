"""贝叶斯网络构建与变量消元精确推理模块。"""
from collections import Counter, defaultdict
from functools import reduce


# 只传训练集。每个节点保存父节点顺序、取值域和条件概率表。
# 例如证据节点的一行 (pneu, 1) 表示肺炎类别下证据为“是”的概率。
def estimate_network(rows, features, labels, alpha=1.0):
    if not rows or not alpha > 0:
        raise ValueError("需要非空训练集和正的平滑系数")
    # totals[d] 是疾病 d 的样本数，positive[d, s] 是其中证据 s 为 1 的样本数。
    # Counter 对未出现的键返回 0，零次观测也可代入平滑公式。
    totals = Counter(row["label"] for row in rows)
    positive = Counter(
        (row["label"], feature) for row in rows
        for feature in features if row["x"][feature] == 1
    )
    # 每个疾病类别加 alpha 个计数，分母因此加 alpha × 类别数。
    # Disease 没有父节点，概率表的键只包含疾病本身。
    prior = {
        (label,): (totals[label] + alpha) / (len(rows) + alpha * len(labels))
        for label in labels
    }
    # 键的顺序等于变量顺序：先父节点，再当前节点。
    network = {"Disease": {"parents": (), "domain": tuple(labels), "cpt": prior}}
    for feature in features:
        cpt = {}
        for label in labels:
            # 对“是”和“否”各加 alpha 个计数，所以分母加 2×alpha。
            # 两项概率分别是 p 和 1-p，同一疾病下的概率之和为 1。
            p = (positive[label, feature] + alpha) / (totals[label] + 2 * alpha)
            cpt[label, 0] = 1 - p
            cpt[label, 1] = p
        network[feature] = {"parents": ("Disease",), "domain": (0, 1), "cpt": cpt}
    return network


def restrict(scope, table, evidence):
    """固定证据列，保留符合证据的行。"""
    # 因子用 (scope, table) 表示：scope 保存列名顺序，
    # table 里的元组键按同样顺序保存各列取值。
    fixed = [(i, evidence[key]) for i, key in enumerate(scope) if key in evidence]
    remaining = [i for i, key in enumerate(scope) if key not in evidence]
    # 若观测到咳嗽为 1，只保留该列为 1 的行，再移去这列。
    # 若咳嗽未观测，这列就留在因子里等待求和。
    return tuple(scope[i] for i in remaining), {
        tuple(values[i] for i in remaining): p
        for values, p in table.items()
        if all(values[i] == value for i, value in fixed)
    }


def multiply(left, right):
    """连接共享变量取值相同的行，再把权重相乘。"""
    scope_a, table_a = left
    scope_b, table_b = right
    # 共享变量可能出现在两张表的不同列，用成对下标对齐。
    # 合成后的列先放左表全部变量，再放右表独有的变量。
    common = [(i, scope_b.index(key)) for i, key in enumerate(scope_a) if key in scope_b]
    extra = [i for i, key in enumerate(scope_b) if key not in scope_a]
    scope = scope_a + tuple(scope_b[i] for i in extra)
    table = {}
    # 只有两行对共享变量的赋值完全一致，才合并并相乘。
    # 两表没有共享变量时，左右各行可任意组合。
    for a, pa in table_a.items():
        for b, pb in table_b.items():
            if all(a[i] == b[j] for i, j in common):
                table[a + tuple(b[i] for i in extra)] = pa * pb
    return scope, table


def sum_out(factor, variable):
    """合并去掉该变量后取值相同的行。"""
    scope, table = factor
    index = scope.index(variable)
    result = defaultdict(float)
    # 移去咳嗽列后，(肺炎, 0) 和 (肺炎, 1) 都变成 (肺炎,)。
    # 把它们的权重加到同一个键上，这一步就是边缘化。
    for values, p in table.items():
        result[values[:index] + values[index + 1:]] += p
    return scope[:index] + scope[index + 1:], dict(result)


# evidence 用字典提供已知证据，例如 E_201=1、E_123=0。
# 未知证据直接省略。返回排序后的后验、归一化分母和消元记录。
def infer(network, query, evidence, order=None):
    if query not in network or query in evidence:
        raise ValueError("查询变量必须存在且未被观测")
    for key, value in evidence.items():
        if key not in network or value not in network[key]["domain"]:
            raise ValueError(f"非法证据：{key}={value}")
    # 查询变量要保留，证据变量已经固定，其余变量才被消元。
    # 消元顺序必须恰好包含所有隐藏变量各一次。
    hidden = [key for key in network if key != query and key not in evidence]
    order = hidden if order is None else list(order)
    if len(order) != len(hidden) or set(order) != set(hidden):
        raise ValueError("消元顺序须恰好包含全部隐藏变量")

    # 把各 CPT 转为已代入证据的因子。父节点在前，当前节点在最后。
    factors = [
        restrict(node["parents"] + (key,), node["cpt"], evidence)
        for key, node in network.items()
    ]
    trace = []
    for variable in order:
        # 只相乘包含当前隐藏变量的因子。其他因子不依赖它，
        # 可以留待后续步骤，避免先展开整张联合概率表。
        bucket = [factor for factor in factors if variable in factor[0]]
        product = reduce(multiply, bucket)
        scope, table = sum_out(product, variable)
        # 保留输入范围、相乘行数和消元后的表，供实验报告逐步展开。
        # 将元组键改为逐行表示，便于写入 JSON。
        trace.append({
            "variable": variable, "input_scopes": [factor[0] for factor in bucket],
            "product_rows": len(product[1]), "result_scope": scope,
            "result": [{"values": values, "weight": p} for values, p in table.items()],
        })
        # 移走用过的因子，将求和结果放回集合，供接下来的消元使用。
        factors = [factor for factor in factors if variable not in factor[0]]
        factors.append((scope, table))

    _, final = reduce(multiply, factors)
    # 相乘后只剩查询变量。每行是 P(查询取值, 证据)，
    # 求和得到 P(证据)，再让每行除以它，得到条件后验。
    normalizer = sum(final.values())
    if normalizer <= 0:
        raise ValueError("证据联合概率为零，后验无定义")
    posterior = [(value, final.get((value,), 0) / normalizer) for value in network[query]["domain"]]
    return sorted(posterior, key=lambda item: -item[1]), normalizer, trace
