"""生成实验分析可视化图表（outputs/figures）并利用 Playwright 截取交互演示与本地报告页面（outputs/screenshots）。"""
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from playwright.sync_api import sync_playwright

LAB_DIR = Path(__file__).resolve().parent
ROOT_DIR = LAB_DIR.parent
OUT_DIR = ROOT_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
SHOT_DIR = OUT_DIR / "screenshots"

if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from bayes import estimate_network, infer
from data import load_dataset
from run import evaluate
from tree import build_tree, predict, tree_size

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200


def plot_tutorial_confusion_matrices(eval_json):
    labels_zh = ["上呼吸道\n感染", "支气管炎", "肺炎", "流感", "过敏性\n鼻窦炎"]
    eval_data = eval_json["evaluation"]
    items = [
        ("贝叶斯网络", f"准确率 {eval_data['贝叶斯网络']['accuracy']:.2%}", eval_data["贝叶斯网络"]["matrix"], "Blues"),
        (
            "预剪枝 ID3 决策树\n(max_depth=4, min_leaf=8)",
            f"准确率 {eval_data['预剪枝决策树']['accuracy']:.2%} · {eval_data['预剪枝决策树']['size']['nodes']} 节点 / {eval_data['预剪枝决策树']['size']['leaves']} 叶",
            eval_data["预剪枝决策树"]["matrix"],
            "Oranges",
        ),
        (
            "未设预剪枝限制 ID3\n(max_depth=None, min_leaf=1)",
            f"准确率 {eval_data['未设预剪枝限制']['accuracy']:.2%} · {eval_data['未设预剪枝限制']['size']['nodes']} 节点 / {eval_data['未设预剪枝限制']['size']['leaves']} 叶",
            eval_data["未设预剪枝限制"]["matrix"],
            "Greens",
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), constrained_layout=True)
    for ax, (title, subtitle, mat, cmap) in zip(axes, items):
        arr = np.array(mat)
        im = ax.imshow(arr, cmap=cmap, vmin=0, vmax=200)
        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.set_xticklabels(labels_zh, fontsize=9)
        ax.set_yticklabels(labels_zh, fontsize=9)
        ax.set_xlabel("预测类别", fontsize=10, fontweight="bold")
        ax.set_ylabel("真实类别", fontsize=10, fontweight="bold")
        ax.set_title(f"{title}\n({subtitle})", fontsize=11, fontweight="bold", pad=10)
        for i in range(5):
            for j in range(5):
                val = arr[i, j]
                color = "white" if val > 110 else "#172236"
                ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=10, fontweight="bold" if i == j else "normal")
    fig.suptitle("图 1：课程 5 疾病子集（test n=1,000）三类模型混淆矩阵对比", fontsize=13.5, fontweight="bold")
    fig.savefig(FIG_DIR / "fig1_tutorial_confusion_matrices.png", dpi=220)
    plt.close(fig)


def plot_tree_depth_ablation():
    train, test, bin_feats, labels = load_dataset()
    all_feats = dict(bin_feats, age="年龄段", sex="性别")
    net = estimate_network(train, bin_feats, labels)
    bn_acc = evaluate(test, labels, lambda x: infer(net, "Disease", {k: x[k] for k in bin_feats})[0][0][0])["accuracy"]

    depths = list(range(1, 19))
    train_accs, test_accs, leaves_list, nodes_list = [], [], [], []
    for d in depths:
        t = build_tree(train, all_feats, max_depth=d, min_leaf=1)
        tr_acc = evaluate(train, labels, lambda x, m=t: predict(m, x)["label"])["accuracy"]
        te_acc = evaluate(test, labels, lambda x, m=t: predict(m, x)["label"])["accuracy"]
        sz = tree_size(t)
        train_accs.append(tr_acc * 100)
        test_accs.append(te_acc * 100)
        leaves_list.append(sz["leaves"])
        nodes_list.append(sz["nodes"])

    fig, ax1 = plt.subplots(figsize=(10.5, 5.4), constrained_layout=True)
    ax2 = ax1.twinx()

    l1 = ax1.plot(depths, train_accs, "o--", color="#2c7fb8", linewidth=2, markersize=5, label="训练集准确率 (%)")
    l2 = ax1.plot(depths, test_accs, "s-", color="#d95f02", linewidth=2.4, markersize=5.5, label="测试集准确率 (%)")
    l3 = ax1.axhline(bn_acc * 100, color="#1b9e77", linestyle=":", linewidth=2.2, label=f"贝叶斯网络基准 ({bn_acc:.2%})")
    b1 = ax2.bar(depths, leaves_list, alpha=0.22, color="#7570b3", width=0.55, label="决策树叶节点数（右轴）")

    ax1.set_xlabel("决策树最大深度上限 (max_depth, min_leaf=1)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("分类准确率 (%)", fontsize=11, fontweight="bold", color="#172236")
    ax2.set_ylabel("叶节点数 (Leaves)", fontsize=11, fontweight="bold", color="#5a5494")
    ax1.set_xticks(depths)
    ax1.set_ylim(35, 103)
    ax2.set_ylim(0, max(leaves_list) * 1.18)
    ax1.grid(True, linestyle="--", alpha=0.35)

    for d_mark in (4, 8, 12, 18):
        idx = d_mark - 1
        ax1.annotate(
            f"{test_accs[idx]:.1f}%\n({leaves_list[idx]}叶)",
            xy=(d_mark, test_accs[idx]),
            xytext=(0, -24 if d_mark != 4 else 12),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            color="#9e3d00",
            fontweight="bold",
        )

    lines = l1 + l2 + [l3, b1]
    labels_leg = [h.get_label() for h in lines]
    ax1.legend(lines, labels_leg, loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=9.5)
    ax1.set_title("图 2：ID3 决策树最大深度消融实验——准确率提升与规则规模膨胀的权衡", fontsize=12.5, fontweight="bold", pad=12)
    fig.savefig(FIG_DIR / "fig2_tree_depth_ablation.png", dpi=220)
    plt.close(fig)


def plot_case0_progressive(full_json):
    prog = full_json["case0_progressive_bn"][:-1]  # 7个渐进阶段（0~6）
    sym_prog = full_json["case0_symptom_only_bn"][:-1]
    tut = full_json["tutorial_model_on_case0"]

    stages = ["S0\n先验", "S1\n+咳嗽", "S2\n+疼痛", "S3\n+超重", "S4\n+饮酒", "S5\n+妊娠/黑便", "S6\n+疝/烧心"]
    x = np.arange(len(stages))
    tracked = [
        ("GERD", "胃食管反流病 (GERD，真实标签)", "#d62728", "-", "o", 2.8),
        ("URTI", "上呼吸道感染 (URTI)", "#1f77b4", "--", "s", 1.9),
        ("Viral pharyngitis", "病毒性咽炎", "#2ca02c", "-.", "^", 1.8),
        ("Bronchitis", "支气管炎", "#9467bd", ":", "d", 1.8),
        ("Pancreatic neoplasm", "胰腺肿瘤", "#ff7f0e", "--", "v", 1.8),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.6), constrained_layout=True, gridspec_kw={"width_ratios": [1.55, 1.0]})

    for key, label_zh, color, ls, mk, lw in tracked:
        vals = []
        for s in prog:
            if key == "GERD":
                vals.append(s["gold_prob"] * 100)
            else:
                vals.append(dict(s["top5"]).get(key, 0.0) * 100)
        ax1.plot(x, vals, linestyle=ls, marker=mk, color=color, linewidth=lw, markersize=6, label=label_zh)

    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=9.5)
    ax1.set_ylabel("后验概率 P(Disease | E) (%)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(-3, 107)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="center right", fontsize=8.8, frameon=True, facecolor="white")
    ax1.set_title("(a) 完整 49 疾病网络按问诊顺序的信念演化轨迹", fontsize=11.5, fontweight="bold")

    # Panel (b): 仅症状推理（不含既往史）与教程 5 疾病误判对比
    sym_labels = ["S0\n先验", "S1\n咳嗽", "S2\n+疼痛", "S3\n+黑便", "S4\n+卧位加重", "S5\n+烧心反酸"]
    sym_gerd = [s["gold_prob"] * 100 for s in sym_prog]
    sx = np.arange(len(sym_labels))
    bars = ax2.bar(sx, sym_gerd, color=["#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c", "#d62728"], width=0.58)
    for bar, v in zip(bars, sym_gerd):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_xticks(sx)
    ax2.set_xticklabels(sym_labels, fontsize=9)
    ax2.set_ylabel("GERD 后验概率 (%)", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0, 114)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.set_title("(b) 仅依据现病史症状（隐藏既往史）时的 GERD 后验跃迁", fontsize=11.5, fontweight="bold")
    ax2.text(
        0.03,
        0.78,
        f"对比：教程 5 疾病子集模型\n（封闭世界不含 GERD）\n• BN 误判：{tut['bn_top1']} ({tut['bn_top1_prob']:.2%})\n• ID3 误判：{tut['tree_pred']}",
        transform=ax2.transAxes,
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#fff4e5", edgecolor="#e69f00", linewidth=1.2),
    )

    fig.suptitle("图 3：完整 DDXPlus 病例 full-test-0（真实标签：GERD，首发主诉：咳嗽）知识推导轨迹", fontsize=13, fontweight="bold")
    fig.savefig(FIG_DIR / "fig3_case0_progressive_belief.png", dpi=220)
    plt.close(fig)


def plot_full49_comparison(full_json):
    ev = full_json["evaluation"]
    bn = ev["bayesian_network"]
    dts = ev["decision_trees"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.3), constrained_layout=True, gridspec_kw={"width_ratios": [1.15, 1.0]})

    names = [
        "贝叶斯网络\nTop-1",
        "贝叶斯网络\nTop-3",
        "贝叶斯网络\nTop-5",
        "ID3 浅层树\ndepth=6\n(93节点)",
        "ID3 中深树\ndepth=12\n(433节点)",
        "ID3 未预剪枝\ndepth=29\n(1021节点)",
    ]
    accs = [
        bn["top1_accuracy"] * 100,
        bn["top3_accuracy"] * 100,
        bn["top5_accuracy"] * 100,
        dts["ID3 浅层树 (max_depth=6, min_leaf=8)"]["accuracy"] * 100,
        dts["ID3 中等深度树 (max_depth=12, min_leaf=3)"]["accuracy"] * 100,
        dts["ID3 未预剪枝树 (max_depth=None, min_leaf=1)"]["accuracy"] * 100,
    ]
    colors = ["#1b9e77", "#2ca25f", "#006d2c", "#fdae6b", "#fd8d3c", "#d94701"]
    x = np.arange(len(names))
    bars = ax1.bar(x, accs, color=colors, width=0.58)
    for b, v in zip(bars, accs):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.2f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8.8)
    ax1.set_ylabel("准确率 (%)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, 110)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax1.set_title(f"(a) 49 疾病均衡留出集（n={ev['test_total']}）总体准确率对比", fontsize=11.5, fontweight="bold")

    # Right panel: Lowest per-disease BN accuracy (Top-1)
    low = bn["lowest_diseases"][:8][::-1]
    d_names = [item["disease_zh"] for item in low]
    d_accs = [item["accuracy"] * 100 for item in low]
    y = np.arange(len(low))
    hbars = ax2.barh(y, d_accs, color=["#d95f02" if a < 98 else "#3182bd" for a in d_accs], height=0.6)
    for hb, a in zip(hbars, d_accs):
        ax2.text(a + 0.8, hb.get_y() + hb.get_height() / 2, f"{a:.1f}%", va="center", ha="left", fontsize=9.2, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels(d_names, fontsize=9.5)
    ax2.set_xlabel("贝叶斯网络 Top-1 准确率 (%)", fontsize=10.5, fontweight="bold")
    ax2.set_xlim(0, 112)
    ax2.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax2.set_title("(b) 完整 49 疾病中贝叶斯网络最具混淆性的疾病", fontsize=11.5, fontweight="bold")

    fig.suptitle("图 4：完整 DDXPlus（49 种疾病、208 项二值特征）大规模泛化评估", fontsize=13, fontweight="bold")
    fig.savefig(FIG_DIR / "fig4_full49_model_comparison.png", dpi=220)
    plt.close(fig)


def plot_case7_pneumothorax(full_json):
    prog7 = full_json["case7_progressive_bn"][:-1]
    stages = ["P0\n先验", "P1\n静息胸痛+疼痛", "P2\n+气短/深吸痛", "P3\n+COPD/活动痛", "P4\n+既往/家族气胸"]
    x = np.arange(len(stages))
    tracked = [
        ("Spontaneous pneumothorax", "自发性气胸（真实标签）", "#d62728", "-", "o", 2.7),
        ("Unstable angina", "不稳定型心绞痛", "#1f77b4", "--", "s", 1.8),
        ("Pulmonary embolism", "肺栓塞", "#9467bd", "-.", "^", 1.8),
        ("Pericarditis", "心包炎", "#ff7f0e", ":", "d", 1.8),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.0), constrained_layout=True, gridspec_kw={"width_ratios": [1.3, 1.0]})
    for key, lbl, col, ls, mk, lw in tracked:
        if key == "Spontaneous pneumothorax":
            vals = [s["gold_prob"] * 100 for s in prog7]
        else:
            vals = [dict(s["top5"]).get(key, 0.0) * 100 for s in prog7]
        ax1.plot(x, vals, linestyle=ls, marker=mk, color=col, linewidth=lw, markersize=6, label=lbl)
    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=9.2)
    ax1.set_ylabel("后验概率 (%)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(-3, 107)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="center right", fontsize=9, frameon=True, facecolor="white")
    ax1.set_title("(a) full-test-7（97岁男，自发性气胸）贝叶斯信念演化", fontsize=11.2, fontweight="bold")

    # Panel b: model comparison on case 7
    tpreds = full_json["case7_tree_predictions"]
    comp_labels = ["贝叶斯网络\n(P4 后验)", "ID3 浅层树\n(depth=6)", "ID3 中深树\n(depth=12)", "ID3 未剪枝\n(depth=29)"]
    comp_confs = [
        prog7[-1]["gold_prob"] * 100,
        tpreds["ID3 浅层树 (max_depth=6, min_leaf=8)"]["confidence"] * 100,
        tpreds["ID3 中等深度树 (max_depth=12, min_leaf=3)"]["confidence"] * 100,
        tpreds["ID3 未预剪枝树 (max_depth=None, min_leaf=1)"]["confidence"] * 100,
    ]
    comp_notes = [
        "确诊: 自发性气胸",
        "误判: 心包炎\n(深度受限)",
        "确诊: 自发性气胸\n(E_21=1)",
        "确诊: 自发性气胸\n(E_21=1)",
    ]
    bar_colors = ["#1b9e77", "#d95f02", "#2b8cbe", "#045a8d"]
    bx = np.arange(len(comp_labels))
    bars = ax2.bar(bx, comp_confs, color=bar_colors, width=0.52)
    for b, v, note in zip(bars, comp_confs, comp_notes):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%\n{note}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.set_xticks(bx)
    ax2.set_xticklabels(comp_labels, fontsize=9)
    ax2.set_ylabel("模型输出置信度 / 后验 (%)", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0, 124)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.set_title("(b) 不同深度决策树与贝叶斯网络在交叉验证病例上的对比", fontsize=11.2, fontweight="bold")

    fig.suptitle("图 5：交叉验证病例 full-test-7（自发性气胸）推理结果与预剪枝深度瓶颈分析", fontsize=12.8, fontweight="bold")
    fig.savefig(FIG_DIR / "fig5_case7_pneumothorax_comparison.png", dpi=220)
    plt.close(fig)


def capture_screenshots():
    SHOT_DIR.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True, args=["--no-proxy-server"])
        context = browser.new_context(viewport={"width": 1380, "height": 940})

        # 1. 本地 HTML 报告截图
        local_targets = [
            (OUT_DIR / "report.html", SHOT_DIR / "local_report_case156.png", False),
            (OUT_DIR / "missing.html", SHOT_DIR / "local_missing_evidence.png", True),
            (OUT_DIR / "evaluation.html", SHOT_DIR / "local_evaluation.png", False),
            (OUT_DIR / "full_case_report.html", SHOT_DIR / "local_full_case_report.png", False),
        ]
        for html_path, out_png, expand_details in local_targets:
            page = context.new_page()
            page.goto(html_path.resolve().as_uri(), wait_until="load")
            if expand_details:
                page.evaluate("document.querySelectorAll('details').forEach(d => d.open = true)")
            page.wait_for_timeout(300)
            page.screenshot(path=str(out_png), full_page=True)
            page.close()
            print("Saved screenshot:", out_png.name, flush=True)

        # 2. 在线课程 Playground 交互截图（预拉取静态资源并通过 route 注入以规避浏览器代理/CDN卡顿）
        import urllib.request
        base_url = "https://relumeow.top/AIIntroduceCourse/ch4-kr/"
        def fetch_asset(rel):
            req = urllib.request.Request(base_url + rel, headers={"User-Agent": "Mozilla/5.0"})
            return urllib.request.urlopen(req, timeout=15).read().decode("utf-8")

        assets = {
            "playground.html": ("text/html; charset=utf-8", fetch_asset("playground.html")),
            "studio.css": ("text/css; charset=utf-8", fetch_asset("studio.css?v=3")),
            "core.js": ("application/javascript; charset=utf-8", fetch_asset("project/core.js")),
            "studio.js": ("application/javascript; charset=utf-8", fetch_asset("studio.js?v=3")),
            "ddxplus.js": ("application/javascript; charset=utf-8", (ROOT_DIR / "data" / "ddxplus.js").read_text(encoding="utf-8")),
        }

        pg = context.new_page()
        def handle_route(route):
            url = route.request.url
            if "cloudflare" in url:
                return route.abort()
            for key, (ctype, body) in assets.items():
                if key in url:
                    return route.fulfill(status=200, content_type=ctype, body=body)
            return route.abort()

        pg.route("**/*", handle_route)
        try:
            pg.goto(base_url + "playground.html", wait_until="load", timeout=20000)
            pg.wait_for_timeout(1500)
            pg.screenshot(path=str(SHOT_DIR / "playground_bayes.png"), full_page=False)
            print("Saved screenshot: playground_bayes.png", flush=True)

            # 切换到 02 决策树
            btn_tree = pg.locator("button:has-text('02 决策树')").first
            if btn_tree.count() > 0:
                btn_tree.click()
                pg.wait_for_timeout(1000)
                pg.screenshot(path=str(SHOT_DIR / "playground_tree.png"), full_page=False)
                print("Saved screenshot: playground_tree.png", flush=True)

            # 切换到 03 实验对照并运行 1,000 例评估
            btn_eval_tab = pg.locator("button:has-text('03 实验对照')").first
            if btn_eval_tab.count() > 0:
                btn_eval_tab.click()
                pg.wait_for_timeout(800)
                run_eval_btn = pg.locator("button:has-text('运行 1,000 例评估')").first
                if run_eval_btn.count() > 0:
                    run_eval_btn.click()
                    pg.wait_for_timeout(1800)
                pg.screenshot(path=str(SHOT_DIR / "playground_eval.png"), full_page=False)
                print("Saved screenshot: playground_eval.png", flush=True)
        except Exception as exc:
            print("Playground screenshot warning:", exc, flush=True)
        finally:
            pg.close()
        browser.close()


def capture_terminal_screenshot():
    """运行真实 CLI 与测试命令并生成清晰的终端输出截图。"""
    cmd1 = subprocess.run(
        [sys.executable, str(LAB_DIR / "run.py"), "--case", "156", "--hide", "E_123"],
        capture_output=True, text=True, encoding="utf-8",
    )
    cmd2 = subprocess.run(
        [sys.executable, str(LAB_DIR / "test_lab.py")],
        capture_output=True, text=True, encoding="utf-8",
    )
    data1 = json.loads(cmd1.stdout)
    summary1 = {
        "case": data1["case"],
        "gold": data1["gold"],
        "posterior_top3": data1["posterior"][:3],
        "normalizer": round(data1["normalizer"], 6),
        "eliminated_vars": [x["variable"] for x in data1["elimination"]],
        "tree_prediction": data1["prediction"],
    }
    term_text = (
        "$ python python-lab/run.py --case 156 --hide E_123\n"
        + json.dumps(summary1, ensure_ascii=False, indent=2)
        + "\n\n$ python python-lab/test_lab.py\n"
        + cmd2.stderr.strip()
    )
    html_term = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<style>
body{{margin:0;padding:24px;background:#0f172a;color:#e2e8f0;font-family:"Cascadia Mono","Consolas","Microsoft YaHei",monospace}}
.win{{background:#1e293b;border:1px solid #334155;border-radius:12px;overflow:hidden;box-shadow:0 12px 30px rgba(0,0,0,.45)}}
.bar{{background:#0b1220;padding:10px 16px;display:flex;align-items:center;gap:8px;font-size:13px;color:#94a3b8;border-bottom:1px solid #334155}}
.dot{{width:11px;height:11px;border-radius:50%;display:inline-block}}
pre{{margin:0;padding:18px 20px;font-size:13px;line-height:1.52;white-space:pre-wrap;color:#e2e8f0}}
</style>
<div class="win">
<div class="bar"><span class="dot" style="background:#ef4444"></span><span class="dot" style="background:#f59e0b"></span><span class="dot" style="background:#22c55e"></span><span style="margin-left:8px">PowerShell — python-lab 实验校验与单元测试输出</span></div>
<pre>{term_text}</pre>
</div></html>"""
    tmp_html = SHOT_DIR / "_terminal.html"
    tmp_html.write_text(html_term, encoding="utf-8")
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge", headless=True)
        pg = b.new_page(viewport={"width": 1060, "height": 820})
        pg.goto(tmp_html.resolve().as_uri(), wait_until="load")
        pg.wait_for_timeout(200)
        pg.screenshot(path=str(SHOT_DIR / "cli_and_tests.png"), full_page=True)
        b.close()
    tmp_html.unlink(missing_ok=True)
    print("Saved screenshot: cli_and_tests.png", flush=True)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    SHOT_DIR.mkdir(parents=True, exist_ok=True)
    eval_json = json.loads((OUT_DIR / "case156_eval.json").read_text(encoding="utf-8"))
    full_json = json.loads((OUT_DIR / "full_case_study.json").read_text(encoding="utf-8"))

    plot_tutorial_confusion_matrices(eval_json)
    plot_tree_depth_ablation()
    plot_case0_progressive(full_json)
    plot_full49_comparison(full_json)
    plot_case7_pneumothorax(full_json)
    print("All 5 matplotlib figures saved to", FIG_DIR, flush=True)

    capture_screenshots()
    capture_terminal_screenshot()


if __name__ == "__main__":
    main()
