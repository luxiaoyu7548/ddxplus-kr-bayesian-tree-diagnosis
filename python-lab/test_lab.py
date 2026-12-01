"""针对 data.py、bayes.py、tree.py、run.py 与 full_ddxplus.py 的自动化测试套件。"""
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
ROOT_DIR = LAB_DIR.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from bayes import estimate_network, infer, multiply, restrict, sum_out
from build_docx_report import DOCX_PATH, latex_to_unicode
from data import age_group, load_dataset
from full_ddxplus import (
    RAW_DIR,
    estimate_full_network,
    fast_rank_diseases,
    load_metadata,
    load_raw_case,
    parse_evidence_tokens,
    prepare_fast_scorer,
)
from tree import build_tree, entropy, predict, rules, score_split, tree_size


class TestDataModule(unittest.TestCase):
    def test_age_group_boundaries(self):
        self.assertEqual(age_group(0), "未成年")
        self.assertEqual(age_group(17), "未成年")
        self.assertEqual(age_group(18), "18–39")
        self.assertEqual(age_group(39), "18–39")
        self.assertEqual(age_group(40), "40–64")
        self.assertEqual(age_group(64), "40–64")
        self.assertEqual(age_group(65), "65+")
        self.assertEqual(age_group(110), "65+")

    def test_load_dataset_shapes(self):
        train, test, features, labels = load_dataset()
        self.assertEqual(len(train), 4000)
        self.assertEqual(len(test), 1000)
        self.assertEqual(len(features), 16)
        self.assertEqual(len(labels), 5)
        sample = train[0]
        self.assertIn("age", sample["x"])
        self.assertIn("sex", sample["x"])
        for feat in features:
            self.assertIn(sample["x"][feat], (0, 1))


class TestBayesModule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.test, cls.features, cls.labels = load_dataset()
        cls.network = estimate_network(cls.train, cls.features, cls.labels, alpha=1.0)

    def test_cpt_normalization(self):
        prior_sum = sum(self.network["Disease"]["cpt"].values())
        self.assertAlmostEqual(prior_sum, 1.0, places=9)
        for feat in self.features:
            cpt = self.network[feat]["cpt"]
            for label in self.labels:
                self.assertAlmostEqual(cpt[label, 0] + cpt[label, 1], 1.0, places=9)

    def test_factor_operations(self):
        scope, table = restrict(("A", "B"), {("x", 0): 0.2, ("x", 1): 0.8, ("y", 0): 0.6, ("y", 1): 0.4}, {"B": 1})
        self.assertEqual(scope, ("A",))
        self.assertEqual(table, {("x",): 0.8, ("y",): 0.4})

        m_scope, m_table = multiply((("A",), {("x",): 0.5, ("y",): 0.5}), (("A", "B"), {("x", 1): 0.8, ("y", 0): 0.6}))
        self.assertEqual(m_scope, ("A", "B"))
        self.assertAlmostEqual(m_table[("x", 1)], 0.4)
        self.assertAlmostEqual(m_table[("y", 0)], 0.3)

        s_scope, s_table = sum_out((("A", "B"), {("x", 0): 0.2, ("x", 1): 0.8}), "B")
        self.assertEqual(s_scope, ("A",))
        self.assertAlmostEqual(s_table[("x",)], 1.0)

    def test_infer_complete_and_missing(self):
        case156 = self.test[156]
        ev_full = {k: case156["x"][k] for k in self.features}
        post_full, z_full, trace_full = infer(self.network, "Disease", ev_full)
        self.assertEqual(trace_full, [])
        self.assertAlmostEqual(sum(p for _, p in post_full), 1.0, places=9)
        self.assertGreater(z_full, 0)
        self.assertEqual(post_full[0][0], "urti")

        ev_missing = {k: v for k, v in ev_full.items() if k != "E_123"}
        post_miss, _, trace_miss = infer(self.network, "Disease", ev_missing)
        self.assertEqual(len(trace_miss), 1)
        self.assertEqual(trace_miss[0]["variable"], "E_123")
        self.assertAlmostEqual(sum(p for _, p in post_miss), 1.0, places=9)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            estimate_network([], self.features, self.labels)
        with self.assertRaises(ValueError):
            estimate_network(self.train, self.features, self.labels, alpha=0)
        with self.assertRaises(ValueError):
            infer(self.network, "Unknown", {})
        with self.assertRaises(ValueError):
            infer(self.network, "Disease", {"Disease": "urti"})
        with self.assertRaises(ValueError):
            infer(self.network, "Disease", {"E_201": 99})
        with self.assertRaises(ValueError):
            infer(self.network, "Disease", {}, order=["E_201"])


class TestTreeModule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.test, cls.features, cls.labels = load_dataset()
        cls.all_feats = dict(cls.features, age="年龄段", sex="性别")
        cls.tree = build_tree(cls.train, cls.all_feats, max_depth=4, min_leaf=8)

    def test_entropy_and_split(self):
        pure = [{"label": "a"}, {"label": "a"}]
        mixed = [{"label": "a"}, {"label": "b"}]
        self.assertAlmostEqual(entropy(pure), 0.0)
        self.assertAlmostEqual(entropy(mixed), 1.0)
        gain, groups = score_split(self.train, "E_123")
        self.assertGreater(gain, 0)
        self.assertEqual(sum(len(g) for g in groups.values()), len(self.train))

    def test_tree_size_and_rules_consistency(self):
        sz = tree_size(self.tree)
        r = rules(self.tree)
        self.assertEqual(len(r), sz["leaves"])
        self.assertEqual(sum(item["n"] for item in r), len(self.train))
        self.assertLessEqual(sz["depth"], 4)

    def test_fallback_on_missing_and_unseen(self):
        case = dict(self.test[156]["x"])
        del case["E_123"]
        res_missing = predict(self.tree, case)
        self.assertTrue(res_missing["fallback"])
        self.assertEqual(res_missing["n"], 4000)

        case_unseen = dict(self.test[156]["x"])
        case_unseen["E_123"] = 999
        res_unseen = predict(self.tree, case_unseen)
        self.assertTrue(res_unseen["fallback"])

    def test_invalid_tree_params(self):
        with self.assertRaises(ValueError):
            build_tree([], self.all_feats)
        with self.assertRaises(ValueError):
            build_tree(self.train, self.all_feats, max_depth=-1)
        with self.assertRaises(ValueError):
            build_tree(self.train, self.all_feats, min_leaf=0)


class TestCliAndFullDataset(unittest.TestCase):
    def test_run_py_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            html_path = Path(tmp) / "report.html"
            proc = subprocess.run(
                [sys.executable, str(LAB_DIR / "run.py"), "--case", "156", "--evaluate", "--html", str(html_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            data = json.loads(proc.stdout)
            self.assertEqual(data["case"], "test-156")
            self.assertEqual(data["gold"], "urti")
            self.assertGreater(data["evaluation"]["贝叶斯网络"]["accuracy"], 0.95)
            self.assertTrue(html_path.exists())

    def test_run_py_cli_error_paths(self):
        proc = subprocess.run(
            [sys.executable, str(LAB_DIR / "run.py"), "--case", "9999"],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertNotEqual(proc.returncode, 0)

    def test_full_ddxplus_consistency(self):
        if not (RAW_DIR / "train.csv").exists():
            self.skipTest("缺少完整 train.csv")
        _, _, binary_features, labels = load_metadata(RAW_DIR)
        self.assertEqual(len(labels), 49)
        self.assertEqual(len(binary_features), 208)

        net_full, stats = estimate_full_network(RAW_DIR / "train.csv", binary_features, labels, alpha=1.0)
        self.assertEqual(stats["train_rows"], 1025602)
        scorer = prepare_fast_scorer(net_full, binary_features)
        bin_set = set(binary_features)

        case0 = load_raw_case(RAW_DIR / "test.csv", 0)
        self.assertEqual(case0["pathology"], "GERD")
        ev0_dict = {feat: (1 if feat in set(case0["evidences"]) else 0) for feat in binary_features}
        post0, _, _ = infer(net_full, "Disease", ev0_dict)
        ranked0 = fast_rank_diseases(scorer, [t for t in case0["evidences"] if t in bin_set])
        self.assertEqual(post0[0][0], ranked0[0][0])
        self.assertEqual(post0[0][0], "GERD")


class TestDocxReport(unittest.TestCase):
    def test_latex_fallback_and_docx_integrity(self):
        # 校验平衡括号公式兜底转换不会残留原始 LaTeX 指令
        frac_out = latex_to_unicode(r"P(D = d) = \frac{\text{count}(D = d) + \alpha}{N + \alpha \cdot K}")
        self.assertNotIn(r"\frac", frac_out)
        self.assertNotIn(r"\text", frac_out)
        under_out = latex_to_unicode(r"\log P(d, E) = \underbrace{\log P(d) + \sum_{f=1}^{208} \log P(E_f=0 \mid d)}_{\text{base\_log}[d]}")
        self.assertNotIn(r"\underbrace", under_out)
        self.assertIn("base_log[d]", under_out)
        self.assertEqual(latex_to_unicode(r"2^d"), "2ᵈ")
        self.assertEqual(latex_to_unicode(r"99.999999992\%"), "99.999999992%")
        self.assertEqual(latex_to_unicode(r"E_j \in \{0, 1\}"), "Eⱼ ∈ {0, 1}")

        # 校验已生成的 Word 报告中包含原生 OMML 公式，且非代码正文文本无残留 LaTeX / Markdown 标记
        self.assertTrue(DOCX_PATH.exists(), "Word 实验报告文件不存在")
        from lxml import etree

        with zipfile.ZipFile(DOCX_PATH) as z:
            root = etree.fromstring(z.read("word/document.xml"))
        w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
        m_ns = "http://schemas.openxmlformats.org/officeDocument/2006/math"
        self.assertGreater(len(root.findall(f".//{{{m_ns}}}oMath")), 30)
        self.assertEqual(len(root.findall(f".//{{{m_ns}}}oMathPara")), 3)

        for run in root.findall(f".//{{{w_ns}}}r"):
            rfonts = run.find(f"{{{w_ns}}}rPr/{{{w_ns}}}rFonts")
            if rfonts is not None and rfonts.get(f"{{{w_ns}}}ascii") == "Consolas":
                continue
            txt = "".join(t.text or "" for t in run.findall(f"{{{w_ns}}}t"))
            for bad in (r"\frac", r"\underbrace", r"\%", "**", "$"):
                self.assertNotIn(bad, txt, f"发现未转换标记 {bad!r} 于文本 {txt!r}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
