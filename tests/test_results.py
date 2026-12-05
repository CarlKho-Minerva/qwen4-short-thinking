"""The published numbers must follow from the result files. Standard library only.

Three checks, none of which needs a GPU or the locked test rows:
  1. every results/*/*.json: its averages and its verdict are what the registered rule gives on its own per-benchmark
     numbers;
  2. README.md's result table says what those files say;
  3. the paper's numbers.tex and tables are what paper/make_tables.py writes from those files today.
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRIMARY = [["gpqa_diamond", "aime2026", "mmlupro"], ["supergpqa_hard", "hmmt2026", "mmlupro_b"]]

# README row label start, test set -> result file
README_ROWS = [
    ("1. Adapter trained", "A", "attempt1/main_concise.json"),
    ('2. "Tail-trim" adapter', "A", "attempt2/main_tail.json"),
    ("3. The tail-trim adapter at 1.05x", "B", "attempt3/main_tldr_B.json"),
    ("3. Same model", "A", "attempt3/main_tldr_A.json"),
    ("Base model, `low`", "A", "attempt1/base_low_vs_high.json"),
    ("Base model, `low`", "B", "attempt3/B_base_low_vs_high.json"),
]


def load(rel):
    with open(os.path.join(ROOT, "results", rel), encoding="utf-8") as f:
        return json.load(f)


class ResultFiles(unittest.TestCase):
    def test_every_file_agrees_with_itself(self):
        files = sorted(glob.glob(os.path.join(ROOT, "results", "*", "*.json")))
        self.assertGreaterEqual(len(files), 13)
        for path in files:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            with self.subTest(file=os.path.relpath(path, ROOT)):
                for bench, r in d.items():
                    if bench.startswith("_"):
                        continue
                    self.assertAlmostEqual(r["acc_diff"], r["acc_ours"] - r["acc_base"], places=12)
                    self.assertAlmostEqual(r["reduction"], 1 - r["think_ours"] / r["think_base"], places=12)
                    self.assertLessEqual(r["acc_diff_ci"][0], r["acc_diff_ci"][1])
                    self.assertLessEqual(r["reduction_ci"][0], r["reduction_ci"][1])
                    self.assertGreater(r["n"], 0)
                m = d.get("_macro")
                if m is None:
                    continue
                self.assertIn(m["benches"], PRIMARY)
                self.assertAlmostEqual(m["reduction"], sum(d[b]["reduction"] for b in m["benches"]) / 3, places=12)
                self.assertAlmostEqual(m["acc_diff"], sum(d[b]["acc_diff"] for b in m["benches"]) / 3, places=12)
                self.assertEqual(m["worst_acc_diff"], min(d[b]["acc_diff"] for b in m["benches"]))
                want = m["reduction"] >= 0.10 and m["acc_diff"] >= -0.015 and m["worst_acc_diff"] >= -0.03
                self.assertEqual(m["ship_rule_passes"], want)

    def test_the_three_deciding_runs_failed_and_low_effort_met_the_numbers(self):
        for rel in ("attempt1/main_concise.json", "attempt2/main_tail.json", "attempt3/main_tldr_B.json"):
            self.assertFalse(load(rel)["_macro"]["ship_rule_passes"], rel)
        for rel in ("attempt1/base_low_vs_high.json", "attempt3/B_base_low_vs_high.json"):
            self.assertTrue(load(rel)["_macro"]["ship_rule_passes"], rel)


class Readme(unittest.TestCase):
    def test_table_matches_the_result_files(self):
        with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
            rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in f if line.startswith("| ")]
        for start, test_set, rel in README_ROWS:
            hit = [r for r in rows if r[0].startswith(start) and r[1].startswith(test_set)]
            with self.subTest(row=start, test_set=test_set):
                self.assertEqual(len(hit), 1, f"README row not found once: {start} / {test_set}")
                _, _, cut, acc, worst, rule = hit[0]
                m = load(rel)["_macro"]
                self.assertEqual(cut, f"{100 * m['reduction']:.1f}%")
                # a loss too small to show prints as "-0.0", which is how the README writes attempt 2
                self.assertEqual(acc, f"{100 * m['acc_diff']:+.1f}")
                self.assertEqual(worst, f"{100 * m['worst_acc_diff']:+.1f}")
                self.assertEqual(rule == "fails", not m["ship_rule_passes"])
                if m["ship_rule_passes"]:
                    self.assertEqual(rule, "meets the numbers")


class Paper(unittest.TestCase):
    def test_tables_are_rebuilt_identically(self):
        with tempfile.TemporaryDirectory() as d:
            shutil.copytree(os.path.join(ROOT, "results"), os.path.join(d, "results"))
            os.makedirs(os.path.join(d, "paper"))
            for name in ("make_tables.py", "prereg_numbers.json"):
                shutil.copy(os.path.join(ROOT, "paper", name), os.path.join(d, "paper", name))
            r = subprocess.run([sys.executable, os.path.join(d, "paper", "make_tables.py")], capture_output=True,
                               text=True, encoding="utf-8", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            for name in ("numbers.tex", "tab_summary.tex", "tab_detail.tex"):
                with open(os.path.join(d, "paper", name), "rb") as new, \
                        open(os.path.join(ROOT, "paper", name), "rb") as old:
                    self.assertEqual(new.read().replace(b"\r\n", b"\n"), old.read().replace(b"\r\n", b"\n"),
                                     f"paper/{name} is not what make_tables.py writes from results/ today")

    def test_every_macro_the_paper_uses_is_defined(self):
        with open(os.path.join(ROOT, "paper", "numbers.tex"), encoding="utf-8") as f:
            defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", f.read()))
        self.assertGreater(len(defined), 50)
        with open(os.path.join(ROOT, "paper", "main.tex"), encoding="utf-8") as f:
            tex = f.read()
        own = set(re.findall(r"\\(?:re)?newcommand\{?\\([A-Za-z]+)", tex))
        for name in sorted(defined):
            self.assertNotIn(name, own, f"\\{name} is defined in both numbers.tex and main.tex")


if __name__ == "__main__":
    unittest.main()
