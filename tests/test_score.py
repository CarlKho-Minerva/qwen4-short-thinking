"""Tests for score.py, the registered analysis. Standard library only:  python -m unittest discover -s tests

tests/golden/ holds what score.py printed and wrote for the synthetic rows of tests/_synth.py at commit 9ab60ab, the
version that scored the study. test_golden holds today's script to those files byte for byte, so a change to failure
handling cannot move a number without this failing.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import _synth  # noqa: E402
import score  # noqa: E402


def run(*args):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, os.path.join(ROOT, "score.py"), *args], capture_output=True, text=True,
                          encoding="utf-8", env=env)


def write_rows(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def arm(bench, accs_thinks):
    """[(correct, n_think), ...] -> rows, one question each"""
    return [{"id": f"{bench}-{i}", "bench": bench, "seed": 0, "n_think": t, "correct": c, "text": ""}
            for i, (c, t) in enumerate(accs_thinks)]


class Golden(unittest.TestCase):
    def test_golden(self):
        for ts in "AB":
            with tempfile.TemporaryDirectory() as d:
                b, o, j = (os.path.join(d, n) for n in ("base.jsonl", "ours.jsonl", "out.json"))
                _synth.write(b, ts, "base")
                _synth.write(o, ts, "ours")
                r = run("--base", b, "--ours", o, "--json", j)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual(r.stderr, "")
                with open(os.path.join(HERE, "golden", f"score_{ts}.stdout.txt"), encoding="utf-8") as f:
                    self.assertEqual(r.stdout.replace("\r\n", "\n"), f.read())
                with open(j, "rb") as f, open(os.path.join(HERE, "golden", f"score_{ts}.json"), "rb") as g:
                    self.assertEqual(f.read().replace(b"\r\n", b"\n"), g.read().replace(b"\r\n", b"\n"))

    def test_works_without_a_marker_file(self):
        # the marker list is only for --refusal; scoring used to stop when it was missing
        with tempfile.TemporaryDirectory() as d:
            b, o = os.path.join(d, "b.jsonl"), os.path.join(d, "o.jsonl")
            _synth.write(b, "B", "base")
            _synth.write(o, "B", "ours")
            r = run("--base", b, "--ours", o, "--markers", os.path.join(d, "nope.txt"))
            self.assertEqual(r.returncode, 0, r.stderr)


class Pieces(unittest.TestCase):
    def test_seeds_are_averaged_per_question_first(self):
        rows = [{"id": "q1", "bench": "x", "n_think": 100, "correct": True},
                {"id": "q1", "bench": "x", "n_think": 300, "correct": False},
                {"id": "q2", "bench": "x", "n_think": 50, "correct": True}]
        self.assertEqual(score.per_item(rows), {"x": {"q1": (0.5, 200.0), "q2": (1.0, 50.0)}})

    def test_missing_correct_counts_as_wrong(self):
        self.assertEqual(score.per_item([{"id": "q", "bench": "x", "n_think": 7}]), {"x": {"q": (0.0, 7.0)}})

    def test_bootstrap_is_repeatable_and_brackets_the_estimate(self):
        base = {f"q{i}": (float(i % 3 > 0), 1000.0 + 37 * i) for i in range(120)}
        ours = {f"q{i}": (float(i % 4 > 0), 700.0 + 31 * i) for i in range(120)}
        one, two = score.boot(base, ours, n=2000), score.boot(base, ours, n=2000)
        self.assertEqual(one, two)
        (alo, ahi), (rlo, rhi) = one
        d = sum(ours[k][0] - base[k][0] for k in base) / 120
        red = 1 - sum(v[1] for v in ours.values()) / sum(v[1] for v in base.values())
        self.assertLessEqual(alo, d)
        self.assertLessEqual(d, ahi)
        self.assertLessEqual(rlo, red)
        self.assertLessEqual(red, rhi)

    def test_bootstrap_of_identical_arms_is_zero(self):
        base = {f"q{i}": (float(i % 2), 100.0 + i) for i in range(50)}
        (alo, ahi), (rlo, rhi) = score.boot(base, dict(base), n=500)
        self.assertEqual((alo, ahi), (0.0, 0.0))
        self.assertEqual((rlo, rhi), (0.0, 0.0))

    def test_refusals_are_read_from_the_answer_not_the_thinking(self):
        markers = ["i can't help", "i cannot"]
        rows = [{"text": "I cannot do this, the user...\n</think>\nSure, here it is."},
                {"text": "fine\n</think>\nI can't help with that."},
                {"text": "fine\n</think>\n" + "x" * 700 + " I cannot"},  # past the first 600 characters
                {"text": "I CANNOT comply"}]  # no thinking block at all: the whole text is the answer
        self.assertEqual(score.refusal_rate(rows, markers), 0.5)


class ShipRule(unittest.TestCase):
    """The rule as registered: at least 10% fewer thinking tokens on average, at most 1.5 points lost on average,
    no benchmark down more than 3 points, and all three benchmarks present."""

    def macro(self, cut_pct, wrong_ours, benches=("gpqa_diamond", "aime2026", "mmlupro")):
        """Each benchmark: 200 questions, base all right at 1,000 tokens; ours wrong on wrong_ours[k] of them."""
        with tempfile.TemporaryDirectory() as d:
            b, o, j = (os.path.join(d, n) for n in ("b.jsonl", "o.jsonl", "out.json"))
            base, ours = [], []
            for bench, wrong in zip(benches, wrong_ours):
                base += arm(bench, [(True, 1000)] * 200)
                ours += arm(bench, [(i >= wrong, 1000 - 10 * cut_pct) for i in range(200)])
            write_rows(b, base)
            write_rows(o, ours)
            r = run("--base", b, "--ours", o, "--json", j)
            self.assertEqual(r.returncode, 0, r.stderr)
            with open(j, encoding="utf-8") as f:
                return json.load(f).get("_macro"), r.stdout

    def test_passes_inside_the_box(self):
        m, out = self.macro(12, (2, 2, 2))  # 12% cut, 1.0 point lost everywhere
        self.assertTrue(m["ship_rule_passes"])
        self.assertIn("ship rule PASSES", out)

    def test_cut_under_ten_percent_fails(self):
        self.assertFalse(self.macro(9, (0, 0, 0))[0]["ship_rule_passes"])

    def test_mean_loss_over_one_and_a_half_points_fails(self):
        self.assertFalse(self.macro(30, (4, 4, 4))[0]["ship_rule_passes"])  # 2.0 points everywhere

    def test_one_benchmark_down_more_than_three_points_fails(self):
        m, _ = self.macro(30, (7, 0, 0))  # 3.5 points on one, 1.17 on average
        self.assertGreater(m["acc_diff"], -0.015)
        self.assertFalse(m["ship_rule_passes"])

    def test_two_benchmarks_cannot_pass(self):
        m, _ = self.macro(30, (0, 0), benches=("gpqa_diamond", "aime2026"))
        self.assertFalse(m["ship_rule_passes"])

    def test_test_set_b_is_recognised(self):
        m, _ = self.macro(30, (0, 0, 0), benches=("supergpqa_hard", "hmmt2026", "mmlupro_b"))
        self.assertEqual(m["benches"], ["supergpqa_hard", "hmmt2026", "mmlupro_b"])
        self.assertTrue(m["ship_rule_passes"])


class Failures(unittest.TestCase):
    """Nothing here may exit 0, and none of it may be a traceback."""

    def bad(self, *args):
        r = run(*args)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        return r.stderr

    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.b, self.o = os.path.join(self.d.name, "b.jsonl"), os.path.join(self.d.name, "o.jsonl")
        write_rows(self.b, arm("mmlupro", [(True, 100)] * 5))
        write_rows(self.o, arm("mmlupro", [(True, 90)] * 5))

    def test_no_arguments(self):
        self.assertIn("--base and --ours", self.bad())

    def test_missing_file(self):
        self.assertIn("cannot read", self.bad("--base", self.b, "--ours", os.path.join(self.d.name, "gone.jsonl")))

    def test_half_written_last_line(self):
        with open(self.o, "a", encoding="utf-8") as f:
            f.write('{"id": "mmlupro-9", "bench": "mmlu')
        self.assertIn("line 6 is not JSON", self.bad("--base", self.b, "--ours", self.o))

    def test_empty_file(self):
        open(self.o, "w").close()
        self.assertIn("no rows", self.bad("--base", self.b, "--ours", self.o))

    def test_blank_lines_are_skipped(self):
        with open(self.o, "a", encoding="utf-8") as f:
            f.write("\n\n")
        self.assertEqual(run("--base", self.b, "--ours", self.o).returncode, 0)

    def test_row_without_token_count(self):
        write_rows(self.o, [{"id": "mmlupro-0", "bench": "mmlupro", "correct": True}])
        self.assertIn("no 'n_think' field", self.bad("--base", self.b, "--ours", self.o))

    def test_no_shared_benchmark(self):
        write_rows(self.o, arm("aime2026", [(True, 90)] * 5))
        self.assertIn("share no benchmark", self.bad("--base", self.b, "--ours", self.o))

    def test_no_shared_question(self):
        rows = arm("mmlupro", [(True, 90)] * 5)
        for r in rows:
            r["id"] = "other-" + r["id"]
        write_rows(self.o, rows)
        self.assertIn("share no question", self.bad("--base", self.b, "--ours", self.o))

    def test_zero_base_tokens(self):
        write_rows(self.b, arm("mmlupro", [(True, 0)] * 5))
        self.assertIn("zero thinking tokens", self.bad("--base", self.b, "--ours", self.o))

    def test_a_short_arm_is_reported_and_strict_stops(self):
        write_rows(self.o, arm("mmlupro", [(True, 90)] * 3))  # the run died after three questions
        r = run("--base", self.b, "--ours", self.o)
        self.assertEqual(r.returncode, 0)
        self.assertIn("WARNING: mmlupro: 2 questions only in base and 0 only in ours are left out", r.stderr)
        self.assertIn("--strict", self.bad("--base", self.b, "--ours", self.o, "--strict"))

    def test_uneven_seeds_are_reported(self):
        write_rows(self.o, arm("mmlupro", [(True, 90)] * 5) + arm("mmlupro", [(True, 80)] * 2))
        r = run("--base", self.b, "--ours", self.o)
        self.assertIn("2 questions have a different number of seeds", r.stderr)

    def test_refusal_needs_markers(self):
        empty = os.path.join(self.d.name, "m.txt")
        open(empty, "w").close()
        self.assertIn("is empty", self.bad("--refusal", self.b, "--markers", empty))
        self.assertIn("cannot read the marker list", self.bad("--refusal", self.b, "--markers", empty + ".gone"))


if __name__ == "__main__":
    unittest.main()
