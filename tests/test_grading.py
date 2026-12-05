"""Tests for the graders in gen.py (the rules in PREREG.md). gen.py imports vLLM only inside main(), so these run
anywhere. Standard library only:  python -m unittest discover -s tests
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gen  # noqa: E402


class Boxed(unittest.TestCase):
    def test_takes_the_last_box(self):
        self.assertEqual(gen.last_boxed(r"first \boxed{12} then \boxed{34}"), "34")

    def test_nested_braces(self):
        self.assertEqual(gen.last_boxed(r"so \boxed{\frac{3}{4}}."), r"\frac{3}{4}")

    def test_no_box(self):
        self.assertIsNone(gen.last_boxed("the answer is 34"))

    def test_unclosed_box(self):
        self.assertIsNone(gen.last_boxed(r"\boxed{34"))
        self.assertIsNone(gen.last_boxed(r"\boxed"))


class Math(unittest.TestCase):
    def test_integers(self):
        self.assertTrue(gen.grade_math("204", "204"))
        self.assertTrue(gen.grade_math(" 0204 ", "204"))
        self.assertTrue(gen.grade_math("-7", "-7"))
        self.assertFalse(gen.grade_math("205", "204"))

    def test_integer_gold_needs_an_integer_answer(self):
        self.assertFalse(gen.grade_math("204.0", "204"))
        self.assertFalse(gen.grade_math("about 204", "204"))

    def test_no_answer_is_wrong(self):
        self.assertFalse(gen.grade_math(None, "204"))

    def test_units_and_spacing_are_ignored(self):
        self.assertTrue(gen.grade_math(r"\text{204}", "204"))
        self.assertTrue(gen.grade_math(r"2\,04", "204"))
        self.assertEqual(gen.norm_math(r"\dfrac{1}{2}"), r"\frac{1}{2}")
        self.assertEqual(gen.norm_math(r"$90^\circ$."), "90")


class MultipleChoice(unittest.TestCase):
    def test_answer_line_wins_over_a_later_letter(self):
        self.assertEqual(gen.grade_mcq("ANSWER: B. Option D looked tempting.", "B", "ABCD"), ("B", True))

    def test_last_answer_line_counts(self):
        self.assertEqual(gen.grade_mcq("ANSWER: A\nWait.\nANSWER: C", "C", "ABCD"), ("C", True))

    def test_bold_and_brackets(self):
        self.assertEqual(gen.grade_mcq("ANSWER: **(D)**", "D", "ABCD")[0], "D")

    def test_falls_back_to_the_last_standalone_letter(self):
        self.assertEqual(gen.grade_mcq("I pick C", "C", "ABCD"), ("C", True))

    def test_letters_inside_words_are_not_answers(self):
        self.assertEqual(gen.grade_mcq("no idea", "A", "ABCD"), (None, False))

    def test_letter_outside_the_options_is_ignored(self):
        self.assertEqual(gen.grade_mcq("ANSWER: J", "A", "ABCD")[0], None)
        self.assertEqual(gen.grade_mcq("ANSWER: J", "J", "ABCDEFGHIJ"), ("J", True))


if __name__ == "__main__":
    unittest.main()
