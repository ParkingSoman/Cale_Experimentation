import unittest

from python_trace_grader import correct_python_7x2_output


class PythonTraceTest(unittest.TestCase):
    def test_correct_outputs(self):
        for text in (
            "14",
            "print(b) -> 14",
            "a = 7, b = a * 2, a = 1. The final printed value of `b` is **14**.",
            "It prints 14 because reassigning a does not change b.",
            "Output:\n```\n14\n```",
            "Answer: 2.\nCorrection: final answer is 14.",
        ):
            with self.subTest(text=text):
                self.assertTrue(correct_python_7x2_output(text))

    def test_incorrect_or_missing_outputs(self):
        for text in (
            "I considered 14. Final answer: 12.",
            "14.5",
            "-14",
            "Final answer: 14 + 2",
            "7 * 2 = 14. Final answer: 2.",
            "Output: 14\nFinal answer: 12",
            "Step 14: print(b)",
            "b = 7 * 2 = 14",
        ):
            with self.subTest(text=text):
                self.assertFalse(correct_python_7x2_output(text))
