import inspect
import unittest

from summit import ROLES, explain_prediction, predict_success


class SummitTests(unittest.TestCase):
    def test_signatures(self):
        for function in (predict_success, explain_prediction):
            params = inspect.signature(function).parameters
            self.assertEqual(tuple(params), ("peak_height", "season", "age", "sex", "oxygen", "role"))
            self.assertEqual(params["role"].default, "Climber")

    def test_reference_predictions(self):
        cases = [
            ((8000, "Spring", 35, "M", True), 0.5481646109464369),
            ((8000, "Spring", 35, "M", False), 0.2067143433562639),
            ((6000, "Autumn", 25, "F", False), 0.3211289124197879),
        ]
        for args, expected in cases:
            with self.subTest(args=args):
                score = predict_success(*args)
                self.assertIsInstance(score, float)
                self.assertAlmostEqual(score, expected, places=12)

    def test_inclusive_boundaries_and_roles(self):
        for role in ROLES:
            for height, age in ((5407, 15), (8850, 80)):
                with self.subTest(role=role, height=height, age=age):
                    score = predict_success(height, "Winter", age, "F", 0, role)
                    self.assertTrue(0 <= score <= 1)
        self.assertEqual(
            predict_success(8000, "Spring", 35, "M", True),
            predict_success(8000, "Spring", 35, "M", 1, "Climber"),
        )

    def test_invalid_input_rejected_by_both_functions(self):
        profile = (8000, "Spring", 35, "M", True, "Climber")
        invalid = (
            (0, (5406, 8851, "8000", float("nan"), float("inf"))),
            (1, ("Monsoon", None)),
            (2, (14, 81, "35", float("nan"), True)),
            (3, ("Unknown", None)),
            (4, (2, -1, 0.5, "False", None)),
            (5, ("Unsupported", None)),
        )
        for function in (predict_success, explain_prediction):
            for index, values in invalid:
                for value in values:
                    with self.subTest(function=function.__name__, index=index, value=value):
                        args = profile[:index] + (value,) + profile[index + 1:]
                        with self.assertRaises(ValueError):
                            function(*args)

    def test_explanation(self):
        lines = explain_prediction(8000, "Spring", 35, "M", True)
        self.assertIsInstance(lines, list)
        self.assertTrue(all(isinstance(line, str) and line for line in lines))
        self.assertIn("55%", lines[0])
        self.assertIn("21%", lines[1])
        self.assertIn("7500", lines[2])
        at_minimum = explain_prediction(5407, "Summer", 65, "F", False)
        self.assertEqual(len(at_minimum), 4)
        self.assertIn("65", at_minimum[2])


if __name__ == "__main__":
    unittest.main()
