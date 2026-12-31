import unittest
from math_verifier import verify_numeric_answer, verify_equation_equivalence


class MathVerifierTests(unittest.TestCase):
    def test_arithmetic_and_rounding(self):
        self.assertTrue(verify_numeric_answer("2+3", "5"))
        self.assertTrue(verify_numeric_answer("0.333333", "1/3"))
        self.assertTrue(verify_numeric_answer("9.81 m/s^2", "9.81"))

    def test_units(self):
        self.assertFalse(verify_numeric_answer("10 kg", "10 N"))
        self.assertTrue(verify_numeric_answer("100 cm", "1 m"))
        self.assertFalse(verify_numeric_answer("1", "1 m"))

    def test_electrostatic_units(self):
        self.assertTrue(verify_numeric_answer("2 µC", "2e-6 C"))
        self.assertTrue(verify_numeric_answer("5 V/m", "5 N/C"))
        self.assertFalse(verify_numeric_answer("5 C", "5 N"))
        self.assertFalse(verify_numeric_answer("2e-19 C", "1e-19 C"))
        self.assertTrue(verify_numeric_answer("1.00001e-19 C", "1e-19 C"))

    def test_compact_units_from_ocr_and_typed_answers(self):
        self.assertTrue(verify_numeric_answer("2C", "2 C"))
        self.assertTrue(verify_numeric_answer("2µC", "2e-6 C"))
        self.assertTrue(verify_numeric_answer("(2+3)N", "5 N"))
        self.assertFalse(verify_numeric_answer("2C", "2 N"))
        self.assertFalse(verify_numeric_answer("2abcC", "2 C"))
        self.assertTrue(verify_numeric_answer("8.99e9 N·m²·C⁻²", "8.99e9 N*m^2/C^2"))
        self.assertFalse(verify_numeric_answer("8.99e9 N*m^2*C^-1", "8.99e9 N*m^2/C^2"))

    def test_disallowed_syntax(self):
        for answer in ["f(1)", "[1]", "x.y", "2**10000000", "1/0"]:
            self.assertFalse(verify_numeric_answer(answer, "1"))

    def test_symbolic_equivalence(self):
        self.assertTrue(verify_equation_equivalence("m*a", "a*m"))
        self.assertFalse(verify_equation_equivalence("x+1", "x+2"))


if __name__ == "__main__":
    unittest.main()
