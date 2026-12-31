"""Restricted mathematical parsing for untrusted student/LLM expressions."""

import ast
import math
import re

import sympy as sp


# Dimensions are (mass, length, time, electric charge); scales convert to SI.
_UNITS = {
    "kg": ((1, 0, 0, 0), 1), "g": ((1, 0, 0, 0), 0.001),
    "m": ((0, 1, 0, 0), 1), "cm": ((0, 1, 0, 0), 0.01),
    "km": ((0, 1, 0, 0), 1000), "s": ((0, 0, 1, 0), 1),
    "m/s": ((0, 1, -1, 0), 1), "m/s^2": ((0, 1, -2, 0), 1),
    "N": ((1, 1, -2, 0), 1), "J": ((1, 2, -2, 0), 1),
    "C": ((0, 0, 0, 1), 1), "uC": ((0, 0, 0, 1), 1e-6),
    "nC": ((0, 0, 0, 1), 1e-9), "mC": ((0, 0, 0, 1), 1e-3),
    "V": ((1, 2, -2, -1), 1), "J/C": ((1, 2, -2, -1), 1),
    "N/C": ((1, 1, -2, -1), 1), "V/m": ((1, 1, -2, -1), 1),
    "F": ((-1, -2, 2, 2), 1), "uF": ((-1, -2, 2, 2), 1e-6),
    "C/m^2": ((0, -2, 0, 1), 1), "N*m^2/C^2": ((1, 3, -2, -2), 1),
    "N*m^2/C": ((1, 3, -2, -1), 1),
    "N*m^2*C^-2": ((1, 3, -2, -2), 1),
    "N*m^2*C^-1": ((1, 3, -2, -1), 1),
    "N*C^-1": ((1, 1, -2, -1), 1), "V*m^-1": ((1, 1, -2, -1), 1),
}
_UNIT_PATTERN = re.compile(
    r"(?:\s+|(?<=[0-9)]))(" + "|".join(re.escape(x) for x in sorted(_UNITS, key=len, reverse=True)) + r")$"
)
_SYMBOL = re.compile(r"[A-Za-z][A-Za-z0-9]{0,15}\Z")


def _split_unit(expression):
    expression = expression.strip().replace("⁻²", "^-2").replace("⁻¹", "^-1").replace("²", "^2").replace("**2", "^2").replace("μ", "u").replace("µ", "u").replace("·", "*").replace("−", "-")
    match = _UNIT_PATTERN.search(expression)
    if match:
        return expression[:match.start()].strip(), _UNITS[match.group(1)]
    return expression, None


def clean_math_expression(expression: str) -> str:
    """Normalize common notation; keep unit detection separate."""
    if not isinstance(expression, str):
        return ""
    expression, _ = _split_unit(expression)
    return expression.replace("^", "**").replace("×", "*").replace("÷", "/")


def _restricted_parse(expression, *, allow_symbols=False):
    if not expression or len(expression) > 200:
        raise ValueError("invalid expression length")
    tree = ast.parse(expression, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 64:
        raise ValueError("expression too complex")

    def visit(node, depth=0):
        if depth > 12:
            raise ValueError("expression too deep")
        if isinstance(node, ast.Constant):
            value = node.value
            if type(value) not in (int, float) or abs(value) > 1e100:
                raise ValueError("invalid numeric literal")
            if type(value) is float and not math.isfinite(value):
                raise ValueError("non-finite literal")
            return sp.Integer(value) if type(value) is int else sp.Rational(str(value))
        if isinstance(node, ast.Name):
            if node.id == "pi":
                return sp.pi
            if allow_symbols and _SYMBOL.fullmatch(node.id) and not node.id.startswith("_"):
                return sp.Symbol(node.id)
            raise ValueError("unknown name")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand, depth + 1)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp):
            a, b = visit(node.left, depth + 1), visit(node.right, depth + 1)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div) and b != 0:
                return a / b
            if isinstance(node.op, ast.Pow) and b.is_Integer and abs(b) <= 12:
                # Also cap nested expansions before constructing a power.
                if a.is_number and abs(a.evalf()) > 1e100:
                    raise ValueError("power base too large")
                return a ** b
        raise ValueError("unsupported mathematical syntax")

    return visit(tree.body)


def verify_equation_equivalence(student_expr: str, expected_expr: str) -> bool:
    try:
        student = _restricted_parse(student_expr.replace("^", "**"), allow_symbols=True)
        expected = _restricted_parse(expected_expr.replace("^", "**"), allow_symbols=True)
        return bool(sp.simplify(student - expected) == 0)
    except (ValueError, SyntaxError, TypeError, ArithmeticError, RecursionError):
        return False


def verify_numeric_answer(student_expr: str, expected_expr: str) -> bool:
    try:
        _, student_unit = _split_unit(student_expr)
        _, expected_unit = _split_unit(expected_expr)
        student = _restricted_parse(clean_math_expression(student_expr))
        expected = _restricted_parse(clean_math_expression(expected_expr))
        if expected_unit:
            if not student_unit or student_unit[0] != expected_unit[0]:
                return False
            student *= sp.Rational(str(student_unit[1]))
            expected *= sp.Rational(str(expected_unit[1]))
        # A unitless answer key cannot establish dimensional correctness.
        # Allow recognized student units in that case, comparing values as supplied.
        if not (student.is_real and expected.is_real):
            return False
        # A fixed absolute tolerance can accept wildly wrong microscopic
        # charges. Compare relative to the expected magnitude at SymPy precision;
        # an exact zero key requires a zero answer.
        return bool(sp.Abs(student - expected) <= sp.Rational(1, 10000) * sp.Abs(expected))
    except (ValueError, SyntaxError, TypeError, ArithmeticError, RecursionError, AttributeError):
        return False
