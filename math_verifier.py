import re

import sympy as sp


def clean_math_expression(
    expression: str
) -> str:

    if not expression:
        return ""

    expression = expression.strip()

    # LaTeX-ish replacements.
    expression = expression.replace(
        "^",
        "**"
    )

    expression = expression.replace(
        "×",
        "*"
    )

    expression = expression.replace(
        "÷",
        "/"
    )

    expression = re.sub(
        r"\\mathrm\{([^}]*)\}",
        r"\1",
        expression
    )

    # Remove common units.
    expression = re.sub(
        r"\b(m/s\^?2|m/s2|N|kg|m)\b",
        "",
        expression,
        flags=re.I
    )

    expression = expression.strip()

    return expression


def verify_equation_equivalence(
    student_expr: str,
    expected_expr: str
) -> bool:

    try:

        student_clean = clean_math_expression(
            student_expr
        )

        expected_clean = clean_math_expression(
            expected_expr
        )

        if not student_clean or not expected_clean:
            return False

        student = sp.sympify(
            student_clean
        )

        expected = sp.sympify(
            expected_clean
        )

        return bool(
            sp.simplify(
                student - expected
            ) == 0
        )

    except Exception:

        return False


def verify_numeric_answer(
    student_expr: str,
    expected_expr: str
) -> bool:

    try:

        student_clean = clean_math_expression(
            student_expr
        )

        expected_clean = clean_math_expression(
            expected_expr
        )

        student = sp.N(
            sp.sympify(
                student_clean
            )
        )

        expected = sp.N(
            sp.sympify(
                expected_clean
            )
        )

        return bool(
            sp.Abs(
                student - expected
            ) < sp.Float("1e-9")
        )

    except Exception:

        return False