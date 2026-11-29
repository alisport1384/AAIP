"""Hardened AST-Only Python/SymPy Mathematical & Calculation Sandbox (AAIP Phase 5).

Security invariants (hardened against CVE-2026-55546, isidori #265, Lyapunov #243, resuscipack #15):
1. ZERO `eval()`, ZERO `exec()`, ZERO `sympy.sympify()` or `sympy.parse_expr()` on raw strings!
2. Parses ONLY via `ast.parse(..., mode="eval")` and walks a strictly allowlisted AST.
3. Rejects ALL dunder names (`__`), attribute access (`obj.attr`), subscripts, lambdas,
   comprehensions, imports, format strings, and unknown identifiers before evaluation.
4. Enforces strict anti-DoS caps on expression length, AST node count, nesting depth,
   exponent bounds, nested power/exp towers (`9**9**9`, `exp(exp(100))`), factorial bounds,
   and intermediate result magnitude (`<= 1e300`) across BinOp, UnaryOp, AND Call nodes.
5. Supports exact arithmetic, Persian digits/operators, percentages, finance/stats,
   unit conversions, Jalali<->Gregorian dates, and safe AST-constructed SymPy algebra
   (`solve`, `simplify`, `expand`, `factor`, `diff`, `integrate`).
"""

from __future__ import annotations

import ast
import math
import re
import statistics
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any, Final

from aaip.tools.jalali import gregorian_to_jalali, is_jalali_leap_year, jalali_to_gregorian

MAX_EXPR_CHARS: Final[int] = 512
MAX_AST_NODES: Final[int] = 150
MAX_AST_DEPTH: Final[int] = 16
MAX_MAGNITUDE: Final[float] = 1e300
MAX_FLOAT_EXPONENT: Final[float] = 200.0
MAX_INT_EXPONENT: Final[int] = 1000
MAX_EXP_ARG: Final[float] = 500.0
MAX_FACTORIAL_N: Final[int] = 170
MAX_COMB_N: Final[int] = 1000

_DIGIT_AND_OP_TRANS = str.maketrans(
    {
        "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
        "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
        "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
        "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
        "×": "*", "÷": "/", "−": "-", "–": "-", "—": "-",
        "٬": "", "،": ",", "٫": ".",
    }
)

# Comma thousands separator ONLY when clearly formatting a number like `1,250,000` (not `round(1.23, 2)`)
_THOUSANDS_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}(?:,\d{3})*(?!\d))")
# Convert standalone percentage literals like `15%` -> `(15/100)` without touching modulo `10 % 3`
_PERCENT_LITERAL_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%(?!\s*[\d(A-Za-z_])")

_CONSTANTS: Final[dict[str, float]] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
    "phi": (1.0 + math.sqrt(5.0)) / 2.0,
}

_SYMBOLIC_FUNCTIONS: Final[frozenset[str]] = frozenset(
    {"solve", "simplify", "expand", "factor", "diff", "integrate"}
)

# Unit conversion linear factors to canonical base unit per dimension
_UNIT_BASES: Final[dict[str, tuple[str, float]]] = {
    # Length -> meter
    "mm": ("length", 0.001), "cm": ("length", 0.01), "m": ("length", 1.0),
    "km": ("length", 1000.0), "inch": ("length", 0.0254), "in": ("length", 0.0254),
    "ft": ("length", 0.3048), "yard": ("length", 0.9144), "yd": ("length", 0.9144),
    "mile": ("length", 1609.344), "mi": ("length", 1609.344),
    # Mass -> kilogram
    "mg": ("mass", 1e-6), "g": ("mass", 1e-3), "kg": ("mass", 1.0),
    "ton": ("mass", 1000.0), "t": ("mass", 1000.0),
    "oz": ("mass", 0.028349523125), "lb": ("mass", 0.45359237),
    # Data -> byte (binary IEC / standard computing)
    "b": ("data", 1.0), "kb": ("data", 1024.0), "mb": ("data", 1024.0 ** 2),
    "gb": ("data", 1024.0 ** 3), "tb": ("data", 1024.0 ** 4),
    # Time -> second
    "ms": ("time", 0.001), "s": ("time", 1.0), "sec": ("time", 1.0),
    "min": ("time", 60.0), "h": ("time", 3600.0), "hr": ("time", 3600.0),
    "day": ("time", 86400.0), "week": ("time", 604800.0),
    # Persian currency -> rial
    "rial": ("irr", 1.0), "irr": ("irr", 1.0), "ریال": ("irr", 1.0),
    "toman": ("irr", 10.0), "irt": ("irr", 10.0), "تومان": ("irr", 10.0),
}


class CalculationSecurityError(ValueError):
    """Raised when an expression violates AST sandbox or anti-DoS security boundaries."""


@dataclass
class CalculationResult:
    """Structured calculation output matching AAIP Phase-2 `calculate` tool contract."""

    status: str  # "ok" | "error"
    expression: str
    result: str = ""
    exact: str = ""
    numeric_value: float | int | None = None
    error_code: str | None = None
    error: str | None = None

    def to_tool_payload(self) -> dict[str, Any]:
        if self.status == "ok":
            payload: dict[str, Any] = {
                "status": "ok",
                "expression": self.expression,
                "result": self.result,
                "exact": self.exact,
            }
            if self.numeric_value is not None:
                payload["numeric_value"] = self.numeric_value
            return payload
        return {
            "status": "error",
            "expression": self.expression,
            "error_code": self.error_code or "calculation_error",
            "error": self.error or "Calculation failed.",
        }


def _check_finite_magnitude(val: float | int, context: str = "value") -> float | int:
    if isinstance(val, bool):
        raise CalculationSecurityError(f"Boolean value not permitted in {context}.")
    if isinstance(val, int):
        if abs(val) > int(1e300):
            raise CalculationSecurityError(f"Integer magnitude overflow in {context}.")
        return val
    if not math.isfinite(val):
        raise CalculationSecurityError(f"Non-finite result ({val}) in {context}.")
    if abs(val) > MAX_MAGNITUDE:
        raise CalculationSecurityError(f"Magnitude exceeds safety limit in {context}.")
    return val


def _format_number(val: float | int, precision: int) -> tuple[str, str, float | int]:
    """Return `(rounded_str, exact_str, numeric_value)` without ugly binary float tails."""
    if isinstance(val, int):
        return str(val), str(val), val

    _check_finite_magnitude(val, "output")
    # Clean exact integer float (e.g. `47190000.0` -> `"47190000"`)
    if abs(val - round(val)) <= 1e-12 and abs(val) < 1e15:
        as_int = int(round(val))
        return str(as_int), str(as_int), as_int

    try:
        dec = Decimal(str(val))
        if precision == 0:
            q = dec.quantize(Decimal("1"), rounding=ROUND_HALF_UP)
        else:
            quant = Decimal("1." + "0" * precision)
            q = dec.quantize(quant, rounding=ROUND_HALF_UP)
        rounded_str = format(q.normalize(), "f")
        if "." in rounded_str:
            rounded_str = rounded_str.rstrip("0").rstrip(".")
        if rounded_str == "-0":
            rounded_str = "0"
    except InvalidOperation:
        rounded_str = f"{val:.{precision}f}".rstrip("0").rstrip(".")

    exact_str = f"{val:.12g}"
    return rounded_str, exact_str, float(rounded_str)


def _preprocess_expression(expr: str) -> str:
    """Normalize Persian digits/operators and safe math shorthands without losing semantics."""
    s = (expr or "").strip()
    if not s:
        raise ValueError("Expression must be non-empty.")
    if len(s) > MAX_EXPR_CHARS:
        raise CalculationSecurityError(f"Expression exceeds max length ({MAX_EXPR_CHARS} chars).")

    # Block obvious dunder / control patterns immediately
    if "__" in s:
        raise CalculationSecurityError("Dunder identifiers (`__`) are forbidden in calculator.")

    s = s.translate(_DIGIT_AND_OP_TRANS)
    # Remove thousands commas ONLY outside function call argument commas when pattern matches `\d,\d{3}`
    # Skip if inside a multi-arg function like `convert(...)` / `to_jalali(...)` where args can be 4 digits
    if not re.search(r"\b(?:to_jalali|to_gregorian|days_between_jalali|mean|median|stdev|pstdev|variance|pvariance|sum|min|max|gcd|lcm|comb|perm|compound|pct_change|discount|vat|round)\s*\(", s):
        s = _THOUSANDS_COMMA_RE.sub("", s)

    # Convert caret exponent `^` -> `**`
    s = s.replace("^", "**")
    # Convert standalone percentage `15%` -> `(15/100)`
    s = _PERCENT_LITERAL_RE.sub(r"(\1/100)", s)

    # Support simple single `=` equation syntax like `2*x + 5 = 17` -> `solve((2*x + 5) - (17), x)`
    if "=" in s and "==" not in s and "!=" not in s and "<=" not in s and ">=" not in s:
        parts = s.split("=")
        if len(parts) == 2 and parts[0].strip() and parts[1].strip():
            # Infer single unknown variable if present (default `x`)
            ident_matches = re.findall(r"\b([A-Za-z])\b", s)
            unknowns = [v for v in dict.fromkeys(ident_matches) if v not in {"e"}]
            var_name = unknowns[0] if unknowns else "x"
            s = f"solve(({parts[0].strip()}) - ({parts[1].strip()}), {var_name})"

    return s


def _validate_ast_structure(tree: ast.AST) -> None:
    """Walk the AST checking node count, nesting depth, forbidden nodes & nested-power DoS."""
    node_count = 0

    def _walk(node: ast.AST, depth: int, in_exponent: bool) -> None:
        nonlocal node_count
        node_count += 1
        if node_count > MAX_AST_NODES:
            raise CalculationSecurityError(f"Expression exceeds AST node cap ({MAX_AST_NODES}).")
        if depth > MAX_AST_DEPTH:
            raise CalculationSecurityError(f"Expression exceeds AST nesting cap ({MAX_AST_DEPTH}).")

        # Strict AST node allowlist
        allowed = (
            ast.Expression,
            ast.Constant,
            ast.Name,
            ast.Load,
            ast.UnaryOp,
            ast.UAdd,
            ast.USub,
            ast.BinOp,
            ast.Add,
            ast.Sub,
            ast.Mult,
            ast.Div,
            ast.FloorDiv,
            ast.Mod,
            ast.Pow,
            ast.Call,
            ast.List,
            ast.Tuple,
        )
        if not isinstance(node, allowed):
            raise CalculationSecurityError(
                f"Forbidden syntax in calculator expression: {type(node).__name__}"
            )

        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float, str)) or isinstance(node.value, bool):
                raise CalculationSecurityError(
                    f"Unsupported literal type: {type(node.value).__name__}"
                )
            if isinstance(node.value, (int, float)):
                _check_finite_magnitude(node.value, "literal")
            elif isinstance(node.value, str) and len(node.value) > 32:
                raise CalculationSecurityError("String literal too long.")

        elif isinstance(node, ast.Name):
            if "__" in node.id:
                raise CalculationSecurityError(f"Forbidden identifier: {node.id!r}")

        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            # Defend against nested power towers like `9**9**9` or `2**2**100`
            if in_exponent:
                raise CalculationSecurityError("Nested power towers (`a**b**c`) are forbidden (DoS protection).")
            _walk(node.left, depth + 1, in_exponent=False)
            _walk(node.right, depth + 1, in_exponent=True)
            return

        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise CalculationSecurityError("Only direct allowlisted function names may be called.")
            if node.keywords:
                raise CalculationSecurityError("Keyword arguments are not supported in calculator.")
            fname = node.func.id.lower()
            # Defend against nested `exp(exp(...))` DoS (Lyapunov #243)
            if fname == "exp" and in_exponent:
                raise CalculationSecurityError("Nested `exp(exp(...))` is forbidden (DoS protection).")
            next_exp = in_exponent or (fname == "exp")
            for arg in node.args:
                _walk(arg, depth + 1, in_exponent=next_exp)
            return

        for child in ast.iter_child_nodes(node):
            _walk(child, depth + 1, in_exponent=in_exponent)

    _walk(tree, depth=0, in_exponent=False)


def _convert_unit(value: float, from_unit: str, to_unit: str) -> float:
    f_u = from_unit.strip().lower()
    t_u = to_unit.strip().lower()
    if f_u == t_u:
        return value

    # Temperature special cases
    temp_aliases = {"c": "c", "celsius": "c", "f": "f", "fahrenheit": "f", "k": "k", "kelvin": "k"}
    if f_u in temp_aliases and t_u in temp_aliases:
        fu, tu = temp_aliases[f_u], temp_aliases[t_u]
        if fu == "c":
            c_val = value
        elif fu == "f":
            c_val = (value - 32.0) * 5.0 / 9.0
        else:
            c_val = value - 273.15
        if tu == "c":
            return c_val
        if tu == "f":
            return c_val * 9.0 / 5.0 + 32.0
        return c_val + 273.15

    if f_u not in _UNIT_BASES or t_u not in _UNIT_BASES:
        raise ValueError(f"Unsupported unit conversion: {from_unit!r} -> {to_unit!r}")
    dim_f, factor_f = _UNIT_BASES[f_u]
    dim_t, factor_t = _UNIT_BASES[t_u]
    if dim_f != dim_t:
        raise ValueError(f"Incompatible unit dimensions: {from_unit!r} ({dim_f}) vs {to_unit!r} ({dim_t})")
    return value * factor_f / factor_t


def _safe_pow(base: float | int, exp: float | int) -> float | int:
    _check_finite_magnitude(base, "pow base")
    _check_finite_magnitude(exp, "pow exponent")
    if isinstance(base, int) and isinstance(exp, int) and exp >= 0:
        if abs(base) > 10 and exp > MAX_FLOAT_EXPONENT:
            raise CalculationSecurityError(f"Exponent {exp} exceeds safety limit for base {base}.")
        if exp > MAX_INT_EXPONENT:
            raise CalculationSecurityError(f"Integer exponent {exp} exceeds safety limit ({MAX_INT_EXPONENT}).")
        # Estimate bit growth before computing huge integers!
        if abs(base) > 1 and exp * math.log10(abs(base)) > 300:
            raise CalculationSecurityError("Power result would exceed 10^300 safety limit.")
        return _check_finite_magnitude(base ** exp, "pow")

    if abs(float(exp)) > MAX_FLOAT_EXPONENT:
        raise CalculationSecurityError(f"Exponent {exp} exceeds safety limit ({MAX_FLOAT_EXPONENT}).")
    if float(base) < 0 and not float(exp).is_integer():
        raise ValueError("Cannot raise negative real number to fractional power.")
    if abs(float(base)) > 1.0 and float(exp) > 0 and float(exp) * math.log10(abs(float(base))) > 300:
        raise CalculationSecurityError("Power result would exceed 10^300 safety limit.")
    res = float(base) ** float(exp)
    return _check_finite_magnitude(res, "pow")


def _ast_to_sympy(node: ast.AST, variables: dict[str, float | int]) -> Any:
    """Safely construct a SymPy expression purely from an allowlisted AST (ZERO parse_expr/sympify!)."""
    import sympy as sp

    if isinstance(node, ast.Constant):
        if isinstance(node.value, int):
            return sp.Integer(node.value)
        if isinstance(node.value, float):
            return sp.Rational(str(node.value))
        raise CalculationSecurityError("String constants are not valid inside symbolic expressions.")

    if isinstance(node, ast.Name):
        ident = node.id
        if ident in variables:
            val = variables[ident]
            return sp.Integer(val) if isinstance(val, int) else sp.Rational(str(val))
        if ident == "pi":
            return sp.pi
        if ident == "e":
            return sp.E
        if len(ident) <= 16 and ident.isidentifier():
            return sp.Symbol(ident, real=True)
        raise CalculationSecurityError(f"Invalid symbol name: {ident!r}")

    if isinstance(node, ast.UnaryOp):
        operand = _ast_to_sympy(node.operand, variables)
        if isinstance(node.op, ast.UAdd):
            return operand
        if isinstance(node.op, ast.USub):
            return -operand
        raise CalculationSecurityError("Unsupported unary operator in symbolic expression.")

    if isinstance(node, ast.BinOp):
        left = _ast_to_sympy(node.left, variables)
        right = _ast_to_sympy(node.right, variables)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.Pow):
            if right.is_number and abs(float(right.evalf())) > 20:
                raise CalculationSecurityError("Symbolic exponent exceeds safety bound (20).")
            return left ** right
        raise CalculationSecurityError("Unsupported binary operator in symbolic expression.")

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fname = node.func.id.lower()
        sym_fn_map = {
            "sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
            "exp": sp.exp, "log": sp.log, "ln": sp.log, "abs": sp.Abs,
        }
        if fname not in sym_fn_map or len(node.args) != 1:
            raise CalculationSecurityError(f"Function {fname!r} not permitted inside symbolic expression.")
        return sym_fn_map[fname](_ast_to_sympy(node.args[0], variables))

    raise CalculationSecurityError(f"Unsupported symbolic AST node: {type(node).__name__}")


def _eval_symbolic_call(
    fname: str,
    arg_nodes: list[ast.expr],
    variables: dict[str, float | int],
    precision: int,
) -> CalculationResult:
    """Execute `solve`, `simplify`, `expand`, `factor`, `diff`, `integrate` via AST-to-SymPy."""
    import sympy as sp

    if not arg_nodes:
        raise ValueError(f"{fname}() requires at least 1 argument.")

    if fname == "solve":
        if len(arg_nodes) >= 2 and isinstance(arg_nodes[1], ast.Name):
            target_name = arg_nodes[1].id
            filtered_vars = {k: v for k, v in variables.items() if k != target_name}
            expr_sym = _ast_to_sympy(arg_nodes[0], filtered_vars)
            target_sym = sp.Symbol(target_name, real=True)
        else:
            expr_sym = _ast_to_sympy(arg_nodes[0], variables)
            free = sorted(expr_sym.free_symbols, key=lambda s: s.name)
            if not free:
                raise ValueError("No unknown variable found to solve.")
            target_sym = free[0]
        solutions = sp.solve(expr_sym, target_sym)
        fmt_sols: list[str] = []
        for sol in solutions:
            if sol.is_real is False:
                fmt_sols.append(str(sol))
            else:
                try:
                    num = float(sol.evalf())
                    r_str, _, _ = _format_number(num, precision)
                    fmt_sols.append(r_str)
                except Exception:
                    fmt_sols.append(str(sol))
        res_str = "[" + ", ".join(fmt_sols) + "]"
        exact_str = str(solutions)
        return CalculationResult(status="ok", expression=fname, result=res_str, exact=exact_str)

    if fname in {"diff", "integrate"}:
        if len(arg_nodes) >= 2 and isinstance(arg_nodes[1], ast.Name):
            var_name = arg_nodes[1].id
            filtered_vars = {k: v for k, v in variables.items() if k != var_name}
            expr_sym = _ast_to_sympy(arg_nodes[0], filtered_vars)
            var_sym = sp.Symbol(var_name, real=True)
        else:
            expr_sym = _ast_to_sympy(arg_nodes[0], variables)
            free = sorted(expr_sym.free_symbols, key=lambda s: s.name)
            if not free:
                raise ValueError(f"{fname}() requires a variable.")
            var_sym = free[0]
        out = sp.diff(expr_sym, var_sym) if fname == "diff" else sp.integrate(expr_sym, var_sym)
        return CalculationResult(status="ok", expression=fname, result=str(out), exact=str(out))

    expr_sym = _ast_to_sympy(arg_nodes[0], variables)
    if fname == "simplify":
        out = sp.simplify(expr_sym)
    elif fname == "expand":
        out = sp.expand(expr_sym)
    elif fname == "factor":
        out = sp.factor(expr_sym)
    else:
        raise CalculationSecurityError(f"Unsupported symbolic op: {fname}")

    return CalculationResult(status="ok", expression=fname, result=str(out), exact=str(out))


class _SafeNumericEvaluator:
    """Strictly allowlisted AST evaluator for numeric, financial, stats, unit & Jalali operations."""

    def __init__(self, variables: dict[str, float | int]) -> None:
        self.variables = dict(variables)

    def _flatten_nums(self, args: list[Any]) -> list[float]:
        out: list[float] = []
        for a in args:
            if isinstance(a, (list, tuple)):
                for item in a:
                    if isinstance(item, (int, float)) and not isinstance(item, bool):
                        out.append(float(item))
                    else:
                        raise ValueError("Statistical sequence must contain only numbers.")
            elif isinstance(a, (int, float)) and not isinstance(a, bool):
                out.append(float(a))
            else:
                raise ValueError("Numeric argument expected.")
        if not out:
            raise ValueError("At least one numeric argument is required.")
        return out

    def eval_node(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return self.eval_node(node.body)

        if isinstance(node, ast.Constant):
            return node.value

        if isinstance(node, ast.List):
            return [self.eval_node(e) for e in node.elts]

        if isinstance(node, ast.Tuple):
            return tuple(self.eval_node(e) for e in node.elts)

        if isinstance(node, ast.Name):
            if node.id in self.variables:
                return _check_finite_magnitude(self.variables[node.id], f"var {node.id}")
            low = node.id.lower()
            if low in _CONSTANTS:
                return _CONSTANTS[low]
            raise ValueError(f"Unknown identifier: {node.id!r}")

        if isinstance(node, ast.UnaryOp):
            v = self.eval_node(node.operand)
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                raise ValueError("Unary operator requires numeric operand.")
            if isinstance(node.op, ast.UAdd):
                return _check_finite_magnitude(+v, "unary +")
            if isinstance(node.op, ast.USub):
                return _check_finite_magnitude(-v, "unary -")
            raise CalculationSecurityError("Unsupported unary operator.")

        if isinstance(node, ast.BinOp):
            left = self.eval_node(node.left)
            right = self.eval_node(node.right)
            if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
                raise ValueError("Binary arithmetic requires numeric operands.")
            if isinstance(node.op, ast.Add):
                return _check_finite_magnitude(left + right, "add")
            if isinstance(node.op, ast.Sub):
                return _check_finite_magnitude(left - right, "sub")
            if isinstance(node.op, ast.Mult):
                return _check_finite_magnitude(left * right, "mul")
            if isinstance(node.op, ast.Div):
                if right == 0:
                    raise ZeroDivisionError("Division by zero.")
                return _check_finite_magnitude(left / right, "div")
            if isinstance(node.op, ast.FloorDiv):
                if right == 0:
                    raise ZeroDivisionError("Floor division by zero.")
                return _check_finite_magnitude(left // right, "floordiv")
            if isinstance(node.op, ast.Mod):
                if right == 0:
                    raise ZeroDivisionError("Modulo by zero.")
                return _check_finite_magnitude(left % right, "mod")
            if isinstance(node.op, ast.Pow):
                return _safe_pow(left, right)
            raise CalculationSecurityError("Unsupported binary operator.")

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fname = node.func.id.lower()
            args = [self.eval_node(a) for a in node.args]
            return self._call_function(fname, args)

        raise CalculationSecurityError(f"Disallowed AST node: {type(node).__name__}")

    def _call_function(self, fname: str, args: list[Any]) -> Any:
        # Pure single-argument math functions
        if fname == "abs" and len(args) == 1:
            return _check_finite_magnitude(abs(args[0]), "abs")
        if fname == "sqrt" and len(args) == 1:
            if args[0] < 0:
                raise ValueError("sqrt() domain error: negative input.")
            return _check_finite_magnitude(math.sqrt(args[0]), "sqrt")
        if fname == "cbrt" and len(args) == 1:
            return _check_finite_magnitude(math.cbrt(args[0]), "cbrt")
        if fname == "floor" and len(args) == 1:
            return math.floor(args[0])
        if fname == "ceil" and len(args) == 1:
            return math.ceil(args[0])
        if fname == "round" and len(args) in {1, 2}:
            return round(args[0], int(args[1])) if len(args) == 2 else round(args[0])
        if fname == "exp" and len(args) == 1:
            if float(args[0]) > MAX_EXP_ARG:
                raise CalculationSecurityError(f"exp() argument exceeds safety bound ({MAX_EXP_ARG}).")
            return _check_finite_magnitude(math.exp(args[0]), "exp")
        if fname in {"ln", "log"}:
            if len(args) == 1:
                if args[0] <= 0:
                    raise ValueError("log() domain error: non-positive input.")
                return _check_finite_magnitude(math.log(args[0]), "log")
            if len(args) == 2:
                if args[0] <= 0 or args[1] <= 0 or args[1] == 1:
                    raise ValueError("log(x, base) domain error.")
                return _check_finite_magnitude(math.log(args[0], args[1]), "log")
        if fname == "log10" and len(args) == 1:
            if args[0] <= 0:
                raise ValueError("log10() domain error.")
            return _check_finite_magnitude(math.log10(args[0]), "log10")
        if fname == "log2" and len(args) == 1:
            if args[0] <= 0:
                raise ValueError("log2() domain error.")
            return _check_finite_magnitude(math.log2(args[0]), "log2")
        if fname in {"sin", "cos", "tan", "asin", "acos", "atan", "radians", "degrees"} and len(args) == 1:
            fn = getattr(math, fname)
            return _check_finite_magnitude(fn(args[0]), fname)
        if fname == "pow" and len(args) == 2:
            return _safe_pow(args[0], args[1])

        # Combinatorics & integer math (strictly bounded against DoS!)
        if fname == "factorial" and len(args) == 1:
            n = args[0]
            if not isinstance(n, int) or n < 0:
                raise ValueError("factorial() requires a non-negative integer.")
            if n > MAX_FACTORIAL_N:
                raise CalculationSecurityError(f"factorial({n}) exceeds safety cap ({MAX_FACTORIAL_N}).")
            return _check_finite_magnitude(math.factorial(n), "factorial")
        if fname == "comb" and len(args) == 2:
            n, k = args
            if not (isinstance(n, int) and isinstance(k, int)) or n < 0 or k < 0:
                raise ValueError("comb(n, k) requires non-negative integers.")
            if n > MAX_COMB_N:
                raise CalculationSecurityError(f"comb() n={n} exceeds safety cap ({MAX_COMB_N}).")
            return _check_finite_magnitude(math.comb(n, k), "comb")
        if fname == "perm" and len(args) == 2:
            n, k = args
            if not (isinstance(n, int) and isinstance(k, int)) or n < 0 or k < 0:
                raise ValueError("perm(n, k) requires non-negative integers.")
            if n > MAX_FACTORIAL_N:
                raise CalculationSecurityError(f"perm() n={n} exceeds safety cap ({MAX_FACTORIAL_N}).")
            return _check_finite_magnitude(math.perm(n, k), "perm")
        if fname == "gcd" and len(args) >= 2:
            if not all(isinstance(a, int) for a in args):
                raise ValueError("gcd() requires integers.")
            return math.gcd(*args)
        if fname == "lcm" and len(args) >= 2:
            if not all(isinstance(a, int) for a in args):
                raise ValueError("lcm() requires integers.")
            return _check_finite_magnitude(math.lcm(*args), "lcm")

        # Financial helpers
        if fname == "pct_change" and len(args) == 2:
            old_v, new_v = float(args[0]), float(args[1])
            if old_v == 0:
                raise ZeroDivisionError("pct_change() old value cannot be zero.")
            return _check_finite_magnitude(((new_v - old_v) / old_v) * 100.0, "pct_change")
        if fname == "compound" and len(args) == 3:
            principal, rate, periods = float(args[0]), float(args[1]), float(args[2])
            factor = _safe_pow(1.0 + rate, periods)
            return _check_finite_magnitude(principal * float(factor), "compound")
        if fname == "discount" and len(args) == 2:
            return _check_finite_magnitude(float(args[0]) * (1.0 - float(args[1]) / 100.0), "discount")
        if fname == "vat" and len(args) == 2:
            return _check_finite_magnitude(float(args[0]) * (1.0 + float(args[1]) / 100.0), "vat")

        # Statistics
        if fname == "sum":
            return _check_finite_magnitude(sum(self._flatten_nums(args)), "sum")
        if fname == "mean":
            return _check_finite_magnitude(statistics.mean(self._flatten_nums(args)), "mean")
        if fname == "median":
            return _check_finite_magnitude(statistics.median(self._flatten_nums(args)), "median")
        if fname == "stdev":
            nums = self._flatten_nums(args)
            if len(nums) < 2:
                raise ValueError("stdev() requires at least 2 numbers.")
            return _check_finite_magnitude(statistics.stdev(nums), "stdev")
        if fname == "pstdev":
            nums = self._flatten_nums(args)
            return _check_finite_magnitude(statistics.pstdev(nums), "pstdev")
        if fname == "variance":
            nums = self._flatten_nums(args)
            if len(nums) < 2:
                raise ValueError("variance() requires at least 2 numbers.")
            return _check_finite_magnitude(statistics.variance(nums), "variance")
        if fname == "pvariance":
            nums = self._flatten_nums(args)
            return _check_finite_magnitude(statistics.pvariance(nums), "pvariance")
        if fname == "min":
            return _check_finite_magnitude(min(self._flatten_nums(args)), "min")
        if fname == "max":
            return _check_finite_magnitude(max(self._flatten_nums(args)), "max")

        # Unit conversions
        if fname == "convert" and len(args) == 3:
            val, fu, tu = args
            if not isinstance(val, (int, float)) or not isinstance(fu, str) or not isinstance(tu, str):
                raise ValueError("convert(value, from_unit, to_unit) requires (number, str, str).")
            return _check_finite_magnitude(_convert_unit(float(val), fu, tu), "convert")

        # Exact Jalali <-> Gregorian calendar functions
        if fname == "to_jalali" and len(args) == 3:
            jy, jm, jd = gregorian_to_jalali(int(args[0]), int(args[1]), int(args[2]))
            return f"{jy:04d}-{jm:02d}-{jd:02d}"
        if fname == "to_gregorian" and len(args) == 3:
            g = jalali_to_gregorian(int(args[0]), int(args[1]), int(args[2]))
            return g.isoformat()
        if fname == "is_jalali_leap" and len(args) == 1:
            return "true" if is_jalali_leap_year(int(args[0])) else "false"
        if fname == "days_between_jalali" and len(args) == 6:
            d1 = jalali_to_gregorian(int(args[0]), int(args[1]), int(args[2]))
            d2 = jalali_to_gregorian(int(args[3]), int(args[4]), int(args[5]))
            return (d2 - d1).days

        raise CalculationSecurityError(f"Function {fname!r} is not allowlisted in AAIP calculator.")


def calculate(
    expression: str,
    *,
    variables: dict[str, int | float] | None = None,
    precision: int = 6,
) -> CalculationResult:
    """Safely evaluate a math, financial, statistical, algebraic, unit or Jalali expression."""
    bounded_prec = max(0, min(int(precision), 15))
    clean_vars: dict[str, float | int] = {}
    if variables:
        for k, v in variables.items():
            if not isinstance(k, str) or not k.isidentifier() or "__" in k:
                return CalculationResult(
                    status="error",
                    expression=str(expression),
                    error_code="security_blocked",
                    error=f"Invalid variable name: {k!r}",
                )
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                return CalculationResult(
                    status="error",
                    expression=str(expression),
                    error_code="invalid_variable",
                    error=f"Variable {k!r} must be a finite number.",
                )
            clean_vars[k] = v

    try:
        preprocessed = _preprocess_expression(expression)
        tree = ast.parse(preprocessed, mode="eval")
        _validate_ast_structure(tree)

        # Symbolic top-level call (`solve`, `simplify`, `expand`, `factor`, `diff`, `integrate`)
        if (
            isinstance(tree.body, ast.Call)
            and isinstance(tree.body.func, ast.Name)
            and tree.body.func.id.lower() in _SYMBOLIC_FUNCTIONS
        ):
            sym_res = _eval_symbolic_call(
                tree.body.func.id.lower(),
                tree.body.args,
                clean_vars,
                bounded_prec,
            )
            sym_res.expression = expression
            return sym_res

        evaluator = _SafeNumericEvaluator(clean_vars)
        raw_val = evaluator.eval_node(tree)

        if isinstance(raw_val, str):
            return CalculationResult(
                status="ok",
                expression=expression,
                result=raw_val,
                exact=raw_val,
            )
        if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
            rounded_str, exact_str, num_val = _format_number(raw_val, bounded_prec)
            return CalculationResult(
                status="ok",
                expression=expression,
                result=rounded_str,
                exact=exact_str,
                numeric_value=num_val,
            )

        return CalculationResult(
            status="error",
            expression=expression,
            error_code="unsupported_result",
            error=f"Unsupported calculation output type: {type(raw_val).__name__}",
        )
    except CalculationSecurityError as exc:
        return CalculationResult(
            status="error",
            expression=str(expression),
            error_code="security_blocked",
            error=str(exc),
        )
    except ZeroDivisionError as exc:
        return CalculationResult(
            status="error",
            expression=str(expression),
            error_code="division_by_zero",
            error=str(exc),
        )
    except (SyntaxError, ValueError, TypeError) as exc:
        return CalculationResult(
            status="error",
            expression=str(expression),
            error_code="invalid_expression",
            error=str(exc),
        )
