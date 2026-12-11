"""Vector fields as expression strings that outside reachability tools can read.

CORA (MATLAB) and JuliaReach (Julia) need the vector field in their own language; a Python
callable cannot be handed over. :class:`VectorFieldExpression` holds one expression per
state component in a small neutral syntax and prints it for each tool:

- names ``x1 .. xn`` (state), ``u1 .. um`` (input), ``w1 .. wk`` (disturbance), ``pi``;
- numbers, ``+ - * /``, ``**`` (power), unary minus, parentheses;
- the functions ``sin cos tan exp log sqrt atan tanh sinh cosh``.

The strings are parsed with :mod:`ast` (never evaluated by Python), so anything else is
refused. :meth:`VectorFieldExpression.check` compares the expression with a Python vector
field at random points, so a mistyped expression is caught before a tool runs it.
"""

from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass

import numpy as np

__all__ = ["VectorFieldExpression"]

FUNCTIONS = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
    "atan": np.arctan,
    "tanh": np.tanh,
    "sinh": np.sinh,
    "cosh": np.cosh,
}
_NAME = re.compile(r"^([xuw])([1-9][0-9]*)$")
_BINOPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "^"}


def _parse(text: str):
    """The expression tree of ``text``: tuples ``("num", v)``, ``("var", kind, i)`` (``i``
    from 1), ``("pi",)``, ``("neg", a)``, ``("bin", op, a, b)``, ``("call", name, a)``."""
    try:
        node = ast.parse(text.strip(), mode="eval").body
    except SyntaxError as err:
        raise ValueError(f"cannot parse {text!r}: {err.msg}") from None

    def walk(e):
        if isinstance(e, ast.Constant) and isinstance(e.value, (int, float)):
            if isinstance(e.value, bool):
                raise ValueError(f"booleans are not allowed in {text!r}")
            try:
                v = float(e.value)
            except OverflowError:
                v = float("inf")
            if not np.isfinite(v):
                raise ValueError(f"number out of range in {text!r}")
            return ("num", v)
        if isinstance(e, ast.Name):
            if e.id == "pi":
                return ("pi",)
            m = _NAME.match(e.id)
            if not m:
                raise ValueError(f"unknown name {e.id!r} in {text!r} (use x1.., u1.., w1.., pi)")
            return ("var", m.group(1), int(m.group(2)))
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, (ast.USub, ast.UAdd)):
            a = walk(e.operand)
            return ("neg", a) if isinstance(e.op, ast.USub) else a
        if isinstance(e, ast.BinOp) and type(e.op) in _BINOPS:
            return ("bin", _BINOPS[type(e.op)], walk(e.left), walk(e.right))
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id in FUNCTIONS:
            if len(e.args) != 1 or e.keywords:
                raise ValueError(f"{e.func.id} takes one argument in {text!r}")
            return ("call", e.func.id, walk(e.args[0]))
        raise ValueError(f"unsupported construct {ast.dump(e)[:60]!r} in {text!r}")

    return walk(node)


def _vars(tree, out):
    if tree[0] == "var":
        out.add((tree[1], tree[2]))
    for a in tree[1:]:
        if isinstance(a, tuple):
            _vars(a, out)
    return out


def _print(tree, name) -> str:
    """Print ``tree`` with ``name(kind, i)`` for variables (fully parenthesised)."""
    t = tree[0]
    if t == "num":
        return repr(tree[1])
    if t == "pi":
        return "pi"
    if t == "var":
        return name(tree[1], tree[2])
    if t == "neg":
        return f"(-{_print(tree[1], name)})"
    if t == "bin":
        b = tree[3]
        if b[0] == "neg" and b[1][0] == "num":
            b = ("num", -b[1][1])
        if tree[1] == "^" and b[0] == "num" and b[1] == int(b[1]) and abs(b[1]) < 2**31:
            # integer exponent printed as an integer (x^2, not x^2.0: Taylor models and
            # negative bases need the integer power); negative ones in parentheses
            return f"({_print(tree[2], name)} ^ ({int(b[1])}))"
        return f"({_print(tree[2], name)} {tree[1]} {_print(b, name)})"
    return f"{tree[1]}({_print(tree[2], name)})"


def _eval(tree, x, u, w):
    t = tree[0]
    if t == "num":
        return tree[1]
    if t == "pi":
        return np.pi
    if t == "var":
        return {"x": x, "u": u, "w": w}[tree[1]][:, tree[2] - 1]
    if t == "neg":
        return -_eval(tree[1], x, u, w)
    if t == "bin":
        a, b = _eval(tree[2], x, u, w), _eval(tree[3], x, u, w)
        return {"+": np.add, "-": np.subtract, "*": np.multiply, "/": np.divide}.get(
            tree[1], np.power
        )(a, b)
    return FUNCTIONS[tree[1]](_eval(tree[2], x, u, w))


@dataclass(frozen=True)
class VectorFieldExpression:
    """:math:`\\dot x = f(x, u, w)` as one expression string per state component.

    ``components[i]`` is :math:`f_{i+1}` in the neutral syntax of this module; ``n_u`` and
    ``n_w`` are the input and disturbance sizes (names beyond them are refused). Calling the
    object evaluates :math:`f` on rows with NumPy, like a ddma vector field.
    """

    components: tuple
    n_u: int = 0
    n_w: int = 0

    def __post_init__(self):
        comps = tuple(str(c) for c in self.components)
        object.__setattr__(self, "components", comps)
        if not comps:
            raise ValueError("a vector field needs at least one component")
        trees = tuple(_parse(c) for c in comps)
        sizes = {"x": len(comps), "u": int(self.n_u), "w": int(self.n_w)}
        for c, tr in zip(comps, trees):
            for kind, i in _vars(tr, set()):
                if i > sizes[kind]:
                    raise ValueError(f"{kind}{i} in {c!r} exceeds the size {sizes[kind]}")
        object.__setattr__(self, "_trees", trees)

    @property
    def n_x(self) -> int:
        """Number of states."""
        return len(self.components)

    @property
    def key(self) -> str:
        """A short hash of the expression and sizes (a name for the tools' caches)."""
        text = "|".join(self.components) + f"|{self.n_u}|{self.n_w}"
        return hashlib.sha1(text.encode()).hexdigest()[:12]

    def __call__(self, x, u=None, w=None) -> np.ndarray:
        """:math:`f(x, u, w)` for rows ``x`` (K, n_x), ``u`` (K, n_u), ``w`` (K, n_w)."""
        x = np.atleast_2d(np.asarray(x, float))
        K = x.shape[0]
        u = (
            np.zeros((K, self.n_u))
            if u is None
            else np.broadcast_to(np.asarray(u, float), (K, self.n_u))
        )
        w = (
            np.zeros((K, self.n_w))
            if w is None
            else np.broadcast_to(np.asarray(w, float), (K, self.n_w))
        )
        cols = [np.broadcast_to(_eval(t, x, u, w), (K,)) for t in self._trees]
        return np.stack(cols, axis=1).astype(float)

    def julia_function(self, name: str) -> str:
        """A Julia in-place function ``name(dx, x, p, t)`` on the state augmented with the
        input and the disturbance, ``z = (x, u, w)``, whose last ``n_u + n_w`` components are
        constant (derivative zero); the form JuliaReach's Taylor-model method needs."""
        n, m = self.n_x, self.n_u

        def name_of(kind, i):
            return f"x[{i + {'x': 0, 'u': n, 'w': n + m}[kind]}]"

        lines = [f"function {name}(dx, x, p, t)"]
        for i, tr in enumerate(self._trees, 1):
            lines.append(f"    dx[{i}] = {_print(tr, name_of)}")
        for i in range(n + 1, n + m + self.n_w + 1):
            lines.append(f"    dx[{i}] = zero(x[1])")
        lines += ["    return dx", "end"]
        return "\n".join(lines)

    def matlab_handle(self) -> str:
        """A MATLAB anonymous function ``@(x,u) [...]`` with the input and the disturbance
        stacked into CORA's input ``u = (u, w)`` (a dummy input when both are empty)."""
        m = self.n_u

        def name_of(kind, i):
            return f"x({i})" if kind == "x" else f"u({i if kind == 'u' else m + i})"

        # no spaces: inside MATLAB brackets a space can split an element
        rows = "; ".join(_print(tr, name_of).replace(" ", "") for tr in self._trees)
        return f"@(x,u) [{rows}]"

    def check(self, f, lo, hi, *, u_lo=None, u_hi=None, w_lo=None, w_hi=None, n=200, seed=0):
        """Largest relative difference between this expression and the Python vector field
        ``f(x, u, w)`` (rows) at ``n`` random points of the boxes (``x`` in ``[lo, hi]``,
        ``u`` in ``[u_lo, u_hi]``, ``w`` in ``[w_lo, w_hi]``)."""
        rng = np.random.default_rng(seed)

        def draw(a, b, k):
            if k == 0:
                return np.zeros((n, 0))
            a, b = np.asarray(a, float), np.asarray(b, float)
            return a + (b - a) * rng.random((n, k))

        x = draw(lo, hi, self.n_x)
        u = draw(u_lo, u_hi, self.n_u)
        w = draw(w_lo, w_hi, self.n_w)
        ref = np.asarray(f(x, u, w), float)
        got = self(x, u, w)
        return float(np.max(np.abs(got - ref) / (1.0 + np.abs(ref))))
