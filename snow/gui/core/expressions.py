"""Per-atom expressions such as ``CN < 9 and Element == "Au"`` evaluated element-wise with numpy.

Python boolean operators and chained comparisons are rewritten into their numpy element-wise
counterparts, so users can write natural expressions. Property names containing characters that
are not valid in identifiers are made available with those characters replaced by '_'
(e.g. 'CNA pattern' -> CNA_pattern, 'Position.X' -> Position_X).
"""

import ast
import re

import numpy as np

_FUNCTIONS = {
    name: getattr(np, name)
    for name in ("abs", "sqrt", "exp", "log", "log10", "sin", "cos", "tan", "arccos", "arcsin", "arctan2",
                 "minimum", "maximum", "where", "floor", "ceil", "round", "clip", "isnan", "mean", "std",
                 "min", "max", "sum", "isin")
}
_FUNCTIONS.update({"pi": np.pi, "np": np, "nan": np.nan})


def identifier(name: str) -> str:
    ident = re.sub(r"\W", "_", name)
    return "_" + ident if ident[:1].isdigit() else ident


class _Vectorize(ast.NodeTransformer):
    def visit_BoolOp(self, node):
        self.generic_visit(node)
        func = "logical_and" if isinstance(node.op, ast.And) else "logical_or"
        result = node.values[0]
        for value in node.values[1:]:
            result = _np_call(func, [result, value])
        return ast.copy_location(result, node)

    def visit_UnaryOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, ast.Not):
            return ast.copy_location(_np_call("logical_not", [node.operand]), node)
        return node

    def visit_Compare(self, node):
        self.generic_visit(node)
        if len(node.ops) == 1:
            return node
        parts, left = [], node.left
        for op, right in zip(node.ops, node.comparators):
            parts.append(ast.Compare(left=left, ops=[op], comparators=[right]))
            left = right
        result = parts[0]
        for part in parts[1:]:
            result = _np_call("logical_and", [result, part])
        return ast.copy_location(result, node)


def _np_call(func, args):
    return ast.Call(func=ast.Attribute(value=ast.Name(id="np", ctx=ast.Load()), attr=func, ctx=ast.Load()),
                    args=args, keywords=[])


def namespace(frame) -> dict:
    ns = dict(_FUNCTIONS)
    ns.update({
        "Element": frame.elements,
        "X": frame.positions[:, 0], "Y": frame.positions[:, 1], "Z": frame.positions[:, 2],
        "Position_X": frame.positions[:, 0], "Position_Y": frame.positions[:, 1], "Position_Z": frame.positions[:, 2],
        "Index": np.arange(frame.n_atoms), "N": frame.n_atoms,
    })
    for name, values in frame.properties.items():
        values = np.asarray(values)
        ns[identifier(name)] = values
        if values.ndim == 2:
            for i in range(values.shape[1]):
                ns[identifier(f"{name}.{i}")] = values[:, i]
    for name, value in frame.attributes.items():
        if isinstance(value, (int, float, np.number)):
            ns.setdefault(identifier(name), value)
    return ns


def available_names(frame) -> list:
    return [k for k in namespace(frame) if k not in _FUNCTIONS]


def evaluate(frame, expression: str) -> np.ndarray:
    """Evaluate `expression` for every atom of `frame`, returning an array of length n_atoms."""
    if not expression.strip():
        raise ValueError("Empty expression")
    tree = ast.fix_missing_locations(_Vectorize().visit(ast.parse(expression.strip(), mode="eval")))
    try:
        result = eval(compile(tree, "<expression>", "eval"), {"__builtins__": {}}, namespace(frame))
    except NameError as err:
        raise NameError(f"{err}. Available names: {', '.join(available_names(frame))}") from None
    return np.broadcast_to(np.asarray(result), (frame.n_atoms,)).copy()
