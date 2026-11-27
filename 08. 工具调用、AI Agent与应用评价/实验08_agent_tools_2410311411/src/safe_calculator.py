"""仅解释允许的算术 AST，不使用 eval/exec。"""

import ast
import math
import operator

from .errors import ToolArgumentError, ToolExecutionError, ToolSecurityError

MAX_NODES = 40
MAX_ABS_VALUE = 1_000_000_000_000

BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
ALLOWED_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Constant,
    *BIN_OPS.keys(),
    *UNARY_OPS.keys(),
)


def _check_number(value: object) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolSecurityError("只允许整数和浮点数字面量")
    if abs(value) > MAX_ABS_VALUE or not math.isfinite(float(value)):
        raise ToolSecurityError("数值超出有限范围")
    return value


def _evaluate(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant):
        return _check_number(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY_OPS:
        operand = _evaluate(node.operand)
        return _check_number(UNARY_OPS[type(node.op)](operand))
    if isinstance(node, ast.BinOp) and type(node.op) in BIN_OPS:
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 10:
            raise ToolSecurityError("指数绝对值不能超过 10")
        try:
            value = BIN_OPS[type(node.op)](left, right)
        except ZeroDivisionError as exc:
            raise ToolExecutionError("除数不能为 0") from exc
        except OverflowError as exc:
            raise ToolSecurityError("数值超出有限范围") from exc
        return _check_number(value)
    raise ToolSecurityError(
        f"禁止的 AST 节点：{type(node).__name__}"
    )


def calculate(expression: str) -> dict[str, int | float | str]:
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ToolArgumentError("算术表达式语法错误") from exc
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_NODES:
        raise ToolSecurityError(f"表达式节点数超过 {MAX_NODES}")
    if any(not isinstance(node, ALLOWED_NODES) for node in nodes):
        bad = next(
            node for node in nodes
            if not isinstance(node, ALLOWED_NODES)
        )
        raise ToolSecurityError(
            f"禁止的 AST 节点：{type(bad).__name__}"
        )
    value = _evaluate(tree.body)
    return {"expression": expression, "value": value}
