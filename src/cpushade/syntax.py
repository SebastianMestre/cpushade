from __future__ import annotations
from dataclasses import dataclass
from typing import Literal

# surface language
# its values are vectors and scalars

type Expr = Var | Op | Call | Const
type Stmt = Block | Decl | If | Rep

@dataclass
class Const:
	value: float

@dataclass
class Var:
	name: str

@dataclass
class Op:
	op: Literal["+", "-", "*", "-", "<", ">"]
	lhs: Op
	rhs: Op

@dataclass
class Call:
	func: Literal["sqrt", "abs", "dot", "cross", "cos", "sin", "min", "max", "hmax", "hmin", "vec3", "scale", "x", "y", "z"]
	args: list[Expr]

@dataclass
class Block:
	items: list[Stmt]

@dataclass
class Decl:
	name: str
	value: Expr

@dataclass
class If:
	condition: Expr
	true_case: Stmt
	false_case: Stmt

@dataclass
class Rep:
	count: int
	body: Stmt
