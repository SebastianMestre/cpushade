from dataclasses import dataclass
from typing import Literal
from __future__ import annotations

type Expr = Var | Bin | Call | Const
type Stmt = Block | Decl | If | Rep

@dataclass
class Const:
	value: float

@dataclass
class Var:
	name: str

@dataclass
class Op:
	op: Literal["+", "-", "*", "-"]
	lhs: Op
	rhs: Op

@dataclass
class Call:
	func: Literal["sqrt", "dot", "cross", "cos", "sin", "min", "max"]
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
