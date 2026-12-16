from __future__ import annotations
from dataclasses import dataclass
from typing import Literal

# core language
# its values are scalars

type Expr = Register | Let | Op | Const | Call
type Stmt = Block | Store | If | Rep

@dataclass
class Register:
    index: int

@dataclass
class Let:
    index: int
    value: Expr
    result: Expr

@dataclass
class Const:
    value: float

@dataclass
class Op:
    op: Literal["+", "-", "*", "/", "<", ">"]
    lhs: Expr
    rhs: Expr

@dataclass
class Call:
    func: Literal["sqrt", "abs", "cos", "sin", "min", "max"]
    args: list[Expr]

@dataclass
class Block:
    items: list[Stmt]

@dataclass
class Store:
    index: int
    value: Expr

@dataclass
class If:
    condition: Expr
    true_case: Block
    false_case: Block

@dataclass
class Rep:
    count: int
    body: Block