import numpy as np

from cpushade.core import (
	Op,
	Block,
	Call,
	Const,
	Expr,
	If,
	Stmt,
	Store,
	Register,
	Rep,
)

class Evaluator:

	def __init__(self, warp_size):
		self.warp_size = warp_size

		self.locals = {}
		self.registers = []

		self.operations = {
			'+': np.add,
			'-': np.subtract,
			'*': np.multiply,
			'/': np.divide,
			'<': np.less,
			'>': np.greater,
		}

		self.functions = {
			'sqrt': np.sqrt,
			'abs': np.abs,
			'cos': np.cos,
			'sin': np.sin,
			'min': np.minimum,
			'max': np.maximum,
		}


	def expr(self, e: Expr) -> np.ndarray:
		match e:
			case Register(index):
				return self.registers[index]
			case Op(op, l, r):
				vl = self.expr(l)
				vr = self.expr(r)
				return self.operations[op](vl, vr)
			case Call(func, args):
				
				return self.functions[func](*map(self.expr, args))
			case Const(value):
				return np.full((self.warp_size,), value, dtype=float)

	def stmt(self, s: Stmt):
		match s:
			case Block(items):
				for item in items:
					self.stmt(item)
			case Store(index, value):
				self.registers[index] = self.expr(value)
			case If(c, t, f):
				vc = self.expr(c)
				if all_true(vc):
					self.stmt(t)
				elif all_false(vc):
					self.stmt(f)
				else:
					before = self.registers[:]
					self.stmt(t)
					after_true = self.registers
					self.registers = before[:]
					self.stmt(f)
					for index in range(len(self.registers)):
						self.registers[index][vc] = after_true[index][vc]
			case Rep(n, s_):
				for _ in range(n):
					self.stmt(s_)


def all_true(vc):
	return np.all(vc)

def all_false(vc):
	return np.all(~vc)