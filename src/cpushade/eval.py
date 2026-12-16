import numpy as np

class Evaluator:

	def __init__(self, warp_size):
		self.warp_size = warp_size

		self.locals = {}

		self.operations = {
			'+': np.add,
			'-': np.subtract,
			'*': np.multiply,
			'/': np.divide,
		}

		self.functions = {
			'sqrt': np.sqrt,
			'dot': np.dot,
			'cross': np.cross,
			'cos': np.cos,
			'sin': np.cos,
			'min': np.minimum,
			'max': np.maximum,
		}


	def expr(self, e):
		match e:
			case Var(name):
				return self.locals[name]
			case Op(op, l, r):
				vl = self.expr(l)
				vr = self.expr(r)
				return self.operations[op](l, r)
			case Call(func, args):
				return self.functions[func](*map(self.expr, args))
			case Const(value):
				np.full((self.warp_size,), value, dtype=float)

	def stmt(self, s):
		match s:
			case Block(items):
				for item in items:
					self.stmt(item)
			case Decl(name, value):
				self.locals[name] = self.expr(value)
			case If(c, t, f):
				vc = self.expr(c)
				if all_true(vc):
					self.stmt(t)
				elif all_fase(vc)
					self.stmt(f)
				else:
					l_ = dict(self.locals)
					self.stmt(t)
					l_, self.locals = self.locals, l_
					self.stmt(f)
					for name in self.locals:
						self.locals[vc] = l_[vc]
			case Rep(n, s_):
				for _ in range(n):
					self.stmt(s_)

