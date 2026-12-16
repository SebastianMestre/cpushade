from syntax import (
	Bin,
	Block,
	Call,
	Decl,
	Expr,
	If,
	Stmt,
	Rep,
	Var,
)

class Compiler:

	def __init__(self):
		self.symbols = {}
		self.symbol_counter = 0

	def stmt(self, s):
		match s:
			case Block(items):
				ck = self.symbol_counter
				for item in items:
					self.stmt(item)
				self.symbol_counter = ck
			case Decl(items):
				


