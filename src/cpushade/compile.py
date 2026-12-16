from cpushade.syntax import (
    Op,
    Block,
    Call,
    Decl,
    Const,
    Expr,
    If,
    Stmt,
    Rep,
    Var,
)

import cpushade.core as core

type CheapExpr = core.Register | core.Const

class Compiler:

    def __init__(self):
        self.symbols: dict[str, tuple[int, ...]] = {}

        self.block = core.Block([])

        self.index_counter = 0

    def expr(self, e: Expr) -> tuple[core.Expr, ...]:
        match e:
            case Var(name):
                return tuple(map(core.Register, self.symbols[name]))
            case Call(func, args):
                if func == "vec3":
                    assert len(args) == 3
                    x = self.expr(args[0])
                    assert len(x) == 1
                    y = self.expr(args[1])
                    assert len(y) == 1
                    z = self.expr(args[2])
                    assert len(z) == 1
                    return (x[0], y[0], z[0])
                elif func == "dot":
                    assert len(args) == 2
                    a = self.expr(args[0])
                    assert len(a) == 3
                    b = self.expr(args[1])
                    assert len(b) == 3
                    return (
                        core.Op(
                            "+",
                            core.Op(
                                "+",
                                core.Op("*", a[0], b[0]),
                                core.Op("*", a[1], b[1]),
                            ),
                            core.Op("*", a[2], b[2]),
                        ),
                    )
                elif func == "scale":
                    assert len(args) == 2
                    vector = self.expr(args[0])
                    assert len(vector) == 3
                    factor = self.expr(args[1])
                    assert len(factor) == 1
                    factor = factor[0]
                    match factor:
                        case core.Register() | core.Const():
                            shared = factor
                        case _:
                            index = self.fresh_index()
                            self.block.items.append(core.Store(index, factor))
                            shared = core.Register(index)
                    return (
                        core.Op("*", vector[0], shared),
                        core.Op("*", vector[1], shared),
                        core.Op("*", vector[2], shared),
                    )
                elif func == "hmax":
                    assert len(args) == 1
                    xs = self.expr(args[0])
                    assert len(xs) == 3
                    return (
                        core.Call("max", [xs[0], core.Call("max", [xs[1], xs[2]])]),
                    )
                elif func == "hmin":
                    assert len(args) == 1
                    xs = self.expr(args[0])
                    assert len(xs) == 3
                    return (
                        core.Call("min", [xs[0], core.Call("min", [xs[1], xs[2]])]),
                    )
                elif func == "x":
                    assert len(args) == 1
                    xs = self.expr(args[0])
                    assert len(xs) == 3
                    return (xs[0],)
                elif func == "y":
                    assert len(args) == 1
                    xs = self.expr(args[0])
                    assert len(xs) == 3
                    return (xs[1],)
                elif func == "z":
                    assert len(args) == 1
                    xs = self.expr(args[0])
                    assert len(xs) == 3
                    return (xs[2],)
                elif func == "cross":
                    assert len(args) == 2
                    a = self.expr(args[0])
                    assert len(a) == 3
                    b = self.expr(args[1])
                    assert len(b) == 3

                    ax, ay, az = map(self.share, a)
                    bx, by, bz = map(self.share, b)

                    return (
                        core.Op("-", core.Op("*", ay, bz), core.Op("*", az, by)),
                        core.Op("-", core.Op("*", az, bx), core.Op("*", ax, bz)),
                        core.Op("-", core.Op("*", ax, by), core.Op("*", ay, bx)),
                    )
                else:
                    # apply function to scalar or broadcast to vector components
                    if len(args) == 1:
                        xs = self.expr(args[0])
                        return tuple(map(lambda x: core.Call(func, [x]), xs))
                    elif len(args) == 2:
                        assert func in ["max", "min"]
                        xs = self.expr(args[0])
                        ys = self.expr(args[1])
                        assert len(xs) == len(ys)
                        return tuple(map(lambda x, y: core.Call(func, [x, y]), xs, ys))
                    else:
                        raise ValueError(f"Invalid number of arguments for function {func}")
            case Op(op, l, r):
                l = self.expr(l)
                r = self.expr(r)
                assert len(l) == len(r)
                return tuple(map(lambda x, y: core.Op(op, x, y), l, r))
            case Const(value):
                return (core.Const(value),)

    def share(self, e: core.Expr) -> CheapExpr:
        match e:
            case core.Register(i):
                return e
            case core.Const(value):
                return e
            case _:
                i = self.fresh_index()
                self.block.items.append(core.Store(i, e))
                return core.Register(i)

    def stmt(self, s: Stmt):
        match s:
            case Block(items):

                parent = self.block
                b = core.Block([])
                self.block.items.append(b)
                self.block = b

                for item in items:
                    self.stmt(item)

                self.block = parent

            case Decl(name, value):

                exprs = self.expr(value)
                if name in self.symbols:
                    assert len(exprs) == len(self.symbols[name])
                else:                    
                    self.symbols[name] = tuple(self.fresh_index() for _ in exprs)

                regs = self.symbols[name]
                for i, e in zip(regs, exprs):
                    self.block.items.append(core.Store(i, e))

            case If(c, t, f):
                cc = self.expr(c)
                assert len(cc) == 1

                parent = self.block

                bt = core.Block([])
                bf = core.Block([])
                sc = core.If(cc[0], bt, bf)
                parent.items.append(sc)

                self.block = bt
                self.stmt(t)

                self.block = bf
                self.stmt(f)

                self.block = parent

            case Rep(n, body):

                parent = self.block
                b = core.Block([])
                self.block = b
                self.stmt(body)
                parent.items.append(core.Rep(n, b))
                self.block = parent

    def fresh_index(self) -> int:
        result = self.index_counter
        self.index_counter += 1
        return result
