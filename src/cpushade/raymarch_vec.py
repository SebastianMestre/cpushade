"""Same picture as raymarcher.py, with vec3 values instead of x/y/z scalars.

Vectors are (warp, 3). A lane mask indexes axis 0, so the warp belongs there,
and np.cross already crosses the last axis. The evaluator has to match it:

    'vec3': lambda x, y, z: np.stack((x, y, z), axis=1),
    'dot': lambda a, b: np.sum(a * b, axis=-1),
    'scale': lambda vector, scalar: vector * scalar.reshape(scalar.shape[:1] + (1,) * (vector.ndim - 1)),
    'x': lambda v: v[:, 0],
    'y': lambda v: v[:, 1],
    'z': lambda v: v[:, 2],

A Const stays (warp,). `scale` multiplies a (warp, 3) by a (warp,) scalar, which
does not broadcast on its own.
"""

import math

from syntax import Block, Call, Const, Decl, If, Op, Rep, Var


MARCH_STEPS = 32
SHADOW_STEPS = 12

VARYINGS = ("uv_x", "uv_y")
UNIFORMS = ("angle",)
OUTPUTS = ("out_r", "out_g", "out_b", "out_a")

SKY = (0.14, 0.16, 0.20)
BOX = (0.55, 0.70, 0.48)
BOX_CENTER_Y = 0.45
ROUNDING = 0.18


def _unit(x, y, z):
	length = math.sqrt(x * x + y * y + z * z)
	return (x / length, y / length, z / length)


KEY_DIR = _unit(1.0, 0.5, -0.3)
FILL_DIR = _unit(-1.0, 0.1, -0.2)
SKY_DIR = (0.0, 1.0, 0.0)

ALBEDO = (1.0, 0.64, 0.09)
FILL_COLOR = (0.92, 0.69, 0.26)
SKY_LINEAR = (0.0196, 0.0256, 0.04)
KEY_POWER = 7.0
FILL_POWER = 0.45
INV_PI = 0.31830988618
SPEC_NORM = 33.0 * 0.15915494309


def c(value):
	return Const(float(value))


def v(name):
	return Var(name)


def add(lhs, rhs):
	return Op("+", lhs, rhs)


def sub(lhs, rhs):
	return Op("-", lhs, rhs)


def mul(lhs, rhs):
	return Op("*", lhs, rhs)


def div(lhs, rhs):
	return Op("/", lhs, rhs)


def less(lhs, rhs):
	return Op("<", lhs, rhs)


def sqrt(expr):
	return Call("sqrt", [expr])


def abs(expr):
	return Call("abs", [expr])


def min2(lhs, rhs):
	return Call("min", [lhs, rhs])


def max2(lhs, rhs):
	return Call("max", [lhs, rhs])


def neg(expr):
	return mul(expr, c(-1.0))


def bind(name, expr):
	return Decl(name, expr)


def vec(x, y, z):
	return Call("vec3", [x, y, z])


def splat(scalar):
	return vec(scalar, scalar, scalar)


def dot(lhs, rhs):
	return Call("dot", [lhs, rhs])


def x(expr):
	return Call("x", [expr])


def y(expr):
	return Call("y", [expr])


def z(expr):
	return Call("z", [expr])


def vscale(vector, scalar):
	return Call("scale", [vector, scalar])


def vconst(xyz):
	return vec(c(xyz[0]), c(xyz[1]), c(xyz[2]))


def hmax(expr):
	return Call("hmax", [expr])


def component(expr, index):
	return (x, y, z)[index](expr)


def _normalize(items, src, dst):
	items.append(bind(dst + "_len", sqrt(add(dot(v(src), v(src)), c(1e-20)))))
	items.append(bind(dst, vscale(v(src), div(c(1.0), v(dst + "_len")))))


def _sdf(items, point):
	"""Rounded box, yawed by ca/sa, into `dist`."""
	items.append(bind("sd_local", sub(point, v("center"))))
	local = v("sd_local")
	items.append(bind("sd_r", vec(
		dot(local, v("rot_x")),
		dot(local, v("rot_y")),
		dot(local, v("rot_z")),
	)))
	items.append(bind("sd_q", sub(abs(v("sd_r")), v("box"))))
	items.append(bind("sd_pos", max2(v("sd_q"), v("zero"))))
	outer = sqrt(dot(v("sd_pos"), v("sd_pos")))
	inner = min2(hmax(v("sd_q")), c(0.0))
	items.append(bind("dist", sub(add(outer, inner), c(ROUNDING))))


def _camera(items):
	items.append(bind("ca", Call("cos", [v("angle")])))
	items.append(bind("sa", Call("sin", [v("angle")])))
	rect_x = mul(sub(mul(v("uv_x"), c(2.0)), c(1.0)), c(0.5))
	rect_y = mul(sub(mul(v("uv_y"), c(2.0)), c(1.0)), c(0.5))
	items.append(bind("rd", vec(rect_x, rect_y, c(1.0))))
	_normalize(items, "rd", "dir")
	items.append(bind("origin", vec(c(0.0), c(0.0), c(-5.0))))
	items.append(bind("rot_x", vec(v("ca"), c(0.0), v("sa"))))
	items.append(bind("rot_y", vec(c(0.0), c(1.0), c(0.0))))
	items.append(bind("rot_z", vec(neg(v("sa")), c(0.0), v("ca"))))
	items.append(bind("center", vec(c(0.0), c(BOX_CENTER_Y), c(0.0))))
	items.append(bind("box", vconst(BOX)))
	items.append(bind("zero", splat(c(0.0))))


def _at(distance):
	return add(v("origin"), vscale(v("dir"), distance))


def _march(items):
	items.append(bind("t", c(1.0)))
	items.append(bind("hit", less(c(1.0), c(0.0))))
	body = []
	_sdf(body, _at(v("t")))
	body.append(bind("near", mul(c(0.0001), v("t"))))
	body.append(bind("hit", less(v("dist"), v("near"))))
	body.append(If(v("hit"), Block([]), Block([bind("t", add(v("t"), v("dist")))])))
	items.append(Rep(MARCH_STEPS, Block(body)))


def _shadow(items):
	items.append(bind("st", c(0.02)))
	items.append(bind("sres", c(1.0)))
	body = []
	_sdf(body, add(v("p"), vscale(v("key"), v("st"))))
	body.append(bind("sh_hit", less(v("dist"), c(0.001))))
	body.append(If(
		v("sh_hit"),
		Block([bind("sres", c(0.0)), bind("st", v("st"))]),
		Block([
			bind("sres", min2(v("sres"), div(v("dist"), mul(v("st"), c(0.1))))),
			bind("st", add(v("st"), v("dist"))),
		]),
	))
	items.append(Rep(SHADOW_STEPS, Block(body)))


def _shade(items):
	items.append(bind("p", _at(v("t"))))
	items.append(bind("key", vconst(KEY_DIR)))
	items.append(bind("fill", vconst(FILL_DIR)))
	items.append(bind("sky", vconst(SKY_DIR)))

	h = 0.001
	weights = (
		(h, -h, -h, "d0"),
		(-h, -h, h, "d1"),
		(-h, h, -h, "d2"),
		(h, h, h, "d3"),
	)
	for ox, oy, oz, name in weights:
		_sdf(items, add(v("p"), vec(c(ox), c(oy), c(oz))))
		items.append(bind(name, v("dist")))

	items.append(bind("ng", add(
		add(vscale(vconst((1.0, -1.0, -1.0)), v("d0")), vscale(vconst((-1.0, -1.0, 1.0)), v("d1"))),
		add(vscale(vconst((-1.0, 1.0, -1.0)), v("d2")), vscale(vconst((1.0, 1.0, 1.0)), v("d3"))),
	)))
	_normalize(items, "ng", "n")
	items.append(bind("view", vscale(v("dir"), c(-1.0))))
	_shadow(items)

	items.append(bind("ndotl", max2(dot(v("n"), v("key")), c(0.0))))
	items.append(bind("lambert", mul(v("ndotl"), c(INV_PI))))
	items.append(bind("wide_fill", add(mul(dot(v("n"), v("fill")), c(0.5)), c(0.5))))
	items.append(bind("wide_sky", add(mul(dot(v("n"), v("sky")), c(0.5)), c(0.5))))

	items.append(bind("hraw", add(v("key"), v("view"))))
	_normalize(items, "hraw", "half")
	items.append(bind("ndoth", max2(dot(v("n"), v("half")), c(0.0))))
	prev = "ndoth"
	for shift in range(5):
		name = "bp" + str(1 << (shift + 1))
		items.append(bind(name, mul(v(prev), v(prev))))
		prev = name
	items.append(bind("key_spec", mul(v("bp32"), c(SPEC_NORM))))

	items.append(bind("ndotv", max2(dot(v("n"), v("view")), c(0.0))))
	items.append(bind("f1", sub(c(1.0), v("ndotv"))))
	items.append(bind("f2", mul(v("f1"), v("f1"))))
	items.append(bind("f4", mul(v("f2"), v("f2"))))
	items.append(bind("fres", add(c(0.04), mul(c(0.96), mul(v("f4"), v("f1"))))))

	key_amount = mul(mul(v("lambert"), v("sres")), c(KEY_POWER))
	inner = add(
		add(splat(key_amount), vscale(vconst(FILL_COLOR), mul(v("wide_fill"), c(FILL_POWER)))),
		vscale(vconst(SKY_LINEAR), v("wide_sky")),
	)
	diffuse = mul(vconst(ALBEDO), inner)
	specular = splat(mul(mul(v("key_spec"), v("sres")), c(KEY_POWER)))
	linear = add(vscale(diffuse, sub(c(1.0), v("fres"))), vscale(specular, v("fres")))
	items.append(bind("lin", linear))
	tonemapped = div(v("lin"), add(v("lin"), splat(c(1.0))))
	items.append(bind("col", sqrt(max2(tonemapped, splat(c(0.0))))))
	for index, channel in enumerate("rgb"):
		items.append(bind("out_" + channel, component(v("col"), index)))
	items.append(bind("out_a", c(1.0)))


def _sky(items):
	for channel, value in zip("rgb", SKY):
		items.append(bind("out_" + channel, c(value)))
	items.append(bind("out_a", c(1.0)))


def build_program():
	items = []
	_camera(items)
	_march(items)
	hit = []
	miss = []
	_shade(hit)
	_sky(miss)
	items.append(If(v("hit"), Block(hit), Block(miss)))
	return Block(items)


program = build_program()


def render(width, height, angle=0.5, warp_size=32, parallel=True, workers=None):
	"""Return an (height, width, 3) display-referred image."""
	import numpy as np
	from harness import run

	yy, xx = np.mgrid[0:height, 0:width]
	uv_x = (xx.reshape(-1) + 0.5) / width
	uv_y = 1.0 - (yy.reshape(-1) + 0.5) / height
	out = run(
		program,
		{"uv_x": uv_x, "uv_y": uv_y},
		warp_size,
		OUTPUTS,
		uniforms={"angle": angle},
		parallel=parallel,
		workers=workers,
	)
	rgb = np.stack([out["out_r"], out["out_g"], out["out_b"]], axis=1)
	return np.clip(rgb, 0.0, 1.0).reshape(height, width, 3)


def save(path, width=128, height=128, angle=0.5, warp_size=32, parallel=True, workers=None):
	"""Render and write `path`. The format follows the file extension."""
	import numpy as np
	from PIL import Image

	image = render(
		width,
		height,
		angle=angle,
		warp_size=warp_size,
		parallel=parallel,
		workers=workers,
	)
	pixels = np.round(image * 255.0).astype(np.uint8)
	Image.fromarray(pixels, mode="RGB").save(path)
	return image


def main(argv=None):
	import argparse

	parser = argparse.ArgumentParser(description="Render the vector raymarcher and save an image.")
	parser.add_argument("path", nargs="?", default="raymarch.png", help="output image path")
	parser.add_argument("--width", type=int, default=128)
	parser.add_argument("--height", type=int, default=128)
	parser.add_argument("--angle", type=float, default=0.5)
	parser.add_argument("--warp-size", type=int, default=32)
	parser.add_argument("--serial", action="store_true", help="run warps one at a time")
	args = parser.parse_args(argv)
	save(
		args.path,
		width=args.width,
		height=args.height,
		angle=args.angle,
		warp_size=args.warp_size,
		parallel=not args.serial,
	)
	print(args.path)


if __name__ == "__main__":
	main()
