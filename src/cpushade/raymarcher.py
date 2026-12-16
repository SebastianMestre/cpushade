# This module is AI generated.
"""A small sphere-traced picture, in the cpushade statement language.

Varyings, one scalar per lane: uv_x, uv_y in [0, 1]. uv_y is 0 at the bottom.
Uniforms: angle, yaw of the box in radians. aspect is height/width and scales
the vertical ray so the horizontal field of view stays the same.
Outputs: out_r, out_g, out_b, out_a, display-referred.

The hit test is the operator "<". It has to yield a per-lane bool mask
(numpy.less) so If can keep or drop lanes. "/" is used too; the evaluator
already has it. There is no pow, so gamma is square / sqrt, and the specular
exponent is a chain of multiplies. dot() is not used: numpy.dot reduces
across the warp instead of per lane, so products are written out with "*".
"""

import math

from cpushade.syntax import Block, Call, Const, Decl, If, Op, Rep, Var


MARCH_STEPS = 32
SHADOW_STEPS = 12

VARYINGS = ("uv_x", "uv_y")
UNIFORMS = ("angle", "aspect")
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

ALBEDO = (1.0, 0.64, 0.09)          # (1, 0.8, 0.3) squared, stand-in for gamma 2.2
FILL_COLOR = (0.92, 0.69, 0.26)     # (0.96, 0.83, 0.51) squared
SKY_LINEAR = (0.0196, 0.0256, 0.04) # sky squared
KEY_POWER = 7.0
FILL_POWER = 0.45
INV_PI = 0.31830988618
SPEC_NORM = 33.0 * 0.15915494309    # (exponent + 1) / (2 pi), exponent 32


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


def _dot(ax, ay, az, bx, by, bz):
	return add(add(mul(ax, bx), mul(ay, by)), mul(az, bz))


def _dot_stored(lhs, rhs):
	return _dot(v(lhs + "_x"), v(lhs + "_y"), v(lhs + "_z"), v(rhs + "_x"), v(rhs + "_y"), v(rhs + "_z"))


def _store(items, name, x, y, z):
	items.append(bind(name + "_x", x))
	items.append(bind(name + "_y", y))
	items.append(bind(name + "_z", z))


def _normalize(items, src, dst):
	items.append(bind(dst + "_len", sqrt(add(_dot_stored(src, src), c(1e-20)))))
	items.append(bind(dst + "_inv", div(c(1.0), v(dst + "_len"))))
	for axis in "xyz":
		items.append(bind(dst + "_" + axis, mul(v(src + "_" + axis), v(dst + "_inv"))))


def _sdf(items, x, y, z):
	"""Rounded box, yawed by ca/sa, into `dist`."""
	items.append(bind("sd_lx", x))
	items.append(bind("sd_ly", sub(y, c(BOX_CENTER_Y))))
	items.append(bind("sd_lz", z))
	items.append(bind("sd_x", add(mul(v("ca"), v("sd_lx")), mul(v("sa"), v("sd_lz")))))
	items.append(bind("sd_y", v("sd_ly")))
	items.append(bind("sd_z", add(mul(neg(v("sa")), v("sd_lx")), mul(v("ca"), v("sd_lz")))))
	for axis, extent in zip("xyz", BOX):
		component = v("sd_" + axis)
		items.append(bind("sd_a" + axis, sub(abs(component), c(extent))))
		items.append(bind("sd_m" + axis, max2(v("sd_a" + axis), c(0.0))))
	outer = sqrt(_dot(v("sd_mx"), v("sd_my"), v("sd_mz"), v("sd_mx"), v("sd_my"), v("sd_mz")))
	inner = min2(max2(v("sd_ax"), max2(v("sd_ay"), v("sd_az"))), c(0.0))
	items.append(bind("dist", sub(add(outer, inner), c(ROUNDING))))


def _camera(items):
	items.append(bind("ca", Call("cos", [v("angle")])))
	items.append(bind("sa", Call("sin", [v("angle")])))
	rect_x = mul(sub(mul(v("uv_x"), c(2.0)), c(1.0)), c(0.5))
	rect_y = mul(mul(sub(mul(v("uv_y"), c(2.0)), c(1.0)), c(0.5)), v("aspect"))
	_store(items, "rd", rect_x, rect_y, c(1.0))
	_normalize(items, "rd", "dir")


def _march(items):
	items.append(bind("t", c(1.0)))
	items.append(bind("hit", less(c(1.0), c(0.0))))
	body = []
	_sdf(body, mul(v("dir_x"), v("t")), mul(v("dir_y"), v("t")), add(c(-5.0), mul(v("dir_z"), v("t"))))
	body.append(bind("near", mul(c(0.0001), v("t"))))
	body.append(bind("hit", less(v("dist"), v("near"))))
	# Leave t alone once the sample is on the surface. The loop has no break.
	body.append(If(v("hit"), Block([]), Block([bind("t", add(v("t"), v("dist")))])))
	items.append(Rep(MARCH_STEPS, Block(body)))


def _shadow(items):
	items.append(bind("st", c(0.02)))
	items.append(bind("sres", c(1.0)))
	body = []
	_sdf(
		body,
		add(v("p_x"), mul(v("key_x"), v("st"))),
		add(v("p_y"), mul(v("key_y"), v("st"))),
		add(v("p_z"), mul(v("key_z"), v("st"))),
	)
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
	_store(items, "p", mul(v("dir_x"), v("t")), mul(v("dir_y"), v("t")), add(c(-5.0), mul(v("dir_z"), v("t"))))
	_store(items, "key", c(KEY_DIR[0]), c(KEY_DIR[1]), c(KEY_DIR[2]))
	_store(items, "fill", c(FILL_DIR[0]), c(FILL_DIR[1]), c(FILL_DIR[2]))
	_store(items, "sky", c(SKY_DIR[0]), c(SKY_DIR[1]), c(SKY_DIR[2]))

	h = 0.001
	for ox, oy, oz, name in (
		(h, -h, -h, "d0"),
		(-h, -h, h, "d1"),
		(-h, h, -h, "d2"),
		(h, h, h, "d3"),
	):
		_sdf(items, add(v("p_x"), c(ox)), add(v("p_y"), c(oy)), add(v("p_z"), c(oz)))
		items.append(bind(name, v("dist")))

	_store(
		items, "ng",
		add(add(v("d0"), neg(v("d1"))), add(neg(v("d2")), v("d3"))),
		add(add(neg(v("d0")), neg(v("d1"))), add(v("d2"), v("d3"))),
		add(add(neg(v("d0")), v("d1")), add(neg(v("d2")), v("d3"))),
	)
	_normalize(items, "ng", "n")
	_store(items, "view", neg(v("dir_x")), neg(v("dir_y")), neg(v("dir_z")))
	_shadow(items)

	items.append(bind("ndotl", max2(_dot_stored("n", "key"), c(0.0))))
	items.append(bind("lambert", mul(v("ndotl"), c(INV_PI))))
	items.append(bind("wide_fill", add(mul(_dot_stored("n", "fill"), c(0.5)), c(0.5))))
	items.append(bind("wide_sky", add(mul(_dot_stored("n", "sky"), c(0.5)), c(0.5))))

	_store(
		items, "hraw",
		add(v("key_x"), v("view_x")),
		add(v("key_y"), v("view_y")),
		add(v("key_z"), v("view_z")),
	)
	_normalize(items, "hraw", "half")
	items.append(bind("ndoth", max2(_dot_stored("n", "half"), c(0.0))))
	prev = "ndoth"
	for shift in range(5):
		name = "bp" + str(1 << (shift + 1))
		items.append(bind(name, mul(v(prev), v(prev))))
		prev = name
	items.append(bind("key_spec", mul(v("bp32"), c(SPEC_NORM))))

	items.append(bind("ndotv", max2(_dot_stored("n", "view"), c(0.0))))
	items.append(bind("f1", sub(c(1.0), v("ndotv"))))
	items.append(bind("f2", mul(v("f1"), v("f1"))))
	items.append(bind("f4", mul(v("f2"), v("f2"))))
	items.append(bind("fres", add(c(0.04), mul(c(0.96), mul(v("f4"), v("f1"))))))

	for index, channel in enumerate("rgb"):
		diffuse = mul(
			c(ALBEDO[index]),
			add(
				add(
					mul(mul(v("lambert"), v("sres")), c(KEY_POWER)),
					mul(v("wide_fill"), c(FILL_POWER * FILL_COLOR[index])),
				),
				mul(v("wide_sky"), c(SKY_LINEAR[index])),
			),
		)
		specular = mul(mul(v("key_spec"), v("sres")), c(KEY_POWER))
		linear = add(mul(diffuse, sub(c(1.0), v("fres"))), mul(specular, v("fres")))
		items.append(bind("lin_" + channel, linear))
		tonemapped = div(v("lin_" + channel), add(v("lin_" + channel), c(1.0)))
		items.append(bind("out_" + channel, sqrt(max2(tonemapped, c(0.0)))))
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
	from cpushade.harness import frame, run

	varyings, aspect = frame(width, height)
	out = run(
		program,
		varyings,
		warp_size,
		OUTPUTS,
		uniforms={"angle": angle, "aspect": aspect},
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

	parser = argparse.ArgumentParser(description="Render the raymarcher and save an image.")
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
