# This module is AI generated.
"""Run a program over a buffer of varyings, one interpreter per warp."""

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from cpushade.compile import Compiler
from cpushade.eval import Evaluator


@dataclass(frozen=True)
class Compiled:
	program: object
	register_count: int
	inputs: dict[str, int]
	outputs: tuple[tuple[str, int], ...]


def frame(width, height):
	"""Pixel-center varyings for one image, and the height/width ratio.

	`uv_x` and `uv_y` run over [0, 1], with `uv_y` equal to 0 along the bottom.
	The ratio multiplies the vertical ray coordinate so the horizontal field of
	view stays put on a non-square frame.
	"""

	width = int(width)
	height = int(height)
	if width < 1 or height < 1:
		raise ValueError("width and height must be positive")
	yy, xx = np.mgrid[0:height, 0:width]
	uv_x = (xx.reshape(-1) + 0.5) / width
	uv_y = 1.0 - (yy.reshape(-1) + 0.5) / height
	return {"uv_x": uv_x, "uv_y": uv_y}, height / width


def run(program, varyings, warp_size, outputs, names=None, uniforms=None, parallel=True, workers=None):
	"""Evaluate `program` once per lane of `varyings`.

	`varyings` is either a float array of shape (lane_count, channel_count),
	or a dict of 1-D arrays keyed by name. Array inputs need `names`, one
	entry per channel, in column order.

	The surface program is compiled once. Each varying and uniform is a register
	that is live on entry; a varying of the same name replaces the uniform.
	Lanes are split into contiguous blocks of `warp_size`. The tail is padded
	with zeros so every interpreter sees a full warp; padded lanes are dropped
	from the result. Each block gets its own Evaluator. Blocks run on a thread
	pool when `parallel` is set and there is more than one block.

	Returns a dict mapping each name in `outputs` to an array of shape
	(lane_count,).
	"""

	buffer, names = _as_buffer(varyings, names)
	warp_size = int(warp_size)
	if warp_size < 1:
		raise ValueError("warp_size must be positive")

	outputs = list(outputs)
	uniforms = dict(uniforms or {})
	lane_count = buffer.shape[0]
	result = {name: np.empty(lane_count, dtype=np.float64) for name in outputs}
	if lane_count == 0:
		return result

	compiled = compile_program(program, names, uniforms, outputs)
	starts = list(range(0, lane_count, warp_size))

	def run_block(start):
		stop = min(start + warp_size, lane_count)
		values = execute(compiled, buffer[start:stop], names, uniforms, warp_size)
		return start, values

	if parallel and len(starts) > 1:
		if workers is None:
			workers = min(len(starts), os.cpu_count() or 1)
		with ThreadPoolExecutor(max_workers=workers) as pool:
			parts = list(pool.map(run_block, starts))
	else:
		parts = [run_block(start) for start in starts]

	for start, gathered in parts:
		count = len(next(iter(gathered.values())))
		for oname, values in gathered.items():
			result[oname][start:start + count] = values
	return result


def compile_program(program, varying_names, uniforms, outputs):
	compiler = Compiler()
	inputs = seed_inputs(compiler, varying_names, uniforms)
	compiler.stmt(program)
	bound = tuple(output_register(compiler, name) for name in outputs)
	return Compiled(compiler.block, compiler.index_counter, inputs, bound)


def seed_inputs(compiler, varying_names, uniforms):
	inputs = {}
	for name in (*uniforms, *varying_names):
		if name in inputs:
			continue
		index = compiler.fresh_index()
		compiler.symbols[name] = (index,)
		inputs[name] = index
	return inputs


def output_register(compiler, name):
	if name not in compiler.symbols:
		raise KeyError(f"program did not assign {name!r}")
	slots = compiler.symbols[name]
	if len(slots) != 1:
		raise ValueError(f"output {name!r} has {len(slots)} components")
	return name, slots[0]


def execute(compiled, rows, names, uniforms, warp_size):
	count = rows.shape[0]
	varying = set(names)
	ev = Evaluator(warp_size)
	ev.registers = [np.zeros(warp_size, dtype=np.float64) for _ in range(compiled.register_count)]
	for name, value in uniforms.items():
		if name in varying:
			continue
		ev.registers[compiled.inputs[name]][:] = float(value)
	for column, name in enumerate(names):
		ev.registers[compiled.inputs[name]][:count] = rows[:, column]
	ev.stmt(compiled.program)
	return {name: ev.registers[index][:count].copy() for name, index in compiled.outputs}


def _as_buffer(varyings, names):
	if isinstance(varyings, dict):
		keys = list(names) if names is not None else list(varyings)
		columns = []
		lane_count = None
		for key in keys:
			column = np.asarray(varyings[key], dtype=np.float64)
			if column.ndim != 1:
				raise ValueError(f"varying {key!r} must be 1-D, got shape {column.shape}")
			if lane_count is None:
				lane_count = column.shape[0]
			elif column.shape[0] != lane_count:
				raise ValueError(
					f"varying {key!r} has length {column.shape[0]}, expected {lane_count}"
				)
			columns.append(column)
		if lane_count is None:
			return np.zeros((0, 0), dtype=np.float64), []
		if not columns:
			return np.zeros((lane_count, 0), dtype=np.float64), []
		return np.stack(columns, axis=1), keys

	buffer = np.asarray(varyings, dtype=np.float64)
	if buffer.ndim == 1:
		buffer = buffer.reshape(-1, 1)
	if buffer.ndim != 2:
		raise ValueError(f"varying buffer must have shape (lanes, channels), got {buffer.shape}")
	if names is None:
		raise ValueError("names is required when varyings is an array")
	names = list(names)
	if buffer.shape[1] != len(names):
		raise ValueError(f"{len(names)} names for {buffer.shape[1]} channels")
	return buffer, names
