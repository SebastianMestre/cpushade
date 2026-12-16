"""Run a program over a buffer of varyings, one interpreter per warp."""

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from eval import Evaluator


def run(program, varyings, warp_size, outputs, names=None, uniforms=None, parallel=True, workers=None):
	"""Evaluate `program` once per lane of `varyings`.

	`varyings` is either a float array of shape (lane_count, channel_count),
	or a dict of 1-D arrays keyed by name. Array inputs need `names`, one
	entry per channel, in column order.

	Lanes are split into contiguous blocks of `warp_size`. The tail is padded
	with zeros so every interpreter sees a full warp; padded lanes are dropped
	from the result. Each block gets its own Evaluator. Blocks run on a thread
	pool when `parallel` is set and there is more than one block.

	`uniforms` is a dict of scalars, broadcast to every lane. A varying of the
	same name replaces the uniform.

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

	starts = list(range(0, lane_count, warp_size))

	def run_block(start):
		stop = min(start + warp_size, lane_count)
		count = stop - start
		ev = Evaluator(warp_size)
		for uname, uval in uniforms.items():
			ev.locals[uname] = np.full(warp_size, float(uval), dtype=np.float64)
		for index, name in enumerate(names):
			lane = np.zeros(warp_size, dtype=np.float64)
			lane[:count] = buffer[start:stop, index]
			ev.locals[name] = lane
		ev.stmt(program)
		gathered = {}
		for oname in outputs:
			if oname not in ev.locals:
				raise KeyError(f"program did not assign {oname!r}")
			gathered[oname] = np.asarray(ev.locals[oname][:count], dtype=np.float64).copy()
		return start, gathered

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
