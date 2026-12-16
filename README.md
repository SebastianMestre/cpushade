# cpushade

cpushade is a small shader-like language and a data-parallel interpreter written on top of NumPy.

Its values include scalars and vectors.

Conceptually, a cpushade program is executed for every pixel in an image, independently of other pixels.

## Core language

The core language is a simpler one. The only type of values it has is scalars. In particular, `vec3` operations are lowered to operations on individual components. This language also has no named variables, but uses numbered registers instead.

These two decisions are motivated purely by simplicity and interpreter performance.

## Interpreter

In practice, the image is split into groups of N pixels, called warps, and one evaluator is run per warp.

Variable storage and operations are centralized per warp.

That is, a numpy array is stored for each variable (each array item is the value of the variable for a single thread), and operations are performed vectorized on these arrays. This allows us to leverage efficient numpy operations to perform the computations for all threads in a warp at once.

> It is recommended to keep the warp size under 496, the cutoff for numpy's small array allocator, which is significantly faster than the general one.

> This should also explain why `vec3` operations are lowered to scalar code: since the interpreter is already vectorized across threads, vectorizing within a thread was found to be just inconvenient and give no performance gain.

### Branching

Both the surface and core languages support branching.

When all threads in a warp execute the same branch, this is perfectly fine.

However, when threads in a warp execute different branches ("divergent" branches), the interpreter runs both branches sequentially, and then masks the results.

> The current implementation is very naive and copies registers that were not touched in either branch.

> This should tell you something about how to pick the warp size, too. Usually you want as big a size as possible to leverage vectorization and avoid interpreter overhead. However, highly branchy code may become highly divergent with big warps, which will severely degrade performance.

## Run

Python 3.14. From the repo root:

```
uv run python src/cpushade/raymarcher.py raymarch.png
uv run python src/cpushade/raymarch_vec.py raymarch-vec.png
```

`raymarcher.py` and `raymarch_vec.py` implement a simple SDF sphere tracer plus a basic shading model. The first is written with a scalar per component. The second uses `vec3`. Both compile to scalar core.

`--width`, `--height`, `--angle`, and `--warp-size` change the frame. `--serial` runs one warp at a time. The default frame is 128 by 128, and the default warp size is 32.

`uv run python -m cpushade.pretty` writes both lowered programs to `lowered/`.

## AI

An AI assistant wrote `raymarcher.py`, `raymarch_vec.py`, `harness.py`, `pretty.py`, and this README. The raymarchers are based on [viewer/main.js](https://github.com/SebastianMestre/school/blob/259285a9186a482de7c9ebd7b8bc016e589b660a/university/sdf-dsl/viewer/main.js#L145) in the sdf-dsl project from Sebastian Mestre's school repo. Each AI-written module starts with a comment that says so. Sebastian Mestre wrote the surface language, the core language, the compiler, and the evaluator.
