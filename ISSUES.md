- Reassigning a vector stores each component immediately, so a later component can read a register this same declaration already overwrote.

  example:

  v = vec3(1, 2, 3)
  v = vec3(z(v), x(v), y(v))
  -- at this point v is (3, 3, 3) instead of the expected (3, 1, 2)
