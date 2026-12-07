module core

import vtl
import math

fn test_i0_basic() ! {
	t := vtl.from_1d([0.0, 1.0])!
	out := vtl.i0(t)!
	assert math.abs(out.get_nth(0) - 1.0) < 1e-9
	assert math.abs(out.get_nth(1) - 1.2660658777520082) < 1e-9
}

fn test_i0_large() ! {
	t := vtl.from_1d([200.0, -200.0])!
	out := vtl.i0(t)!
	// NumPy 2.x reference for i0(+/-200); the series must stay convergent there.
	reference := 2.039687173409724e85
	for i in 0 .. 2 {
		value := out.get_nth(i)
		assert value == value
		assert math.abs(value / reference - 1.0) < 1e-12
	}
}
