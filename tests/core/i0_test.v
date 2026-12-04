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
	t := vtl.from_1d([200.0])!
	out := vtl.i0(t)!
	// should be finite and positive (modified Bessel grows ~ e^200)
	assert out.get_nth(0) > 0
	assert out.get_nth(0) == out.get_nth(0)
	assert out.get_nth(0) > 1e80
}
