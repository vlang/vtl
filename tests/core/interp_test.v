module core

import math
import vtl

fn test_interp_basic() ! {
	x := vtl.from_1d([0.0, 0.5, 1.0, 1.5, 2.0])!
	xp := vtl.from_1d([0.0, 1.0, 2.0])!
	fp := vtl.from_1d([0.0, 10.0, 20.0])!
	out := vtl.interp(x, xp, fp, none, none)!
	assert out.to_array() == [0.0, 5.0, 10.0, 15.0, 20.0]
}

fn test_interp_left_right() ! {
	x := vtl.from_1d([-1.0, 0.0, 2.0, 3.0])!
	xp := vtl.from_1d([0.0, 2.0])!
	fp := vtl.from_1d([0.0, 20.0])!
	out := vtl.interp(x, xp, fp, -5.0, 99.0)!
	assert out.to_array() == [-5.0, 0.0, 20.0, 99.0]
}

fn test_interp_left_right_single_sample() ! {
	x := vtl.from_1d([4.0, 5.0, 6.0])!
	xp := vtl.from_1d([5.0])!
	fp := vtl.from_1d([7.0])!
	out := vtl.interp(x, xp, fp, -5.0, 99.0)!
	assert out.to_array() == [-5.0, 7.0, 99.0]
}

fn test_interp_rejects_non_vector_xp() ! {
	x := vtl.from_1d([0.5])!
	xp := vtl.from_2d([[0.0, 1.0]])!
	fp := vtl.from_1d([0.0, 10.0])!
	if _ := vtl.interp(x, xp, fp, none, none) {
		assert false, 'expected error for rank-2 xp'
	}
}

fn test_interp_rejects_non_vector_fp() ! {
	x := vtl.from_1d([0.5])!
	xp := vtl.from_1d([0.0, 1.0])!
	fp := vtl.from_2d([[0.0, 10.0]])!
	if _ := vtl.interp(x, xp, fp, none, none) {
		assert false, 'expected error for rank-2 fp'
	}
}

fn test_interp_large_values_do_not_overflow() ! {
	x := vtl.from_1d([5e199])!
	xp := vtl.from_1d([0.0, 1e200])!
	fp := vtl.from_1d([0.0, 1e200])!
	out := vtl.interp(x, xp, fp, none, none)!
	assert math.abs(out.get_nth(0) / 5e199 - 1.0) < 1e-12
}

fn test_interp_exact_sample_ignores_nan_neighbor() ! {
	x := vtl.from_1d([1.0])!
	xp := vtl.from_1d([0.0, 1.0, 2.0])!
	fp := vtl.from_1d([0.0, 10.0, math.nan()])!
	out := vtl.interp(x, xp, fp, none, none)!
	assert out.get_nth(0) == 10.0
}

fn test_interp_multidim_x_is_valid() ! {
	x := vtl.from_2d([[0.5, 1.5]])!
	xp := vtl.from_1d([0.0, 1.0, 2.0])!
	fp := vtl.from_1d([0.0, 10.0, 20.0])!
	out := vtl.interp(x, xp, fp, none, none)!
	assert out.shape == [1, 2]
	assert out.to_array() == [5.0, 15.0]
}

fn test_interp_mismatched() ! {
	x := vtl.from_1d([0.0])!
	xp := vtl.from_1d([0.0, 1.0])!
	fp := vtl.from_1d([0.0])!
	if _ := vtl.interp(x, xp, fp, none, none) {
		assert false, 'expected error'
	}
}
