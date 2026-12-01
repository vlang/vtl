module core

import math
import vtl

fn fast_values(n int) []f64 {
	mut state := u64(2463534242)
	mut values := []f64{len: n}
	for i in 0 .. n {
		state ^= state << 13
		state ^= state >> 7
		state ^= state << 17
		values[i] = f64(i64(state % 997) - 498)
	}
	return values
}

fn ref_line_arg(line []f64, maximum bool) int {
	mut best := 0
	if line[0] != line[0] {
		return 0
	}
	for i in 1 .. line.len {
		v := line[i]
		if v != v {
			return i
		}
		if (maximum && v > line[best]) || (!maximum && v < line[best]) {
			best = i
		}
	}
	return best
}

fn test_flat_arg_extrema_dense_matches_reference() ! {
	for n in [1, 31, 32, 64, 1001] {
		values := fast_values(n)
		t := vtl.from_1d[f64](values)!
		assert t.argmax_flat()! == ref_line_arg(values, true)
		assert t.argmin_flat()! == ref_line_arg(values, false)
	}
	mut with_nan := fast_values(200)
	with_nan[150] = math.nan()
	with_nan[120] = math.nan()
	tn := vtl.from_1d[f64](with_nan)!
	assert tn.argmax_flat()! == 120
	assert tn.argmin_flat()! == 120
	mut f32_values := []f32{len: 100}
	for i in 0 .. 100 {
		f32_values[i] = f32((i * 13) % 17)
	}
	t32 := vtl.from_1d[f32](f32_values)!
	mut ref32_max := 0
	for i in 1 .. 100 {
		if f32_values[i] > f32_values[ref32_max] {
			ref32_max = i
		}
	}
	assert t32.argmax_flat()! == ref32_max
	assert t32.argmin_flat()! == 0
	ints := vtl.from_1d[int]([3, 9, 1, 9, 1])!
	assert ints.argmax_flat()! == 1
	assert ints.argmin_flat()! == 2
}

fn test_innermost_axis_extrema_match_reference() ! {
	rows := 5
	cols := 70
	mut values := fast_values(rows * cols)
	values[2 * cols + 40] = math.nan()
	values[3 * cols + 0] = math.nan()
	m := vtl.from_array[f64](values, [rows, cols])!
	amax := m.argmax_axis(1)!
	amin := m.argmin_axis(1)!
	vmax := m.max_axis(1)!
	vmin := m.min_axis(1)!
	for r in 0 .. rows {
		line := values[r * cols..(r + 1) * cols].clone()
		assert amax.get([r, 0]) == ref_line_arg(line, true)
		assert amin.get([r, 0]) == ref_line_arg(line, false)
		expected_max := line[ref_line_arg(line, true)]
		expected_min := line[ref_line_arg(line, false)]
		if expected_max != expected_max {
			assert math.is_nan(vmax.get([r, 0]))
			assert math.is_nan(vmin.get([r, 0]))
		} else {
			assert vmax.get([r, 0]) == expected_max
			assert vmin.get([r, 0]) == expected_min
		}
	}
	// Outer axis and strided views keep the generic path and agree with it.
	outer := m.argmax_axis(0)!
	for c in 0 .. cols {
		mut col := []f64{len: rows}
		for r in 0 .. rows {
			col[r] = values[r * cols + c]
		}
		assert outer.get([0, c]) == ref_line_arg(col, true)
	}
	tr := m.transpose([1, 0])!
	tr_amax := tr.argmax_axis(0)!
	for r in 0 .. rows {
		assert tr_amax.get([0, r]) == amax.get([r, 0])
	}
}
