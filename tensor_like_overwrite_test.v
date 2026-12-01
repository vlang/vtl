module vtl

fn test_tensor_like_overwrite_numeric_keeps_layout_and_full_length() ! {
	t := from_1d[f64]([1.0, 2.0, 3.0, 4.0])!
	r := tensor_like_overwrite[f64](t)
	assert r.shape == t.shape
	assert r.strides == t.strides
	assert r.size == t.size
	assert r.data.data.len == t.data.data.len
}

fn test_tensor_like_overwrite_non_numeric_stays_zeroed() ! {
	t := from_1d[bool]([true, false, true])!
	r := tensor_like_overwrite[bool](t)
	assert r.data.data == [false, false, false]
}

fn test_elementwise_ops_overwrite_every_element_across_gc() ! {
	n := 4096
	mut av := []f64{len: n}
	mut bv := []f64{len: n}
	for i in 0 .. n {
		av[i] = f64(i)
		bv[i] = f64(2 * i + 1)
	}
	a := from_1d[f64](av)!
	b := from_1d[f64](bv)!
	// Allocate many result buffers (more than the collector keeps live) and
	// force collections between them: recycled, unzeroed memory must never
	// leak stale values into a result.
	for round in 0 .. 64 {
		s := a.add(b)!
		m := a.multiply(b)!
		sc := a.add_scalar(f64(round))!
		for i in 0 .. n {
			assert s.data.data[i] == av[i] + bv[i]
			assert m.data.data[i] == av[i] * bv[i]
			assert sc.data.data[i] == av[i] + f64(round)
		}
		if round % 16 == 0 {
			gc_collect()
		}
	}
}

fn test_integer_elementwise_overwrite() ! {
	a := from_1d[int]([1, 2, 3, 4])!
	b := from_1d[int]([10, 20, 30, 40])!
	sum := a.add(b)!
	assert sum.data.data == [11, 22, 33, 44]
	tripled := a.map_values[int](fn (x int) int {
		return x * 3
	})
	assert tripled.data.data == [3, 6, 9, 12]
}

fn test_empty_tensor_elementwise_overwrite() ! {
	a := from_1d[f64]([]f64{})!
	b := from_1d[f64]([]f64{})!
	assert a.add(b)!.size == 0
}

fn test_tanh_promoted_overwrites_every_element() ! {
	n := 1000
	mut vals := []f64{len: n}
	for i in 0 .. n {
		vals[i] = f64(i) / 100.0 - 5.0
	}
	t := from_1d[f64](vals)!
	for _ in 0 .. 8 {
		r := tanh_promoted[f64, f64](t)!
		assert r.size == n
		assert r.data.data[0] > -1.0 && r.data.data[0] < -0.9999
		assert r.data.data[n - 1] > 0.99 && r.data.data[n - 1] < 1.0
		assert r.data.data[500] == 0.0
	}
}
