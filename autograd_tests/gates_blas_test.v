module autograd_tests

import math
import vtl
import vtl.autograd

fn test_matmul_f64_transposed_view_and_backward() {
	ctx := autograd.ctx[f64]()
	a := ctx.variable(vtl.from_2d([[1.0, 2.0], [3.0, 4.0]])!)
	b := ctx.variable(vtl.from_2d([[5.0, 6.0], [7.0, 8.0]])!.t()!)

	mut result := a.matmul(b)!
	assert result.value.array_equal(vtl.from_2d([[17.0, 23.0], [39.0, 53.0]])!)
	result.backprop()!

	assert a.grad.array_equal(vtl.from_2d([[12.0, 14.0], [12.0, 14.0]])!)
	assert b.grad.array_equal(vtl.from_2d([[4.0, 4.0], [6.0, 6.0]])!)
}

fn test_matmul_f32_keeps_dtype() {
	ctx := autograd.ctx[f32]()
	a := ctx.variable(vtl.from_2d[f32]([[f32(1.0), 2.0], [3.0, 4.0]])!)
	b := ctx.variable(vtl.from_2d[f32]([[f32(5.0), 6.0], [7.0, 8.0]])!)

	mut result := a.matmul(b)!
	assert result.value.array_equal(vtl.from_2d[f32]([[f32(19.0), 22.0], [43.0, 50.0]])!)
	result.backprop()!

	assert a.grad.array_equal(vtl.from_2d[f32]([[f32(11.0), 15.0], [11.0, 15.0]])!)
	assert b.grad.array_equal(vtl.from_2d[f32]([[f32(4.0), 4.0], [6.0, 6.0]])!)
}

fn test_matmul_f32_transposed_and_rectangular_grad_check() ! {
	ctx := autograd.ctx[f32]()
	b_const := ctx.variable(vtl.from_array([f32(0.4), -0.3, 0.8, 0.2, -0.5, 0.6, 0.1, -0.7, 0.3,
		0.5, -0.2, 0.9], [3, 4])!.t()!, requires_grad: false)
	mut a := ctx.variable(vtl.from_array([f32(0.2), -0.4, 0.7, 0.1, 0.5, -0.3, 0.8, -0.2, 0.3,
		0.6, -0.1, 0.4], [3, 4])!)
	ok_a := autograd.grad_check[f32](mut a, fn [b_const] (x &autograd.Variable[f32]) !&autograd.Variable[f32] {
		return x.matmul(b_const)
	}, 1e-3, 1e-4)!
	assert ok_a

	a_const := ctx.variable(vtl.from_array([f32(0.3), -0.2, 0.5, 0.4, -0.6, 0.7], [2, 3])!,
		requires_grad: false
	)
	mut b := ctx.variable(vtl.from_array([f32(0.1), 0.5, -0.4, 0.2, 0.6, -0.3, 0.7, -0.1, 0.2,
		0.8, -0.5, 0.3], [3, 4])!)
	ok_b := autograd.grad_check[f32](mut b, fn [a_const] (y &autograd.Variable[f32]) !&autograd.Variable[f32] {
		return a_const.matmul(y)
	}, 1e-3, 1e-4)!
	assert ok_b
}

fn test_matmul_f64_grad_check() ! {
	ctx := autograd.ctx[f64]()
	b_const := ctx.variable(vtl.from_array([0.4, -0.3, 0.8, 0.2, -0.5, 0.6], [3, 2])!,
		requires_grad: false
	)
	mut a := ctx.variable(vtl.from_array([0.2, -0.4, 0.7, 0.1, 0.5, -0.3], [2, 3])!)
	ok := autograd.grad_check[f64](mut a, fn [b_const] (x &autograd.Variable[f64]) !&autograd.Variable[f64] {
		return x.matmul(b_const)
	}, 1e-6, 1e-6)!
	assert ok
}

fn test_matmul_f32_non_contiguous_strided_view() ! {
	ctx := autograd.ctx[f32]()
	mut a_t := vtl.from_array([f32(1.0), 2.0, 3.0, 4.0], [2, 2])!
	a_t.strides[1] = -1
	a := ctx.variable(a_t)
	b := ctx.variable(vtl.from_2d[f32]([[f32(1.0), 0.0], [2.0, 1.0]])!)
	mut out := a.matmul(b)!
	// a_logical = [[2, 1], [4, 3]]
	// [[2, 1], [4, 3]] @ [[1, 0], [2, 1]] = [[4, 1], [10, 3]]
	assert math.abs(f64(out.value.get([0, 0]) - 4.0)) < 1e-6
	assert math.abs(f64(out.value.get([0, 1]) - 1.0)) < 1e-6
	assert math.abs(f64(out.value.get([1, 0]) - 10.0)) < 1e-6
	assert math.abs(f64(out.value.get([1, 1]) - 3.0)) < 1e-6
	out.backprop()!
	assert a.grad.shape == [2, 2]
}
