module optimizers

import math
import vtl
import vtl.autograd

fn non_finite_parameter(c &autograd.Context[f64], value f64) &autograd.Variable[f64] {
	return c.variable(vtl.from_1d([value]) or { panic(err) })
}

fn test_sgd_propagates_nan_gradient() ! {
	c := autograd.ctx[f64]()
	mut parameter := non_finite_parameter(c, 5.0)
	mut optimizer := sgd[f64](learning_rate: 0.1)
	optimizer.params << parameter
	parameter.grad.set_nth(0, math.nan())
	optimizer.update()!
	assert math.is_nan(parameter.value.get_nth(0)), 'NaN gradient must propagate like PyTorch'
}

fn test_sgd_propagates_infinite_gradient() ! {
	c := autograd.ctx[f64]()
	mut parameter := non_finite_parameter(c, 5.0)
	mut optimizer := sgd[f64](learning_rate: 0.1)
	optimizer.params << parameter
	parameter.grad.set_nth(0, math.inf(1))
	optimizer.update()!
	assert math.is_inf(parameter.value.get_nth(0), -1)
}

fn test_sgd_zero_gradient_keeps_parameter() ! {
	c := autograd.ctx[f64]()
	mut parameter := non_finite_parameter(c, 5.0)
	mut optimizer := sgd[f64](learning_rate: 0.1)
	optimizer.params << parameter
	optimizer.update()!
	assert parameter.value.get_nth(0) == 5.0
}

fn test_adam_propagates_nan_gradient() ! {
	c := autograd.ctx[f64]()
	mut parameter := non_finite_parameter(c, 1.0)
	mut optimizer := adam_optimizer[f64](learning_rate: 0.01)
	optimizer.params << parameter
	optimizer.first_moments << vtl.zeros_like[f64](parameter.grad)
	optimizer.second_moments << vtl.zeros_like[f64](parameter.grad)
	parameter.grad.set_nth(0, math.nan())
	optimizer.update()!
	assert math.is_nan(parameter.value.get_nth(0)), 'NaN gradient must propagate through Adam'
}

fn test_adamw_propagates_infinite_gradient() ! {
	c := autograd.ctx[f64]()
	mut parameter := non_finite_parameter(c, 1.0)
	mut optimizer := adamw[f64](learning_rate: 0.01)
	optimizer.params << parameter
	optimizer.first_moments << vtl.zeros_like[f64](parameter.grad)
	optimizer.second_moments << vtl.zeros_like[f64](parameter.grad)
	parameter.grad.set_nth(0, math.inf(1))
	optimizer.update()!
	assert math.is_nan(parameter.value.get_nth(0)) || math.is_inf(parameter.value.get_nth(0), 0)
}

fn test_rmsprop_propagates_nan_gradient() ! {
	c := autograd.ctx[f64]()
	mut parameter := non_finite_parameter(c, 2.0)
	mut optimizer := rmsprop[f64](learning_rate: 0.01)
	optimizer.params << parameter
	optimizer.sq_avg << vtl.zeros_like[f64](parameter.grad)
	parameter.grad.set_nth(0, math.nan())
	optimizer.update()!
	assert math.is_nan(parameter.value.get_nth(0))
}
