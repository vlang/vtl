module quantization

import math
import vtl
import vtl.autograd
import vtl.nn.layers
import vtl.nn.models
import vtl.nn.types

fn seq_test_model(ctx &autograd.Context[f32]) &models.Sequential[f32] {
	mut model := models.sequential_from_ctx[f32](ctx)
	model.input([2])
	model.linear(3)
	model.relu()
	model.linear(1)

	first := model.info.layers[1].variables()
	first[0].value.set_nth(0, f32(0.5))
	first[0].value.set_nth(1, -0.25)
	first[0].value.set_nth(2, 0.75)
	first[0].value.set_nth(3, -0.5)
	first[0].value.set_nth(4, 0.25)
	first[0].value.set_nth(5, 0.125)
	for i in 0 .. 3 {
		first[1].value.set_nth(i, f32(0) - f32(i) * 0.1)
	}
	second := model.info.layers[3].variables()
	for i in 0 .. 3 {
		second[0].value.set_nth(i, f32(i + 1) * 0.2)
	}
	second[1].value.set_nth(0, 0.05)
	return model
}

fn test_sequential_conversion_matches_eager_within_tolerance() ! {
	mut ctx := autograd.ctx[f32]()
	model := seq_test_model(ctx)
	params := new_params(0.01, 0, -128, 127)!
	quantized := quantize_sequential_f32(model, [params, params], -128, 127)!
	assert quantized.step_count() == 3

	input := vtl.from_array([f32(0.4), -0.6, 0.2, 0.8], [2, 2])!
	expected := quantized.forward(input)!
	assert expected.shape == [2, 1]

	ctx.no_grad = true
	input_var := ctx.variable(input, requires_grad: false)
	eager := model.forward(input_var)!
	for i in 0 .. expected.size() {
		diff := math.abs(expected.get_nth[f32](i) - eager.value.get_nth[f32](i))
		assert diff < 0.1, 'converted output differs from eager at ${i}: ${diff}'
	}
}

fn given_layers_test_model(ctx &autograd.Context[f32]) []types.Layer[f32] {
	mut given := []types.Layer[f32]{}
	given << layers.input_layer[f32](ctx, [2])
	given << layers.linear_layer[f32](ctx, 2, 1)
	variables := given[1].variables()
	variables[0].value.set_nth(0, 0.5)
	variables[0].value.set_nth(1, -0.25)
	variables[1].value.set_nth(0, 0.1)
	return given
}

fn assert_given_layers_conversion(model &models.Sequential[f32]) ! {
	assert model.info.layer_types == ['InputLayer', 'LinearLayer']
	params := new_params(0.01, 0, -128, 127)!
	quantized := quantize_sequential_f32(model, [params], -128, 127)!
	assert quantized.step_count() == 1
	output := quantized.forward(vtl.from_array([f32(0.4), -0.6], [1, 2])!)!
	assert output.shape == [1, 1]
	assert math.abs(output.get_nth[f32](0) - 0.45) < 0.1
}

fn test_sequential_conversion_with_sequential_with_layers() ! {
	ctx := autograd.ctx[f32]()
	model := models.sequential_with_layers[f32](given_layers_test_model(ctx))
	assert_given_layers_conversion(model)!
}

fn test_sequential_conversion_with_sequential_from_ctx_with_layers() ! {
	ctx := autograd.ctx[f32]()
	model := models.sequential_from_ctx_with_layers[f32](ctx, given_layers_test_model(ctx))
	assert_given_layers_conversion(model)!
}

fn test_sequential_conversion_rejects_unsupported_given_layers() ! {
	ctx := autograd.ctx[f32]()
	mut given := given_layers_test_model(ctx)
	given << layers.tanh_layer[f32](ctx, [1])
	model := models.sequential_from_ctx_with_layers[f32](ctx, given)
	params := new_params(0.01, 0, -128, 127)!
	quantize_sequential_f32(model, [params], -128, 127) or {
		assert err.msg().contains('unsupported layer')
		return
	}
	assert false, 'unsupported given layer should be rejected'
}

fn test_sequential_conversion_rejects_unsupported_layers() ! {
	ctx := autograd.ctx[f32]()
	mut model := seq_test_model(ctx)
	model.tanh()
	params := new_params(0.01, 0, -128, 127)!
	quantize_sequential_f32(model, [params, params], -128, 127) or {
		assert err.msg().contains('unsupported layer')
		return
	}
	assert false, 'unsupported layer should be rejected'
}

fn test_sequential_conversion_rejects_empty_model() ! {
	ctx := autograd.ctx[f32]()
	mut model := models.sequential_from_ctx[f32](ctx)
	model.input([2])
	quantize_sequential_f32(model, [], -128, 127) or {
		assert err.msg().contains('no convertible layers')
		return
	}
	assert false, 'model without convertible layers should be rejected'
}

fn two_linear_test_model(ctx &autograd.Context[f32]) &models.Sequential[f32] {
	mut model := models.sequential_from_ctx[f32](ctx)
	model.input([2])
	model.linear(2)
	model.linear(1)
	first := model.info.layers[1].variables()
	first[0].value.set_nth(0, 64.0)
	first[0].value.set_nth(1, 0.0)
	first[0].value.set_nth(2, 0.0)
	first[0].value.set_nth(3, 64.0)
	first[1].value.set_nth(0, 0.0)
	first[1].value.set_nth(1, 0.0)
	second := model.info.layers[2].variables()
	second[0].value.set_nth(0, 1.0)
	second[0].value.set_nth(1, 1.0)
	second[1].value.set_nth(0, 0.0)
	return model
}

fn test_sequential_uses_per_layer_activation_params() ! {
	ctx := autograd.ctx[f32]()
	model := two_linear_test_model(ctx)
	input_params := new_params(0.1, 0, -128, 127)!
	hidden_params := new_params(0.5, 0, -128, 127)!
	quantized := quantize_sequential_f32(model, [input_params, hidden_params], -128, 127)!
	assert quantized.step_count() == 2
	assert quantized.steps[0].linear.input_params.scale == 0.1
	assert quantized.steps[1].linear.input_params.scale == 0.5

	output := quantized.forward(vtl.from_array([f32(0.5), 0.25], [1, 2])!)!
	// Reusing the input scale for the hidden layer clips 32/16 to 12.7 and
	// produces ~25.4 instead of the f32 result of 48.
	assert math.abs(output.get_nth[f32](0) - 48.0) < 4.0, 'per-layer params: got ${output.get_nth[f32](0)}'
}

fn test_sequential_rejects_wrong_param_count() ! {
	ctx := autograd.ctx[f32]()
	model := two_linear_test_model(ctx)
	params := new_params(0.1, 0, -128, 127)!
	quantize_sequential_f32(model, [params], -128, 127) or {
		assert err.msg().contains('expected 2 activation parameter sets')
		return
	}
	assert false, 'one parameter set for two Linear layers should be rejected'
}

fn test_sequential_conversion_with_sigmoid_layer() ! {
	ctx := autograd.ctx[f32]()
	mut model := models.sequential_from_ctx[f32](ctx)
	model.input([2])
	model.linear(1)
	model.sigmoid()
	variables := model.info.layers[1].variables()
	variables[0].value.set_nth(0, 0.5)
	variables[0].value.set_nth(1, -0.25)
	variables[1].value.set_nth(0, 0.1)
	params := new_params(0.01, 0, -128, 127)!
	quantized := quantize_sequential_f32(model, [params], -128, 127)!
	assert quantized.step_count() == 2
	assert quantized.steps[1].kind == .sigmoid

	input := vtl.from_array([f32(0.4), -0.6], [1, 2])!
	output := quantized.forward(input)!
	value := output.get_nth[f32](0)
	assert value > 0.0 && value < 1.0, 'sigmoid output must lie in (0, 1), got ${value}'
	linear_out := quantized.steps[0].linear.forward(input)!
	expected := 1.0 / (1.0 + math.exp(-f64(linear_out.get_nth[f32](0))))
	assert math.abs(f64(value) - expected) < 1e-6
}

fn test_sequential_forward_checks_input_layer_shape() ! {
	ctx := autograd.ctx[f32]()
	model := two_linear_test_model(ctx)
	params := new_params(0.1, 0, -128, 127)!
	quantized := quantize_sequential_f32(model, [params, params], -128, 127)!
	quantized.forward(vtl.from_array([f32(0.5), 0.25, 0.1], [1, 3])!) or {
		assert err.msg().contains('InputLayer expects 2')
		return
	}
	assert false, 'wrong input feature count should be rejected'
}

fn test_sequential_conversion_rejects_nil_model() ! {
	quantize_sequential_f32(unsafe { nil }, [], -128, 127) or {
		assert err.msg().contains('model is nil')
		return
	}
	assert false, 'nil model should be rejected'
}
