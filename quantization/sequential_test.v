module quantization

import math
import vtl
import vtl.autograd
import vtl.nn.models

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
	quantized := quantize_sequential_f32(model, params, -128, 127)!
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

fn test_sequential_conversion_rejects_unsupported_layers() ! {
	ctx := autograd.ctx[f32]()
	mut model := seq_test_model(ctx)
	model.tanh()
	params := new_params(0.01, 0, -128, 127)!
	quantize_sequential_f32(model, params, -128, 127) or {
		assert err.msg().contains('unsupported layer')
		return
	}
	assert false, 'unsupported layer should be rejected'
}

fn test_sequential_conversion_rejects_empty_model() ! {
	ctx := autograd.ctx[f32]()
	mut model := models.sequential_from_ctx[f32](ctx)
	model.input([2])
	params := new_params(0.01, 0, -128, 127)!
	quantize_sequential_f32(model, params, -128, 127) or {
		assert err.msg().contains('no convertible layers')
		return
	}
	assert false, 'model without convertible layers should be rejected'
}
