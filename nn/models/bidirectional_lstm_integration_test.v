module models

import vtl
import vtl.autograd
import vtl.nn.layers
import vtl.nn.optimizers

fn test_bidirectional_lstm_plugs_into_sequential_and_optimizer() ! {
	ctx := autograd.ctx[f64]()
	input := layers.input_layer[f64](ctx, [2, 3, 2])
	bidirectional := layers.bidirectional_lstm_layer[f64](ctx, 2, 4, 2)!

	mut model := sequential_from_ctx_with_layers[f64](ctx, [input, bidirectional])
	assert model.info.layers.len == 2
	assert model.info.layers[1].output_shape() == [4]

	mut optimizer := optimizers.adam_optimizer[f64](learning_rate: 0.01)
	optimizer.build_params(model.info.layers)
	assert optimizer.params.len == 16

	values := [
		f64(0.2),
		-0.1,
		0.4,
		0.3,
		-0.2,
		0.5,
		0.1,
		-0.3,
		0.6,
		0.2,
		-0.4,
		0.5,
	]
	x := ctx.variable(vtl.from_array(values, [2, 3, 2])!, requires_grad: true)
	output := model.forward(x)!
	assert output.value.shape == [2, 3, 4]
	loss := output.sum()!
	loss.backprop()!
	assert x.grad.to_array().any(it != 0)
}
