module models

import os
import vtl
import vtl.nn.optimizers
import vtl.nn.types

const adagrad_training_checkpoint_test_dir = '/tmp/vtl_adagrad_training_checkpoint_test'

fn test_adagrad_training_checkpoint_restores_accumulators_and_model_state() ! {
	os.mkdir_all(adagrad_training_checkpoint_test_dir)!
	defer {
		os.rmdir_all(adagrad_training_checkpoint_test_dir) or {}
	}

	mut model := sequential_with_layers[f64]([]types.Layer[f64]{})
	model.input([2])
	model.linear(1)
	mut optimizer := optimizers.adagrad[f64](learning_rate: 0.1, weight_decay: 0.01)
	optimizer.build_params(model.info.layers)
	for i in 0 .. optimizer.params.len {
		optimizer.params[i].grad = vtl.full[f64](optimizer.params[i].value.shape, f64(i + 1))
	}
	optimizer.update()!
	path := '${adagrad_training_checkpoint_test_dir}/adagrad_training_checkpoint.json'
	model.save_adagrad_training_checkpoint(path, 3, 0.25, optimizer)!

	mut restored := sequential_with_layers[f64]([]types.Layer[f64]{})
	restored.input([2])
	restored.linear(1)
	mut restored_optimizer := optimizers.adagrad[f64](learning_rate: 0.5)
	restored_optimizer.build_params(restored.info.layers)
	epoch, loss := restored.load_adagrad_training_checkpoint(path, mut restored_optimizer)!
	assert epoch == 3
	assert loss == 0.25
	assert restored_optimizer.checkpoint_config() == optimizer.checkpoint_config()
	for i, parameter in optimizer.params {
		assert parameter.value.to_array() == restored_optimizer.params[i].value.to_array()
		assert optimizer.accumulated_sq_grads[i].to_array() == restored_optimizer.accumulated_sq_grads[i].to_array()
	}

	for i in 0 .. optimizer.params.len {
		optimizer.params[i].grad = vtl.full[f64](optimizer.params[i].value.shape, f64(i + 2))
		mut restored_parameter := restored_optimizer.params[i]
		restored_parameter.grad = vtl.full[f64](optimizer.params[i].value.shape, f64(i + 2))
	}
	optimizer.update()!
	restored_optimizer.update()!
	for i, parameter in optimizer.params {
		assert parameter.value.to_array() == restored_optimizer.params[i].value.to_array()
		assert optimizer.accumulated_sq_grads[i].to_array() == restored_optimizer.accumulated_sq_grads[i].to_array()
	}
}

fn test_copy_checkpoint_tensor_data_handles_non_contiguous_and_offset_targets() ! {
	source := vtl.from_array([f64(1.0), 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3])!
	backing := vtl.zeros[f64]([3, 2])
	mut transposed_target := backing.transpose([1, 0])!
	assert !transposed_target.is_row_major_contiguous()
	copy_checkpoint_tensor_data[f64](source, mut transposed_target)
	assert transposed_target.to_array() == [f64(1.0), 2.0, 3.0, 4.0, 5.0, 6.0]
	assert backing.to_array() == [f64(1.0), 4.0, 2.0, 5.0, 3.0, 6.0]

	offset_backing := vtl.from_array([f64(10.0), 20.0, 30.0, 40.0, 50.0, 60.0], [3, 2])!
	mut sliced_target := offset_backing.slice([1, 3], [0, 2])!
	assert sliced_target.shape == [2, 2]
	slice_source := vtl.from_array([f64(7.0), 8.0, 9.0, 11.0], [2, 2])!
	copy_checkpoint_tensor_data[f64](slice_source, mut sliced_target)
	assert sliced_target.to_array() == [f64(7.0), 8.0, 9.0, 11.0]
	assert offset_backing.to_array() == [f64(10.0), 20.0, 7.0, 8.0, 9.0, 11.0]
}
