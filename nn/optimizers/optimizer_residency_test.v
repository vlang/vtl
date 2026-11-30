module optimizers

import os
import vtl.autograd_cuda

fn restore_env(name string, previous string) {
	if previous.len == 0 {
		os.unsetenv(name)
	} else {
		os.setenv(name, previous, true)
	}
}

fn test_resident_flag_is_opt_in() {
	use_cuda := os.getenv('VTL_USE_CUDA')
	optimizer := os.getenv('VTL_CUDA_OPTIMIZER')
	resident := os.getenv('VTL_CUDA_OPTIMIZER_RESIDENT')
	defer {
		restore_env('VTL_USE_CUDA', use_cuda)
		restore_env('VTL_CUDA_OPTIMIZER', optimizer)
		restore_env('VTL_CUDA_OPTIMIZER_RESIDENT', resident)
	}

	os.setenv('VTL_USE_CUDA', '1', true)
	os.setenv('VTL_CUDA_OPTIMIZER', '1', true)
	os.unsetenv('VTL_CUDA_OPTIMIZER_RESIDENT')
	assert !autograd_cuda.cuda_optimizer_resident()

	os.setenv('VTL_CUDA_OPTIMIZER_RESIDENT', '1', true)
	assert autograd_cuda.cuda_optimizer_resident()

	os.setenv('VTL_CUDA_OPTIMIZER', '0', true)
	assert !autograd_cuda.cuda_optimizer_resident()
}

fn test_checkpoint_sync_requires_a_session() {
	mut m := [f64(0)]
	mut v := [f64(0)]
	mut theta := [f64(1)]
	sync_optimizer_state_f64(unsafe { nil }, 0, mut m, mut v, mut theta) or {
		assert err.msg().len > 0
		return
	}
	assert false, 'sync without a session should fail explicitly'
}

fn test_cpu_fallback_is_disallowed_for_resident_state() {
	assert !adam_cpu_fallback_allowed(true, true)
	assert adam_cpu_fallback_allowed(true, false)
	assert adam_cpu_fallback_allowed(false, true)
}

fn test_cpu_adam_step_still_works_without_session() {
	grad := [f64(1)]
	mut theta := [f64(1)]
	mut m := [f64(0)]
	mut v := [f64(0)]
	params := AdamStepParams{ beta1: 0.9, beta2: 0.999, lr_t: 0.1, epsilon: 1e-8 }
	adam_step_f64(grad, mut theta, mut m, mut v, params, unsafe { nil }, 0) or { panic(err) }
	assert theta[0] < 1.0
	assert m[0] > 0.0
	assert v[0] > 0.0
}
