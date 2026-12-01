module optimizers

import math
import os
import vtl.autograd
import vtl.autograd_cuda

fn restore_residency_env(use_cuda string, optimizer string, resident string) {
	if use_cuda.len == 0 {
		os.unsetenv('VTL_USE_CUDA')
	} else {
		os.setenv('VTL_USE_CUDA', use_cuda, true)
	}
	if optimizer.len == 0 {
		os.unsetenv('VTL_CUDA_OPTIMIZER')
	} else {
		os.setenv('VTL_CUDA_OPTIMIZER', optimizer, true)
	}
	if resident.len == 0 {
		os.unsetenv('VTL_CUDA_OPTIMIZER_RESIDENT')
	} else {
		os.setenv('VTL_CUDA_OPTIMIZER_RESIDENT', resident, true)
	}
}

fn enable_resident_optimizer() (string, string, string) {
	use_cuda := os.getenv('VTL_USE_CUDA')
	optimizer := os.getenv('VTL_CUDA_OPTIMIZER')
	resident := os.getenv('VTL_CUDA_OPTIMIZER_RESIDENT')
	os.setenv('VTL_USE_CUDA', '1', true)
	os.setenv('VTL_CUDA_OPTIMIZER', '1', true)
	os.setenv('VTL_CUDA_OPTIMIZER_RESIDENT', '1', true)
	return use_cuda, optimizer, resident
}

fn residency_test_step_params() AdamStepParams {
	return AdamStepParams{ beta1: 0.9, beta2: 0.999, lr_t: 0.1, epsilon: 1e-8 }
}

fn test_resident_adam_mirrors_theta_to_cpu() ! {
	$if !cuda ? {
		return
	}
	if os.getenv('VTL_TEST_CUDA') != '1' {
		return
	}
	use_cuda, optimizer, resident := enable_resident_optimizer()
	defer {
		restore_residency_env(use_cuda, optimizer, resident)
	}
	mut c := autograd.ctx[f64]()
	autograd_cuda.attach_context_session(mut c)
	grad := [f64(1.0)]
	mut theta := [f64(1.0)]
	mut m := [f64(0.0)]
	mut v := [f64(0.0)]
	p := residency_test_step_params()
	for _ in 0 .. 2 {
		adam_step_f64(grad, mut theta, mut m, mut v, p, c.device_session, 0) or { panic(err) }
	}

	// LinearLayer reads the CPU Variable.value; it must have moved off 1.0.
	assert math.abs(theta[0] - 1.0) > 1e-6, 'resident Adam left CPU theta frozen at ${theta[0]}'
	mut cpu_theta := [f64(1.0)]
	mut cpu_m := [f64(0.0)]
	mut cpu_v := [f64(0.0)]
	for _ in 0 .. 2 {
		adam_step_f64_cpu(grad, mut cpu_theta, mut cpu_m, mut cpu_v, p)
	}
	assert math.abs(theta[0] - cpu_theta[0]) < 1e-6, 'resident theta ${theta[0]} != cpu ${cpu_theta[0]}'
}

fn test_sync_rejects_uninitialized_resident_slot() ! {
	$if cuda ? {
		if os.getenv('VTL_TEST_CUDA') != '1' {
			return
		}
		mut s := autograd_cuda.new_device_session()
		s.enabled = true
		_ := s.ensure_opt_slot(0, 2) or { panic(err) }
		mut m := [f64(0.0), 0.0]
		mut v := [f64(0.0), 0.0]
		mut theta := [f64(0.0), 0.0]
		s.sync_optimizer_slot_f64(0, mut m, mut v, mut theta) or {
			assert err.msg().contains('not been initialized'), 'unexpected error: ${err.msg()}'
			return
		}
		assert false, 'sync must reject a slot whose device buffers were never filled'
	}
}

$if cuda ? {
	// A CUDA failure at any stage of the very first Adam step must leave a
	// consistent state: host m/v/theta follow the CPU step exactly, the device
	// copy is dropped (gpu_sync false) and the next step retries cleanly (#934).
	fn run_first_step_fault_case(resident bool, fault_at int) bool {
		use_cuda, optimizer, res := enable_resident_optimizer()
		defer {
			restore_residency_env(use_cuda, optimizer, res)
		}
		if !resident {
			os.setenv('VTL_CUDA_OPTIMIZER_RESIDENT', '0', true)
		}
		mut c := autograd.ctx[f64]()
		autograd_cuda.attach_context_session(mut c)
		s := unsafe { &autograd_cuda.DeviceSession(c.device_session) }
		grad := [f64(0.5), -0.25, 1.0]
		p := residency_test_step_params()
		mut th := [f64(2.0), 3.0, -1.0]
		mut m := [f64(0.1), 0.2, 0.3]
		mut v := [f64(0.01), 0.02, 0.03]
		mut th_cpu := th.clone()
		mut m_cpu := m.clone()
		mut v_cpu := v.clone()
		mut inj := AdamFaultInjector{
			at: fault_at
		}
		adam_step_f64_impl(grad, mut th, mut m, mut v, p, c.device_session, 0, mut inj) or {
			panic('fault_at=${fault_at} resident=${resident}: ${err}')
		}
		faulted := inj.n >= fault_at
		if !faulted {
			return false
		}
		adam_step_f64_cpu(grad, mut th_cpu, mut m_cpu, mut v_cpu, p)
		for i in 0 .. grad.len {
			assert math.abs(th[i] - th_cpu[i]) < 1e-12, 'theta[${i}] fault_at=${fault_at}'
			assert math.abs(m[i] - m_cpu[i]) < 1e-12, 'm[${i}] fault_at=${fault_at}'
			assert math.abs(v[i] - v_cpu[i]) < 1e-12, 'v[${i}] fault_at=${fault_at}'
		}
		assert !s.optimizer_slot_synced(0), 'gpu_sync must be reset after first-step failure (fault_at=${fault_at})'
		// Clean retry: the next step re-uploads host moments and matches CPU.
		mut clean := AdamFaultInjector{}
		adam_step_f64_impl(grad, mut th, mut m, mut v, p, c.device_session, 0, mut clean) or {
			panic(err)
		}
		adam_step_f64_cpu(grad, mut th_cpu, mut m_cpu, mut v_cpu, p)
		for i in 0 .. grad.len {
			assert math.abs(th[i] - th_cpu[i]) < 1e-6, 'retry theta[${i}] fault_at=${fault_at}'
		}
		return true
	}

	fn test_first_step_cuda_failure_leaves_consistent_state() ! {
		$if !cuda ? {
			return
		}
		if os.getenv('VTL_TEST_CUDA') != '1' {
			return
		}
		for resident in [true, false] {
			mut stage := 1
			for run_first_step_fault_case(resident, stage) {
				stage++
			}
			assert stage > 10, 'expected many injectable stages, got ${stage - 1}'
		}
	}
}
