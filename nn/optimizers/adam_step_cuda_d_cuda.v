module optimizers

import vsl.cuda
import vsl.cuda.compute
import vtl.autograd_cuda

// adam_step_cpu_or_error falls back to the CPU step only while the CPU buffers
// are the authoritative copy. Once m/v are device-resident, a CUDA failure
// must be surfaced: a CPU step would read stale moments and silently corrupt
// optimizer state.
fn adam_step_cpu_or_error(grad []f64, mut theta []f64, mut m []f64, mut v []f64,
	p AdamStepParams, diverged bool) ! {
	if diverged {
		return error('adam_step_f64: CUDA step failed with device-resident optimizer state; sync before retrying')
	}
	adam_step_f64_cpu(grad, mut theta, mut m, mut v, p)
}

// adamFaultInjector is a test-only seam: hit() fails on the `at`-th call so
// tests can simulate a CUDA failure at any point of a device step. With
// at == 0 it never fails.
@[heap]
struct AdamFaultInjector {
mut:
	at int
	n  int
}

fn (mut f AdamFaultInjector) hit() ! {
	f.n++
	if f.at > 0 && f.n == f.at {
		return error('adam_step_f64: injected CUDA fault at stage ${f.n}')
	}
}

// adam_step_f64 with DeviceSession persistent m/v/theta on GPU (#106).
pub fn adam_step_f64(grad []f64, mut theta []f64, mut m []f64, mut v []f64, p AdamStepParams,
	session voidptr, slot int) ! {
	mut f := AdamFaultInjector{}
	adam_step_f64_impl(grad, mut theta, mut m, mut v, p, session, slot, mut f)!
}

fn adam_step_f64_impl(grad []f64, mut theta []f64, mut m []f64, mut v []f64, p AdamStepParams,
	session voidptr, slot int, mut fault AdamFaultInjector) ! {
	if session == unsafe { nil } {
		adam_step_f64_cpu(grad, mut theta, mut m, mut v, p)
		return
	}
	mut s := unsafe { &autograd_cuda.DeviceSession(session) }
	if !autograd_cuda.cuda_optimizer_enabled() || !s.enabled {
		adam_step_f64_cpu(grad, mut theta, mut m, mut v, p)
		return
	}
	resident := autograd_cuda.cuda_optimizer_resident()
	// Eligibility is decided from the state at step entry. Device work below
	// only commits to the host buffers once every CUDA call has succeeded, so
	// the host m/v/theta stay untouched by a failed step.
	diverged := !adam_cpu_fallback_allowed(resident, s.optimizer_slot_synced(slot))
	dev := cuda.get_default_device() or {
		adam_step_cpu_or_error(grad, mut theta, mut m, mut v, p, diverged) or { return err }
		return
	}
	mut sl := s.ensure_opt_slot(slot, grad.len) or {
		adam_step_cpu_or_error(grad, mut theta, mut m, mut v, p, diverged) or { return err }
		return
	}
	adam_step_device(dev, mut sl, grad, mut theta, mut m, mut v, p, resident, mut fault) or {
		if diverged {
			return error('adam_step_f64: CUDA step failed with device-resident optimizer state; sync before retrying (${err.msg()})')
		}
		// The device moments may be partially updated (for example a failure
		// after d_m/d_v were uploaded on the first step). The host buffers are
		// authoritative here, so drop the device copy and let the next step
		// re-upload from them.
		sl.gpu_sync = false
		adam_step_f64_cpu(grad, mut theta, mut m, mut v, p)
		return
	}
}

// adam_step_device runs one Adam update on the device. On error the host
// m/v/theta are unchanged; the caller decides whether to fall back to CPU.
fn adam_step_device(dev &cuda.CudaDevice, mut sl autograd_cuda.DeviceOptimizerSlot, grad []f64, mut theta []f64, mut m []f64, mut v []f64, p AdamStepParams, resident bool, mut fault AdamFaultInjector) ! {
	n := grad.len
	if !sl.gpu_sync {
		fault.hit()!
		sl.d_m.upload(m)!
		fault.hit()!
		sl.d_v.upload(v)!
		sl.gpu_sync = true
	}
	// The parameter tensor stays authoritative on the CPU: LinearLayer reads
	// `v.value`, so keep d_theta mirroring it at every step boundary.
	fault.hit()!
	sl.d_theta.upload(theta)!
	fault.hit()!
	sl.d_g.upload(grad)!
	// m = beta1*m + (1-beta1)*g
	fault.hit()!
	compute.gpu_buf_f64_dscal(dev, mut sl.d_m, n, p.beta1)!
	fault.hit()!
	compute.gpu_buf_f64_axpy(dev, 1.0 - p.beta1, &sl.d_g, mut sl.d_m, n)!
	// v = beta2*v + (1-beta2)*g^2
	fault.hit()!
	compute.gpu_buf_f64_mul_vec(dev, &sl.d_g, &sl.d_g, mut sl.d_work, n)!
	fault.hit()!
	compute.gpu_buf_f64_dscal(dev, mut sl.d_v, n, p.beta2)!
	fault.hit()!
	compute.gpu_buf_f64_axpy(dev, 1.0 - p.beta2, &sl.d_work, mut sl.d_v, n)!
	// theta -= lr * m / (sqrt(v) + eps) — d_work = sqrt(v)+eps, then m/d_work, axpy to theta
	fault.hit()!
	compute.gpu_buf_f64_copy(mut sl.d_work, &sl.d_v, n)!
	fault.hit()!
	compute.gpu_buf_f64_sqrt_inplace(mut sl.d_work, n)!
	fault.hit()!
	compute.gpu_buf_f64_add_scalar_inplace(mut sl.d_work, n, p.epsilon)!
	// inv_denom on host (small sync), upload to d_work, m/denom -> d_work, theta -= lr * d_work
	mut inv_host := []f64{len: n}
	fault.hit()!
	sl.d_work.download(mut inv_host)!
	for i in 0 .. n {
		inv_host[i] = 1.0 / inv_host[i]
	}
	fault.hit()!
	sl.d_work.upload(inv_host)!
	fault.hit()!
	compute.gpu_buf_f64_mul_vec(dev, &sl.d_m, &sl.d_work, mut sl.d_work, n)!
	neg_lr := -p.lr_t
	fault.hit()!
	compute.gpu_buf_f64_dscal(dev, mut sl.d_work, n, neg_lr)!
	fault.hit()!
	compute.gpu_buf_f64_axpy(dev, 1.0, &sl.d_work, mut sl.d_theta, n)!
	// Resident mode keeps m/v on the device between steps. Theta is mirrored
	// back to the CPU tensor every step because LinearLayer reads `v.value`.
	// Downloads land in scratch buffers and are committed together so a late
	// failure cannot leave the host half-updated.
	mut new_theta := []f64{len: n}
	fault.hit()!
	sl.d_theta.download(mut new_theta)!
	if resident {
		for i in 0 .. n {
			theta[i] = new_theta[i]
		}
		return
	}
	mut new_m := []f64{len: n}
	mut new_v := []f64{len: n}
	fault.hit()!
	sl.d_m.download(mut new_m)!
	fault.hit()!
	sl.d_v.download(mut new_v)!
	for i in 0 .. n {
		theta[i] = new_theta[i]
		m[i] = new_m[i]
		v[i] = new_v[i]
	}
}
