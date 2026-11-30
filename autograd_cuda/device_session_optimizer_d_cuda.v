module autograd_cuda

import vsl.cuda
import vsl.cuda.compute

// DeviceOptimizerSlot holds persistent GPU buffers for one parameter tensor (Adam #106).
pub struct DeviceOptimizerSlot {
pub mut:
	d_m      compute.GpuBufF64
	d_v      compute.GpuBufF64
	d_g      compute.GpuBufF64
	d_work   compute.GpuBufF64
	d_theta  compute.GpuBufF64
	n        int
	gpu_sync bool // m,v resident on GPU; theta is mirrored to CPU every step
}

struct DeviceOptimizerState {
mut:
	slots []DeviceOptimizerSlot
}

fn (mut s DeviceSession) opt_state_mut() &DeviceOptimizerState {
	if s.optimizer_state == unsafe { nil } {
		s.optimizer_state = voidptr(&DeviceOptimizerState{})
	}
	return unsafe { &DeviceOptimizerState(s.optimizer_state) }
}

// ensure_opt_slot exposes this operation as part of the public API.
pub fn (mut s DeviceSession) ensure_opt_slot(slot int, n int) !&DeviceOptimizerSlot {
	mut st := s.opt_state_mut()
	for st.slots.len <= slot {
		st.slots << DeviceOptimizerSlot{}
	}
	mut sl := &st.slots[slot]
	sl.n = n
	sl.d_m.ensure(n)!
	sl.d_v.ensure(n)!
	sl.d_g.ensure(n)!
	sl.d_work.ensure(n)!
	sl.d_theta.ensure(n)!
	return sl
}

// reset_optimizer_state exposes this operation as part of the public API.
pub fn (mut s DeviceSession) reset_optimizer_state() {
	if s.optimizer_state != unsafe { nil } {
		mut st := unsafe { &DeviceOptimizerState(s.optimizer_state) }
		for mut sl in st.slots {
			sl.d_m.release()
			sl.d_v.release()
			sl.d_g.release()
			sl.d_work.release()
			sl.d_theta.release()
		}
		s.optimizer_state = unsafe { nil }
	}
}

// optimizer_slot_synced reports whether a slot already holds initialized
// device state. It never allocates optimizer state as a side effect.
pub fn (s &DeviceSession) optimizer_slot_synced(slot int) bool {
	if !s.enabled || s.optimizer_state == unsafe { nil } || slot < 0 {
		return false
	}
	st := unsafe { &DeviceOptimizerState(s.optimizer_state) }
	if slot >= st.slots.len {
		return false
	}
	return st.slots[slot].gpu_sync && st.slots[slot].n > 0
}

// sync_optimizer_slot_f64 downloads a resident slot's moment and parameter
// buffers for checkpointing or CPU access. It is the explicit synchronization
// point that resident-mode training uses instead of a per-step moment download.
pub fn (mut s DeviceSession) sync_optimizer_slot_f64(slot int, mut m []f64, mut v []f64,
	mut theta []f64) ! {
	if !s.enabled {
		return error('device session: CUDA is not enabled for optimizer sync')
	}
	if s.optimizer_state == unsafe { nil } {
		return error('device session: optimizer slot ${slot} is not registered')
	}
	st := unsafe { &DeviceOptimizerState(s.optimizer_state) }
	if slot < 0 || slot >= st.slots.len {
		return error('device session: optimizer slot ${slot} is not registered')
	}
	mut sl := &st.slots[slot]
	if sl.n <= 0 {
		return error('device session: optimizer slot ${slot} has no buffers')
	}
	if !sl.gpu_sync {
		return error('device session: optimizer slot ${slot} has not been initialized on the device')
	}
	if m.len != sl.n || v.len != sl.n || theta.len != sl.n {
		return error('device session: expected buffers of length ${sl.n} for optimizer slot ${slot}')
	}
	sl.d_m.download(mut m)!
	sl.d_v.download(mut v)!
	sl.d_theta.download(mut theta)!
}
