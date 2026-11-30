module optimizers

import vtl.autograd_cuda

// sync_optimizer_state_f64 refreshes CPU moment and parameter buffers from a
// device-resident optimizer slot. Use this before checkpointing or any CPU
// access when `VTL_CUDA_OPTIMIZER_RESIDENT=1`.
pub fn sync_optimizer_state_f64(session voidptr, slot int, mut m []f64, mut v []f64,
	mut theta []f64) ! {
	if session == unsafe { nil } {
		return error('optimizers: no CUDA device session to synchronize')
	}
	mut s := unsafe { &autograd_cuda.DeviceSession(session) }
	s.sync_optimizer_slot_f64(slot, mut m, mut v, mut theta)!
}
