module optimizers

// sync_optimizer_state_f64 is unavailable without the CUDA build flag.
pub fn sync_optimizer_state_f64(session voidptr, slot int, mut m []f64, mut v []f64,
	mut theta []f64) ! {
	_ = session
	_ = slot
	_ = m
	_ = v
	_ = theta
	return error('optimizers: optimizer checkpoint sync requires -d cuda')
}
