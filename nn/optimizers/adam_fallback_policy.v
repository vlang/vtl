module optimizers

// adam_cpu_fallback_allowed reports whether a failed CUDA step may safely be
// retried on CPU. When optimizer moments are device-resident the CPU buffers
// are stale, so a CPU retry would silently apply the update to old state.
pub fn adam_cpu_fallback_allowed(resident bool, slot_synced bool) bool {
	return !(resident && slot_synced)
}
