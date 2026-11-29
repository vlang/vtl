module devices_test

import vtl.devices

fn test_parse_canonical_device_names() ! {
	for name in ['cpu', 'cuda', 'vulkan', 'opencl'] {
		parsed := devices.parse(name)!
		assert parsed.name() == name
		assert parsed.index == 0
	}
	assert devices.cpu().name() == 'cpu'
}

fn test_parse_explicit_indices() ! {
	cuda := devices.parse('cuda:2')!
	assert cuda.device == .cuda
	assert cuda.index == 2
	assert cuda.name() == 'cuda:2'
	assert cuda.is_accelerator()
}

fn test_cpu_rejects_index() ! {
	devices.parse('cpu:0') or {
		assert err.msg().contains('does not take a device index')
		return
	}
	assert false, 'indexed cpu should be rejected'
}

fn test_unknown_device_is_rejected() ! {
	devices.parse('tpu') or {
		assert err.msg().contains('unknown device')
		return
	}
	assert false, 'unknown device should be rejected'
}

fn test_bad_indices_are_rejected() ! {
	devices.parse('cuda:abc') or {
		assert err.msg().contains('invalid device index')
		return
	}
	assert false, 'non-numeric index should be rejected'
}

fn test_negative_index_is_rejected() ! {
	devices.parse('vulkan:-1') or {
		assert err.msg().contains('non-negative')
		return
	}
	assert false, 'negative index should be rejected'
}

fn test_empty_device_string_is_rejected() ! {
	devices.parse('') or {
		assert err.msg().contains('empty device string')
		return
	}
	assert false, 'empty string should be rejected'
}

fn test_capability_checks() ! {
	cpu := devices.cpu()
	assert cpu.compiled()
	cpu.ensure_available()!

	for candidate in devices.candidates() {
		if candidate.is_accelerator() && !candidate.compiled() {
			candidate.ensure_available() or {
				assert err.msg().contains('not available in this build')
				continue
			}
			assert false, '${candidate.name()} should be unavailable when not compiled'
		}
	}
}
