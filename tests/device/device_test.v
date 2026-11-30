module device_test

import vtl

fn test_parse_canonical_device_names() ! {
	for name in ['cpu', 'cuda', 'vulkan', 'opencl'] {
		parsed := vtl.parse_device(name)!
		assert parsed.name() == name
		assert parsed.ordinal() == 0
		assert !parsed.has_explicit_ordinal()
	}
	assert vtl.cpu_device().name() == 'cpu'
}

fn test_parse_explicit_ordinals() ! {
	cuda := vtl.parse_device('cuda:2')!
	assert cuda.family() == .cuda
	assert cuda.ordinal() == 2
	assert cuda.name() == 'cuda:2'
	assert cuda.has_explicit_ordinal()
	assert cuda.is_accelerator()
}

fn test_cpu_rejects_ordinal() ! {
	vtl.parse_device('cpu:0') or {
		assert err.msg().contains('does not take a device index')
		return
	}
	assert false, 'indexed cpu should be rejected'
}

fn test_unknown_device_is_rejected() ! {
	vtl.parse_device('tpu') or {
		assert err.msg().contains('unknown device')
		return
	}
	assert false, 'unknown device should be rejected'
}

fn test_non_numeric_ordinal_is_rejected() ! {
	vtl.parse_device('cuda:abc') or {
		assert err.msg().contains('invalid device index')
		return
	}
	assert false, 'non-numeric index should be rejected'
}

fn test_negative_ordinal_is_rejected() ! {
	vtl.parse_device('vulkan:-1') or {
		assert err.msg().contains('non-negative')
		return
	}
	assert false, 'negative index should be rejected'
}

fn test_empty_device_string_is_rejected() ! {
	vtl.parse_device('') or {
		assert err.msg().contains('empty device string')
		return
	}
	assert false, 'empty string should be rejected'
}

fn test_opencl_capability_uses_vcl_build_flag() ! {
	assert vtl.compiled_with(.opencl, ['vcl'])
	assert !vtl.compiled_with(.opencl, ['opencl'])
	assert !vtl.compiled_with(.cuda, ['vcl'])
	assert vtl.compiled_with(.cpu, [])
}

fn test_capability_checks() ! {
	cpu := vtl.cpu_device()
	assert cpu.compiled()
	cpu.ensure_available()!

	for candidate in vtl.device_candidates() {
		if candidate.is_accelerator() && !candidate.compiled() {
			candidate.ensure_available() or {
				assert err.msg().contains('not available in this build')
				continue
			}
			assert false, '${candidate.name()} should be unavailable when not compiled'
		}
	}
}

fn test_runtime_ordinal_validation() ! {
	in_range := vtl.parse_device('cuda:1')!
	in_range.ensure_ordinal(2)!

	out_of_range := vtl.parse_device('cuda:99')!
	out_of_range.ensure_ordinal(2) or {
		assert err.msg().contains('out of range')
		return
	}
	assert false, 'ordinal beyond the available device count must be rejected'
}
