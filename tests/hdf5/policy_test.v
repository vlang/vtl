module hdf5_test

import vtl.hdf5

fn test_parse_valid_dataset_paths() ! {
	root := hdf5.parse_path('/values')!
	assert root.name() == 'values'
	assert root.depth() == 0
	assert root.raw == '/values'

	nested := hdf5.parse_path('/group/data/values')!
	assert nested.name() == 'values'
	assert nested.depth() == 2
}

fn test_parse_rejects_invalid_paths() ! {
	invalid := ['values', '', '/', '/values/', '/group//values', '/group/../values', '/bad.path']
	for path in invalid {
		hdf5.parse_path(path) or {
			continue
		}
		assert false, '${path} should be rejected'
	}
}

fn test_dtype_policy() ! {
	assert hdf5.supported_dtypes().len == 11
	for dtype in hdf5.supported_dtypes() {
		hdf5.ensure_supported(dtype)!
	}
	hdf5.ensure_supported('object') or {
		assert err.msg().contains('not supported')
		return
	}
	assert false, 'object dtype should be rejected'
}

fn test_filter_policy() ! {
	hdf5.ensure_filter_supported('none')!
	hdf5.ensure_filter_supported('gzip')!
	hdf5.ensure_filter_supported('lz4') or {
		assert err.msg().contains('filter lz4 is not supported')
		return
	}
	assert false, 'lz4 filter should be rejected'
}

fn test_optional_backend_is_explicit() ! {
	available := hdf5.backend_available()
	if available {
		hdf5.require_backend()!
		return
	}
	hdf5.require_backend() or {
		assert err.msg().contains('not compiled in')
		return
	}
	assert false, 'missing backend should be reported explicitly'
}
