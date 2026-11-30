module tests

import os

fn test_hdf5_boundary_is_documented_not_a_hollow_module() ! {
	root := os.join_path(os.dir(@FILE), '..')
	assert !os.exists(os.join_path(root, 'hdf5', 'policy.v')), 'top-level vtl.hdf5 policy module must not be reintroduced'

	adr_path := os.join_path(root, 'docs', 'adr', '0002-optional-hdf5-boundary.md')
	assert os.exists(adr_path), 'HDF5 boundary ADR must exist'
	adr := os.read_file(adr_path)!
	assert adr.contains('root-level'), 'ADR must record the actual backend dataset limit'
	assert adr.contains('compression'), 'ADR must record the actual backend filter limit'
}
