module hdf5

// DatasetPath is a validated hierarchical HDF5 dataset path. Paths are
// absolute and use `/` between group names, matching the common HDF5 convention.
pub struct DatasetPath {
pub:
	raw    string
	groups []string
	name   string
}

// parse_path validates a dataset path. A valid path starts with `/`, has no
// empty segments or trailing slash, and uses only letters, digits, `_`, `-`,
// and `/` in each segment.
pub fn parse_path(text string) !DatasetPath {
	if text.len == 0 || text[0] != u8(`/`) {
		return error('hdf5: dataset path must start with /')
	}
	if text.len == 1 || text[text.len - 1] == u8(`/`) {
		return error('hdf5: dataset path must name a dataset')
	}
	segments := text[1..].split('/')
	for segment in segments {
		if segment.len == 0 {
			return error('hdf5: dataset path has an empty group name')
		}
		for character in segment.bytes() {
			if !((character >= `a` && character <= `z`) || (character >= `A` && character <= `Z`)
				|| (character >= `0` && character <= `9`) || character == u8(`_`) || character == u8(`-`)) {
				return error('hdf5: invalid character in dataset path segment ${segment}')
			}
		}
	}
	return DatasetPath{
		raw:    text
		groups: segments[..segments.len - 1].clone()
		name:   segments.last()
	}
}

// name returns the final dataset component.
pub fn (p &DatasetPath) name() string {
	return p.name
}

// depth reports the number of group levels above the dataset.
pub fn (p &DatasetPath) depth() int {
	return p.groups.len
}

// supported_dtypes lists the V element types the HDF5 adapter will accept.
pub fn supported_dtypes() []string {
	return ['bool', 'i8', 'i16', 'i32', 'i64', 'u8', 'u16', 'u32', 'u64', 'f32', 'f64']
}

// ensure_supported rejects dtypes and filters that have no defined V
// representation instead of coercing them or failing deep inside a backend.
pub fn ensure_supported(dtype string) ! {
	if dtype !in supported_dtypes() {
		return error('hdf5: dtype ${dtype} is not supported; supported: ${supported_dtypes().join(', ')}')
	}
}

// ensure_filter_supported accepts only uncompressed and gzip/chunked layouts.
pub fn ensure_filter_supported(filter string) ! {
	if filter in ['none', 'gzip'] {
		return
	}
	return error('hdf5: filter ${filter} is not supported; use none or gzip')
}

// backend_available reports whether this build includes the optional HDF5
// backend. The default build has no HDF5 dependency.
pub fn backend_available() bool {
	$if hdf5 ? {
		return true
	} $else {
		return false
	}
}

// require_backend converts a missing optional backend into an explicit error.
pub fn require_backend() ! {
	if !backend_available() {
		return error('hdf5: backend is not compiled in; build with -d hdf5 and link libhdf5')
	}
}
