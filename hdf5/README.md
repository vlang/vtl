# Optional HDF5 boundary

`vtl.hdf5` defines the stable policy layer for the optional HDF5 backend
tracked in [#779](https://github.com/vlang/vtl/issues/779). The default build
has no HDF5 dependency.

- `parse_path` validates absolute dataset paths such as `/group/values`,
  rejecting empty segments, `.`/`..`, and unsupported characters.
- `supported_dtypes()` and `ensure_supported` pin the accepted numeric dtype
  set; `ensure_filter_supported` accepts `none` and `gzip` only.
- `backend_available()` is a build-flag check and `require_backend()` turns a
  missing backend into an explicit error instead of a silent fallback.

```v
path := hdf5.parse_path('/group/values')!
hdf5.ensure_supported('f64')!
hdf5.require_backend()!
```

Actual dataset read/write, chunking beyond the declared filters, metadata
round-trips, independent fixtures, and CI for an HDF5-linked build are not yet
implemented and remain in #779. This module deliberately does not expose I/O
functions that cannot work in the default build.

Run the focused tests with:

```sh
v test tests/hdf5/policy_test.v
```
