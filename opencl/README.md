# OpenCL support matrix

`vtl.opencl` is the documented operation/dtype matrix for
[#750](https://github.com/vlang/vtl/issues/750). It makes the current boundary
explicit so callers never mistake a CPU fallback for device execution.

| Operation | f32 | f64 |
|-----------|-----|-----|
| `add_scalar` | supported | supported |
| `add`, `multiply` | CPU fallback | CPU fallback |
| `gemm`, `gemv` | CPU fallback | CPU fallback |
| `relu`, `sigmoid` | CPU fallback | CPU fallback |
| `linear_forward`, `linear_backward` | CPU fallback | CPU fallback |

```v
if opencl.backend_available() {
	opencl.ensure_supported(.add_scalar, 'f64')!
}
```

`capabilities()` returns every operation/dtype pair with a status and detail,
`supported()` filters to on-device operations, and `ensure_supported` raises an
explicit error for unimplemented kernels, unsupported dtypes, or a build
without `-d vcl`.

Actual OpenCL kernels for the remaining operations, differential CPU/OpenCL
tests, neural-network smoke coverage, a runnable example, and optional CI are
tracked in #750. The default build has no OpenCL dependency.

Run the focused tests with:

```sh
v test tests/opencl/support_test.v
```
