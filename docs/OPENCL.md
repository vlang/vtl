# OpenCL support matrix

This is the operation/dtype matrix for
[#750](https://github.com/vlang-science/vtl/issues/750). It makes the current boundary
explicit so callers never mistake a CPU fallback for device execution. The
runtime checks live in root `vtl` beside the VCL dispatch (`tensor_vcl_*.v`),
and use `vtl.DType` rather than raw dtype strings.

| Operation | f32 | f64 |
|-----------|-----|-----|
| `add_scalar` | supported | supported |
| `add`, `multiply` | CPU fallback | CPU fallback |
| `gemm`, `gemv` | CPU fallback | CPU fallback |
| `relu`, `sigmoid` | CPU fallback | CPU fallback |
| `linear_forward`, `linear_backward` | CPU fallback | CPU fallback |

```v
import vtl

if vtl.vcl_backend_available() {
	vtl.vcl_ensure_supported(.add_scalar, .float64)!
}
```

`vtl.vcl_capabilities()` returns every operation/DType pair with a status and
detail, `vtl.vcl_supported()` filters to on-device operations, and
`vtl.vcl_ensure_supported` raises an explicit error for unimplemented kernels,
unsupported dtypes, or a build without `-d vcl`.

Actual OpenCL kernels for the remaining operations, differential CPU/OpenCL
tests, neural-network smoke coverage, a runnable example, and optional CI are
tracked in #750. The default build has no OpenCL dependency.

Run the focused tests with:

```sh
v test tests/opencl_support_test.v
```
