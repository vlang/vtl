# Sparse tensors

`vtl.sparse` is an incremental sparse-tensor implementation for
[#746](https://github.com/vlang-science/vtl/issues/746). The first slice covers
two-dimensional coordinate (COO) tensors on CPU.

## Current API

- `sparse.from_coo[T](shape, rows, cols, values)` validates a 2-D shape and
  every coordinate, then copies the arrays into a `CooTensor[T]`.
- `sparse.from_dense[T](dense)` extracts non-zero coordinates from a 2-D dense
  tensor.
- `sparse.csr_from_dense[T](dense)` and `sparse.from_coo_arrays[T](shape, rows, cols, values)`
  build a validated `CsrTensor[T]` (`row_ptr`, `col_idx`, `values`).
- `CooTensor.nnz()` reports the stored coordinate count.
- `CooTensor.to_dense()` expands to a dense row-major tensor; values at the
  same coordinate are summed in insertion order.
- `CooTensor.coalesce()` sorts coordinates by row/column and sums duplicates.
- `CsrTensor.to_dense()`, `CsrTensor.to_coo()`, and `CooTensor.to_csr()`
  convert between formats; `CsrTensor.transpose()` returns the CSR transpose.
- `CsrTensor.sum()`, `CsrTensor.sum_axis(axis)`, and `CsrTensor.scale(factor)`
  reduce or scale stored values; `sum_axis(0)` returns column sums and
  `sum_axis(1)` row sums as dense tensors.
- `sparse.csr_add(a, b)` adds equal-shape CSR matrices and `sparse.csr_mul(a, b)`
  multiplies them elementwise.
- `CsrTensor.matmul_dense(dense)` returns a dense sparse-times-dense product and
  `CsrTensor.matmul_csr(other)` returns a CSR sparse-times-sparse product.

Explicit zeros are allowed and are retained by `coalesce`, so `nnz()` counts
stored entries rather than mathematical non-zeros. Empty and zero-sized
dimensions are supported. Duplicate coordinates are legal and are defined to
sum in insertion order.

Run the focused tests with:

```sh
v test tests/sparse/coo_test.v tests/sparse/csr_test.v
v test sparse/csr_ops_test.v
```

## Not yet supported

N-dimensional sparse tensors, sparse autograd participation, GPU kernels, and
SciPy/PyTorch reference fixtures are tracked in
[#746](https://github.com/vlang-science/vtl/issues/746). Unsupported operations
must not be assumed to work through an implicit dense conversion.
