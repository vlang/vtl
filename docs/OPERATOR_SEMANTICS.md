# Tensor operator semantics audit

This note records audited contracts for a first set of shape operators and is
tracked by [#731](https://github.com/vlang-science/vtl/issues/731). It documents
observed VTL behavior, not a claim of full PyTorch parity.

| Operation | Shape / values | Strides / aliasing | Errors & edge cases |
|---|---|---|---|
| `reshape` | preserves logical values in row-major order | may share storage when layout permits | rejects element-count mismatch; zero-sized dimensions allowed |
| `transpose` | permutes axes; shape is reordered | permutes strides and shares source storage | rejects repeated/out-of-range axes |
| `unsqueeze` | inserts one size-1 axis | new stride inserted | negative axes accepted |
| `squeeze` | removes size-1 axes; negative axis removes all of them | retained strides are source strides | a positive out-of-range axis is clamped to the last axis (differs from PyTorch); collapsing every axis yields shape `[1]` |
| `add` / `subtract` / `multiply` / `divide` | elementwise with NumPy broadcasting | returns a new tensor | incompatible shapes return an error; the `+`, `-`, `*`, `/` operators panic on the same error |
| `add_scalar` and siblings | elementwise scalar application | returns a new tensor; the source is unchanged | f64 division by zero follows IEEE (`±inf`, NaN for `0/0`) |

## Verified cases

`tests/core/operator_semantics_test.v` covers:

- reshape equivalence and invalid element counts
- transpose values, permuted strides, storage aliasing, and invalid permutations
- unsqueeze/squeeze round trips and negative axes
- empty-dimension reshapes
- the documented `squeeze` axis-clamping difference
- binary-operation broadcasting (`[2,3]` with `[3]`, `[2,1]` with `[1,3]`) and
  incompatible-shape errors
- scalar-operation values, source immutability, and IEEE division-by-zero results

## Not covered yet

Runtime dtype promotion, device dispatch, in-place mutation contracts beyond
the cases above, gradient rules, and the rest of the operator surface remain
open in #731.
