# ADR-0002: Keep the optional HDF5 boundary in documentation

**Status:** Proposed

## Context

VTL has no HDF5 dependency in default builds. Issue
[#779](https://github.com/vlang-science/vtl/issues/779) tracks optional HDF5
interoperability. A proposal added a top-level `vtl.hdf5` module containing only
dataset-path and dtype/filter validators plus a build-flag check, with no
`Tensor[T]` read/write. Such a module cannot perform I/O in a default build and
would be a hollow namespace in the public API.

The intended backend is VSL's `vsl.inout.h5`. Its
[README](https://github.com/vlang-science/vsl/blob/master/inout/h5/README.md)
lists datasets of vectors, 2-D and 3-D arrays, and arbitrary attributes as
supported. It explicitly lists writing to
groups other than `/`, compression, compound types, string arrays, and
parallel/distributed datasets as unsupported or planned. Any VTL boundary must
not promise nested groups or compressed chunks that the backend cannot deliver.

## Options Considered

### Option A: Keep a top-level `vtl.hdf5` policy module

**Pros:**
- Validators are importable by name from consumers.

**Cons:**
- The module exposes no `Tensor[T]` I/O, so it is a hollow public namespace.
- It creates a second source of truth for backend capability that can drift
  from `vsl.inout.h5`.

### Option B: Record the boundary as an ADR under `docs/adr/`

**Pros:**
- Preserves the full policy specification without adding an empty module.
- Puts the backend limits next to the decision, where they can be revised when
  VSL gains support for nested groups or compression.
- Matches the precedent in
  [ADR-0001](0001-structured-array-boundary.md) for boundaries that are not yet
  implemented.

**Cons:**
- No importable validation helpers until the feature is implemented.

### Option C: Implement real optional `Tensor[T]` HDF5 I/O

**Pros:**
- Gives consumers working read/write behind an explicit `-d hdf5` build.

**Cons:**
- Much larger change: a `_d_hdf5.v` / `_notd_hdf5.v` file pair, dtype mapping,
  metadata round-trips, fixtures, and a linked CI job.
- Would still have to restrict paths and filters to what `vsl.inout.h5`
  supports today.

## Decision

Propose Option B. Do not ship a top-level `vtl.hdf5` module. Record the boundary
here and remove that module and its focused tests. The preserved policy is:

- **Dataset paths:** absolute names rooted at `/`, e.g. `/values`. Empty
  segments, trailing `/`, `.`/`..` components and unsupported characters are
  rejected. Only **root-level** datasets are in scope: nested groups stay
  unsupported until the backend can write to groups other than `/`.
- **Element types:** the numeric V types `bool`, `i8`, `i16`, `i32`, `i64`,
  `u8`, `u16`, `u32`, `u64`, `f32`, `f64`. Object and structured values are
  rejected rather than coerced.
- **Filters:** only uncompressed (`none`) layouts. `gzip` and other compression
  filters are out of scope because `vsl.inout.h5` does not support compression.
- **Backend availability:** a build-flag check decides whether the optional
  backend exists; a missing backend is an explicit error, never a silent CPU
  or file-format fallback.

Actual dataset read/write, chunking, metadata round-trips, independent
fixtures, and CI for an HDF5-linked build remain in #779. If runtime capability
checks are added later, they belong beside the real I/O implementation behind
an explicit `-d hdf5` build rather than in a root-level policy module.

## Consequences

- No hollow `vtl.hdf5` namespace is added to the public API.
- The documented boundary matches what `vsl.inout.h5` can actually do today;
  nested-path and gzip support must be added to the ADR only when the backend
  gains them.
- Consumers still need a separate implementation to read or write HDF5 files.
- Maintainer review is required before this proposal is treated as accepted.

## References

- [Issue #779](https://github.com/vlang-science/vtl/issues/779)
- [NumPy parity tracker](../NUMPY_PARITY.md)
- [ADR-0001: structured-array boundary](0001-structured-array-boundary.md)
- [`vsl/inout/h5/README.md`](https://github.com/vlang-science/vsl/blob/master/inout/h5/README.md):
  supported and unsupported backend features
