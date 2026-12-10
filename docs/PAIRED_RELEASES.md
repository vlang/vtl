# Paired VTL/VSL candidate releases

VTL and VSL candidate releases use the same `v<version>` tag. The
`Paired VTL/VSL release` workflow runs on VTL version tags, or can be dispatched
with an existing VTL candidate tag. It checks that the VTL tag, VTL manifest
version, versioned VSL dependency, and checked-out VSL manifest version all
agree, then runs VTL's scoped test suite against that VSL tag.
The validator and its tests are checked out from the workflow revision, separately
from the candidate source, so dispatch can validate tags created before these
tools existed. Legacy candidate manifests with `vsl@<version>` are accepted and
resolved to the matching `v<version>` VSL tag.

For a candidate pair, prepare and tag the VSL candidate first. Set VTL's
`version` and `vsl@...` dependency in `v.mod` to that exact version, then create
the matching VTL tag. The workflow never falls back to VSL main: a missing tag,
manifest mismatch, or test failure fails the gate. Use workflow dispatch to
re-run validation for an existing VTL tag.

Pull-request and main-branch development CI remains unchanged and continues to
test against VSL main; the paired gate is only for candidate tags or explicit
dispatch.

## Paired `v0.2.0-beta.6` (V `0.5.3` zero-copy storage views)

`v0.2.0-beta.6` restores zero-copy view sharing in `vtl.storage.CpuStorage.offset`
under V `0.5.3` implicit slice cloning (`vlang/v#33539`), fixing all offset-view
tensor operations (`slice`, `slice_hilo`, `concatenate`, `vmap`, `putmask`) and
pinning `vsl@v0.2.0-beta.6`.

## Paired `v0.2.0-beta.5` (V `0.5.3` alignment)

`v0.2.0-beta.5` upgrades both VTL and VSL to V `0.5.3` (`60dc762`), unlocking
ZIP64 and bounded `compress.szip` reading plus compressed `.npz` writing in
`vtl.npz`, optimizing `vtl.polyval` and `vsl.poly`, and adopting `math.fma` in
`vsl.poly.eval_fma`. Pinning `vsl@v0.2.0-beta.5` in `v.mod` ensures users get
matching V `0.5.3` VSL kernels out of the box.

## Paired `v0.2.0-beta.4` kernel alignment

`v0.2.0-beta.4` aligns VTL with the vectorized array kernels added in VSL
`59ffeb00` (`vsl.float.float64` / `vsl.float.float32`: `exp_unitary_to`,
`expm1_unitary_to`, `log_unitary_to`, `log1p_unitary_to`, `tanh_unitary_to`,
`sigmoid_unitary_to`) and the AVX2 contiguous reductions from `f82e0e78`
(`minmax_unitary`, `argmin_unitary`, `argmax_unitary`, `sum_unitary`).
Pinning `vsl@v0.2.0-beta.4` in `v.mod` ensures users installing the paired
candidate release get matching VSL kernels out of the box.
