# Maintainers & Maintenance Model

This document defines ownership, triage and review SLAs, release cadence, and CI cost model for
`vlang-science/vtl` (`ADR-005`).

## Ownership & Governance

- **Organization:** [Vlang Science](https://github.com/vlang-science)
- **Primary Module:** `vtl` (N-dimensional tensors, autograd, neural networks, ML I/O)
- **Maintainer Team:** `@vlang-science/maintainers` (lead: `@ulises-jeremias`)

## Triage & Review SLA

| Activity | Target SLA | Notes |
|---|---|---|
| Security / parser reports | 72 hours initial ack | Private advisory (`SECURITY.md`) |
| Bug reports & regressions | 5 business days | Must include minimal V reproduction |
| Pull request first review | 7 business days | Link an issue (`Closes`/`Refs #n`) |
| `vtl`/`vsl` lockstep tags | Coordinated `v<version>` | Checked by `check_paired_release.py` |

## Release Cadence

- **Versioning:** Semantic Versioning (`v0.2.0-beta.6`, ...) published in lockstep with
  [`vlang-science/vsl`](https://github.com/vlang-science/vsl) (`docs/PAIRED_RELEASES.md`).
- **Dependencies:** `vtl` pins `vsl@v0.2.0-beta.6` in `v.mod`.
- **CI Runners:** GitHub-hosted `ubuntu-24.04` / `ubuntu-22.04` / `macos-15` / `windows-latest`
  runners executing scoped `bin/test` (full ML tree via opt-in `full-ml` workflow).
