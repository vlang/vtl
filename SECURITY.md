# Security Policy

## Supported Versions

Security fixes are prepared for the latest beta/release tag and the `main` branch of
`vlang-science/vtl`. Users should upgrade to the latest release to receive fixes.

## Scope

`vtl` is a tensor, autograd, and neural-network library (`vlang-science/vtl`). Security-sensitive
areas include:

- Checkpoint, GGUF, Safetensors, and `.npy`/`.npz` archive parsers (`nn/models`, `nn/inference`,
  `storage`, `npy`, `npz`) against path traversal (`..`, absolute paths), malformed headers,
  and integer-overflow allocations.
- Checked `i64` shape/stride/byte-count validation before buffer allocation.

## Reporting a Vulnerability

Please report suspected vulnerabilities privately via GitHub Private Vulnerability Reporting on
the [VTL Security page](https://github.com/vlang-science/vtl/security/advisories/new). Do not
disclose vulnerabilities in public issues, discussions, or pull requests.

Include the affected version or commit, minimal reproduction steps, potential impact, and any
known mitigations. Maintainers acknowledge private reports within 72 hours and coordinate fixes
and regression tests before public disclosure.
