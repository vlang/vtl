# Changelog

All notable changes to `vlang-science/vtl` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Organization standards parity: `SECURITY.md`, `MAINTAINERS.md`, `CHANGELOG.md`,
  `CITATION.cff`, `CODE_OF_CONDUCT.md`, consolidated `benchmarks/RESULTS.md`, `Makefile`,
  `--skip-examples` / `--examples-only` in `bin/test`, SHA-pinned secondary workflows,
  `graph` registration in `danger-core.mjs`, linter configs, Dependabot, zizmor, and MegaLinter.
- GGUF v2/v3 metadata reader and `Q4_0`/`Q8_0` KV-cache inference bridge (`nn/inference`),
  retained-graph backward pass (`autograd`), and complex LU/Cholesky factorizations (`la`).

## [0.2.0-beta.6] - 2026-12-10

### Added
- Lockstep beta release paired with `vsl@v0.2.0-beta.6` and V `0.5.3` (`60dc762`).
- Beta-stable `Tensor[T]`, reverse-mode `autograd`, `nn` layers/models/losses/optimizers,
  Safetensors I/O, optional CUDA/Vulkan paths, and matched `vs_numpy` benchmark matrix.
