# Contributing to VTL

Thank you for contributing to `vlang-science/vtl`! Please read this guide carefully before writing
code or opening a pull request.

---

## Step 0 — Issue First (Mandatory Policy)

**Every new feature, refactor, API addition, or module change must be discussed in a GitHub
issue BEFORE opening a PR.**

1. Check [`ROADMAP.md`](ROADMAP.md) and [GitHub Project #1 (Vlang ML
   Roadmap)](https://github.com/orgs/vlang-science/projects/1) for an existing scoped issue you can
   claim.
2. If no issue exists yet, open one first using
   [`.github/ISSUE_TEMPLATE/feature-request.yml`](.github/ISSUE_TEMPLATE/feature-request.yml)
   (or `bug-report.yml` / `documentation.yml`) so maintainers can align on scope, API shape, and
   target module placement.
3. **Danger.js Enforcement:** the PR description must contain a closing or reference keyword
   followed by an issue, for example `Closes #123`, `Fixes #123`, `Resolves #123`, `Refs #123`,
   `Part of #123`, `owner/repo#123`, or a full issue URL. A bare `#123` (or a PR number in the
   title) does not count, and neither does text inside HTML comments. PRs without a linked issue
   fail the Danger check automatically.

---

## Step 1 — Module Placement & Architecture

Before creating any file, review [`AGENTS.md`](AGENTS.md) and
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md):

- **Do not create new top-level directories or submodules** unless explicitly approved in the
  linked GitHub issue. Danger.js warns on any PR introducing a new top-level directory or
  `*/v.mod`.
- **Place code in canonical modules:**
  - Tensor creation, core ops, dtype/device options -> root `vtl` (`creation.v`, etc.)
  - Backing buffers & accelerator storage -> `storage/`
  - `.npy` / `.npz` dtype & archive logic -> `npy/` / `npz/`
  - Heterogeneous/record tables -> external companion package
    ([ADR-0001](docs/adr/0001-structured-array-boundary.md)), not `Tensor[T]`
  - NN layers, models, losses, optimizers, gates -> `nn/{layers,models,loss,optimizers,gates}/`
  - Internal cuDNN/backend helpers -> `nn/internal/` or `autograd_cuda/`

---

## Step 2 — Modern Fork & Branch Workflow (`git` + `gh`)

VTL uses `main` as its default branch and standard `git` + GitHub CLI (`gh`) workflows.

1. Fork `https://github.com/vlang-science/vtl` (so your fork lives at
   `https://github.com/YOUR_GITHUB_USERNAME/vtl`) and clone it:

```bash
gh repo fork vlang-science/vtl --clone
cd vtl
git remote -v   # origin -> your fork, upstream -> https://github.com/vlang-science/vtl.git
```

If you cloned `vlang-science/vtl` directly instead, add your fork as a remote:

```bash
git clone https://github.com/vlang-science/vtl.git vtl
cd vtl
git remote rename origin upstream
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/vtl.git
```

2. Create a topic branch from an up-to-date `upstream/main`:

```bash
git fetch upstream
git checkout -b feat/123-short-description upstream/main
```

3. Commit logical changes with area-prefixed imperative subjects (`nn:`, `autograd:`, `la:`,
   `docs:`, `tests:`, `ci:`, `bench:`):

```bash
git commit -m "nn: validate Conv2D stride before allocation (#123)"
```

4. Rebase cleanly on `upstream/main` before pushing, then push to your fork and open a PR
   referencing the issue:

```bash
git pull --rebase upstream main
git push -u origin HEAD
gh pr create --repo vlang-science/vtl --title "nn: validate Conv2D stride (#123)" --body "Closes #123"
```

---

## Step 3 — Coding, Compiler, Doc & Test Standards

### Formatting & Public Documentation
- Format all V files before committing (`v fmt -w .`).
- Every `pub fn`, `pub struct`, `pub interface`, `pub enum`, `pub type`, and `pub const` outside
  tests/examples/benchmarks/bindings **MUST** have an immediate `//` doc comment on the line
  directly above it (skipping `@[...]` attributes).
- Verify zero missing docs locally:

```bash
python3 tools/audit_public_docs.py --summary
# Must print: missing_public_docs=0
```

### Compiler & Backend Contracts
- **`voidptr` Generic-Interface Rule:** Keep graph and layer dispatch (`autograd.BackwardFn` in
  `autograd/gate.v`, `nn.types.Layer[T]` callbacks in `nn/types/layer.v`) on `voidptr` at
  storage/dispatch edges to prevent V generic specialization drift between `f32` and `f64`.
- **Non-Generic CUDA C-Call Boundary:** In `nn/internal/cudnn_norm_pool_d_cuda.v`, use direct C
  runtime calls (`C.cudaMalloc`, `C.cudaMemcpy`, `C.cudaFree`) and `cudnn_tensor_format_nchw =
  0` (`docs/VSL_VTL_CUDA.md`).
- **Paired `_d_*` / `_notd_*` Stubs:** Every `_d_<flag>.v` file (`cuda`, `vulkan`, `vcl`,
  `vsl_lapack_lapacke`) called from shared code must have a matching `_notd_<flag>.v` stub with
  identical signatures so default CPU builds always compile.
- **Safety:** Validate shapes, dtypes, `i64` allocation byte counts, and confine
  archive/checkpoint paths against traversal (`..`, absolute paths).

### Test-Writing Conventions (Avoid the `or { return }` Trap)
- Tests live next to modules (`*_test.v`) or under `tests/` and `autograd_tests/`.
- Use tolerance-based checks for floating-point assertions (`math.abs(a - b) < 1e-6`).
- **Never put multiple `or { return }` blocks inside a single `fn test_*` function.** The first
  early `return` silently skips every assertion after it:

```v ignore
// BAD: the second assertion becomes dead code if the first returns early
fn test_bad_multiple_or_return() {
	_ = parse_shape([]) or { return }
	_ = parse_shape([-1]) or { return } // unreachable when the call above errors!
}

// GOOD: one failure mode per test function, or explicit error assertions
fn test_parse_shape_rejects_empty() {
	if _ := parse_shape([]) {
		assert false, 'expected error for empty shape'
	}
}

fn test_parse_shape_rejects_negative() {
	if _ := parse_shape([-1]) {
		assert false, 'expected error for negative dimension'
	}
}
```

---

## Step 4 — Local Verification Checklist Before Opening a PR

Full `v test vtl` can spike **10–20+ GB RAM** during parallel compilation
([`docs/DEV_LIGHTWEIGHT.md`](docs/DEV_LIGHTWEIGHT.md)). Always check that no other `v` process
is running, serialize V commands one at a time, and run from the parent directory containing
`vtl` and `vsl` (e.g., `~/.vmodules`):

```bash
# 1. Confirm no other V process is running
pgrep -a -x v || true

# 2. Run targeted tests under a 2 GiB memory cap and VJOBS=1
systemd-run --user --scope --quiet --working-directory="$HOME/.vmodules" \
  -p MemoryMax=2G -p MemorySwapMax=0 -p CPUQuota=150% /usr/bin/env VJOBS=1 \
  v -no-parallel -cc gcc test ./vtl/tests/core

# 3. Run the full scoped suite (releases compiler memory between packages)
systemd-run --user --scope --quiet --working-directory="$HOME/.vmodules" \
  -p MemoryMax=4G -p MemorySwapMax=0 -p CPUQuota=150% /usr/bin/env VJOBS=1 VTL_NO_PARALLEL=1 \
  ./vtl/bin/test

# 4. Run formatting, Markdown, public-docs, paired-release, and Danger unit checks
cd "$HOME/.vmodules/vtl"
python3 tools/audit_public_docs.py --summary
python3 tools/test_check_paired_release.py
node --check dangerfile.js .github/danger/danger-core.mjs .github/danger/dangerfile.test.mjs
node --test .github/danger/dangerfile.test.mjs

systemd-run --user --scope --quiet --working-directory="$HOME/.vmodules" \
  -p MemoryMax=2G -p MemorySwapMax=0 -p CPUQuota=150% /usr/bin/env VJOBS=1 \
  v -no-parallel -cc gcc fmt -verify vtl

systemd-run --user --scope --quiet --working-directory="$HOME/.vmodules" \
  -p MemoryMax=2G -p MemorySwapMax=0 -p CPUQuota=150% /usr/bin/env VJOBS=1 \
  v -no-parallel -cc gcc check-md -hide-warnings ./vtl/CONTRIBUTING.md
```

---

## Commit & PR Hygiene Summary

- English only for commits, PR titles/bodies, issues, and documentation.
- Keep PRs focused (Danger.js warns above 800 changed lines or 20 files).
- Fill out every section of
  [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md) when opening your PR.
