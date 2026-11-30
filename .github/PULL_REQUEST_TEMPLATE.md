## Linked Issue
<!--
Required by Danger.js: link the discussed GitHub issue
(for example, Closes #123 or Refs #123).
-->
Closes #

## Summary
<!--
Briefly describe what this PR changes, why it is needed, and link any relevant
Roadmap/Project #8 context.
-->

## Architecture & Module Placement
- [ ] This change fits into canonical existing modules documented in `AGENTS.md` and
      `docs/ARCHITECTURE.md` (no unnecessary new top-level directories/submodules).
- [ ] Paired `_d_*` / `_notd_*` stubs remain synchronized (if touching conditional backend code).
- [ ] Graph/layer dispatch boundaries preserve `voidptr` erasure (`autograd/gate.v`,
      `nn/types/layer.v`, if applicable).

## Verification Checklist
- [ ] `v fmt -verify vtl` passes
- [ ] `python3 tools/audit_public_docs.py --summary` reports `missing_public_docs=0`
- [ ] Targeted `v test` suite passes locally (independent error tests — no chained `or { return
      }` blocks in one `fn test_*`)
- [ ] `v check-md -hide-warnings` passes on modified Markdown files
- [ ] `python3 tools/test_check_paired_release.py` passes (if touching `v.mod` or release tools)
