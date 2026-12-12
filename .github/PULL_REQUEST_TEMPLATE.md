## Linked Issue
<!--
Required by Danger.js: a closing/reference keyword followed by the issue, on its own line.
Accepted: Closes|Fixes|Resolves|Refs|Part of + #123, owner/repo#123, or a full issue URL.
A bare #123 or a PR number in the title does not count. Text in HTML comments is ignored.
-->
Closes #

## Summary
<!-- Describe what this PR changes and why; link Project #9 context if applicable. -->

## Architecture & Documentation
- [ ] This change fits into canonical directories documented in `AGENTS.md` (no unapproved new top-level directories or submodules).
- [ ] Pinned `v.mod.lock` dependencies and 7-target `.github/workflows/ci.yml` coverage are preserved.
- [ ] Bilingual docs (`README.md` / `README-ja.md` and `models/README.md` / `models/README-ja.md`) are updated if user-facing behavior changed.

## Verification Checklist
- [ ] `v fmt -verify *.v engine/*.v` passes
- [ ] `v -prod test .` passes
- [ ] `node --test .github/danger/dangerfile.test.mjs` passes
