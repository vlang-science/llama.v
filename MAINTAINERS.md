# Maintainers & Maintenance Model

## Repository Ownership & Maintainers

- **Organization:** [vlang-science](https://github.com/vlang-science)
- **Creator & Lead Maintainer:** `@james-yusuke` (`Yuu`) — Architecture, GGUF/Engine Parity, GPU Backends & Releases
- **Vlang Science Org Owners:** `@ulises-jeremias`, `@medvednikov`
- **Maintainer Team:** `@vlang-science/inference-maintainers`

## Authorship & Attribution

`llama.v` was created and is led by `@james-yusuke` (`Yuu`). All existing copyright (`Copyright (c) 2026 Yuu` in [`LICENSE`](LICENSE)), bilingual documentation (`README.md`, `README-ja.md`, `models/README.md`, `models/README-ja.md`), pinned dependency lockfile (`v.mod.lock`), and engine architecture are preserved under Vlang Science governance.

## Triage & Review SLAs

| Item Type | Target Initial Response | Target Resolution / Decision |
|---|---|---|
| Private Security Advisory (`SECURITY.md`) | Within 48 hours | Coordinated patch & CVE disclosure per severity |
| Model / Numerical Parity Regression | Within 72 hours | Reference-checked fix against pinned `llama.cpp` |
| Pull Request (linked issue + passing CI/Danger) | Within 5 business days | Independent review + merge on green checks |
| Feature / Architecture Issue | Within 7 business days | Scoped against [Project #9](https://github.com/orgs/vlang-science/projects/9) |

## Release Cadence

- `llama.v` publishes SemVer release tags (`v0.1.0`, `v0.1.1`, ...) built and smoke-tested across all 7 targets in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (`linux-x86_64-{cpu,vulkan,opencl}`, `macos-arm64-{cpu,vulkan,metal}`, `windows-x86_64-cuda`) along with `SHA256SUMS`.
- Dependency revisions (`vtl`, `vsl`) remain explicitly pinned in [`v.mod.lock`](v.mod.lock).

## CI Runner & Verification Expectations

- All PRs and `main` pushes run:
  - [`CI and release`](.github/workflows/ci.yml) (7-target build, backend tests, and `stories260K.gguf` smoke checks),
  - [`V Lint`](.github/workflows/v-lint.yml) (`v fmt -verify *.v engine/*.v`),
  - [`MegaLinter`](.github/workflows/mega-linter.yml) (Markdown, YAML, JSON, Actions, DevSkim, Lychee, ShellCheck),
  - [`Danger PR Policy`](.github/workflows/danger.yml) (linked-issue policy and fork-safe checks).
