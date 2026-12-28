# AGENTS.md — Maintainer & AI Agent Guide for `vlang-science/llama.v`

This file defines operational rules for human maintainers and AI coding agents working on `vlang-science/llama.v`. Read it alongside [`README.md`](README.md), [`README-ja.md`](README-ja.md), [`docs/engine-parity.md`](docs/engine-parity.md), [`docs/pinned-inference-inventory.md`](docs/pinned-inference-inventory.md), [`MAINTAINERS.md`](MAINTAINERS.md), [`CONTRIBUTING.md`](CONTRIBUTING.md), and [`SECURITY.md`](SECURITY.md).

---

## 1. Preserving Authorship, Lockfiles & Release CI

- **Creator & Lead Maintainer:** `@james-yusuke` (`Yuu`). Never alter [`LICENSE`](LICENSE) (`Copyright (c) 2026 Yuu`) or remove attribution from `README.md`, `README-ja.md`, `MAINTAINERS.md`, or `CITATION.cff`.
- **Pinned Dependencies:** `v.mod` declares `dependencies: ['vtl@v0.2.0-beta.6']`, and [`v.mod.lock`](v.mod.lock) pins exact revisions and hashes for `vtl` and `vsl`. Do not rewrite `v.mod.lock` unless upgrading pinned dependencies intentionally and verifying all 7 CI targets.
- **7-Target CI Matrix:** [`.github/workflows/ci.yml`](.github/workflows/ci.yml) builds and verifies 7 targets (`linux-x86_64-cpu`, `linux-x86_64-vulkan`, `linux-x86_64-opencl`, `macos-arm64-cpu`, `macos-arm64-vulkan`, `macos-arm64-metal`, `windows-x86_64-cuda`) and publishes tagged releases. Never weaken or remove any target or smoke assertion.
- **Bilingual Documentation:** Keep [`README.md`](README.md) and [`README-ja.md`](README-ja.md) (and [`models/README.md`](models/README.md) / [`models/README-ja.md`](models/README-ja.md)) synchronized when documenting user-facing CLI flags or model support.

---

## 2. Canonical Directory Map

| Path | Responsibility | Notes |
|---|---|---|
| `*.v` (root) | CLI entrypoint, generation loop, media CLI, sampler options & root tests | `main.v`, `generation.v`, `media_cli.v`, `*_cli.v`, `*_test.v` |
| `assets/` | Brand vector logo and raster exports (`llama-v-logo.{svg,png}`) | Referenced by `README.md` and `README-ja.md` |
| `docs/` | Parity matrix & pinned `llama.cpp` inference inventory | `engine-parity.md`, `pinned-inference-inventory.md` |
| `engine/` | Core `engine` V module: GGUF, tokenizers, attention, samplers, GPU backends | Paired `_d_<backend>` / `_notd_<backend>` files + unit/reference tests |
| `server/` | OpenAI-compatible and native `llama.cpp` HTTP/SSE server with prefix KV caching | Pure V stdlib (`net.http`, `json2`, `x.secret`, `crypto.subtle`) |
| `licenses/` | Third-party upstream licenses (`llama.cpp.txt`, etc.) | Packaged in release archives by `ci.yml` |
| `models/` | Sample `stories260K.gguf`, model licenses, bilingual download guides | Do not commit large GGUF binaries (`.gitignore` excludes `*.gguf` except `stories260K.gguf`) |
| `shaders/` | Compute shaders & kernels (Vulkan GLSL/SPV, CUDA `.cu`/`.ptx`, Metal, OpenCL, codebooks) | Embedded by backend files in `engine/` |
| `tests/` | Pinned reference JSON fixtures & LoRA/control-vector test adapters | `tests/reference/` |
| `.github/` | CI workflows (`ci.yml`, `v-lint.yml`, `mega-linter.yml`, `danger.yml`), Danger & templates | Linked-issue PR policy |

Sync rule: whenever a new top-level directory is approved, update this table and `knownTopLevelDirs` in [`.github/danger/danger-core.mjs`](.github/danger/danger-core.mjs) together.

---

## 3. Formatting, Linting & Testing Rules

1. **V Formatting:** Run `v fmt -verify *.v engine/*.v server/*.v` before every commit or PR.
2. **Locked Dependencies:** Install pinned `vtl`/`vsl` via `v install --locked` before running `v -prod test .`.
3. **Danger Policy Tests:** Run `node --test .github/danger/dangerfile.test.mjs` when touching `.github/danger/` or `dangerfile.js`.
4. **Reference & GPU Parity:** Reference fixtures in `tests/reference/` and backend tests (`engine/projection_test.v`, `engine/reference_test.v`) track pinned `llama.cpp` behavior documented in [`docs/engine-parity.md`](docs/engine-parity.md).

---

## 4. Local Workstation Safety

On constrained Linux hosts, run local V compiler commands one process at a time (`pgrep -a -x v`), serialized with `flock` and wrapped in `systemd-run --user --scope` with `MemoryMax=2G`, `MemorySwapMax=0`, `CPUQuota=150%`, and `VJOBS=1`:

```bash
flock /tmp/vlang_science_v.lock systemd-run --user --scope --quiet \
  -p MemoryMax=2G -p MemorySwapMax=0 -p CPUQuota=150% \
  /usr/bin/env VJOBS=1 v fmt -verify *.v engine/*.v
```
