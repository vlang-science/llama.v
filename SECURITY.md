# Security Policy

## Supported Versions

Security fixes are maintained for the `main` branch and the latest tagged `llama.v` release. Users should upgrade to the latest release or pinned commit when a security advisory is published.

## Security Considerations for Inference & Untrusted Models

- `llama.v` parses untrusted GGUF files, tokenizer metadata, audio/image containers (WAV/FLAC/MP3/image inputs), and dispatches GPU compute shaders/kernels (Vulkan, CUDA, Metal, OpenCL).
- Default resource budgets limit mapped GGUF files (`--model-budget-mib`), decoded host weights (`--host-weight-budget-mib`), GPU weights (`--gpu-budget-mib`), and KV/recurrent state (`--cache-budget-mib`). Do not bypass or weaken bounds checks on GGUF headers, tensor shapes, or media decoders.

## Reporting a Vulnerability (Private Disclosure & CVE Process)

**Do NOT report suspected security vulnerabilities, parser memory-corruption bugs, out-of-bounds reads/writes, or arbitrary code execution flaws in public GitHub issues or pull requests.**

1. Submit a private report via **GitHub Private Vulnerability Reporting** on the
   [llama.v Security page](https://github.com/vlang-science/llama.v/security) or directly via the
   [llama.v Security Advisories page](https://github.com/vlang-science/llama.v/security/advisories/new).
2. If private reporting is unavailable, contact the Creator & Lead Maintainer (`@james-yusuke`) or Vlang Science Org Owner (`@ulises-jeremias`) privately before sharing technical details publicly.
3. Include:
   - Affected `llama.v` release tag / commit SHA and V compiler version (`v version`),
   - Affected backend or subsystem (`engine/gguf*`, audio/image/video decoder, sampler, Vulkan/CUDA/Metal/OpenCL kernel, CLI),
   - Minimal reproduction steps or proof-of-concept and potential security impact,
   - Any known workarounds or mitigations.

## Disclosure & Remediation Workflow

- **Acknowledgement:** Maintainers target acknowledgement within **48 hours** via the private advisory thread.
- **Investigation & CVE Coordination:** Maintainers validate the finding, prepare a fix in a private temporary fork attached to the GitHub Security Advisory, and request a CVE identifier through GitHub when confirmed.
- **Coordinated Release:** Fixes are released as a patched SemVer tag (`v0.x.y`) simultaneously with public advisory disclosure and upgrade guidance.
