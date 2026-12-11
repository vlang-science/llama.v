# Contributing to llama.v

Thank you for contributing to `vlang-science/llama.v`! Created and led by `@james-yusuke` (`Yuu`) as part of [Vlang Science](https://github.com/vlang-science), `llama.v` follows an issue-first workflow and verifies changes across CPU and GPU backends.

## Step 0 — Issue First

- Every pull request (except Dependabot/bot dependency updates) MUST link an existing GitHub issue in the PR description using a closing or reference keyword such as `Closes #123`, `Fixes #123`, `Resolves #123`, `Refs #123`, or `Part of #123` outside HTML comments.
- **Exception:** Suspected security vulnerabilities MUST follow [`SECURITY.md`](SECURITY.md) private advisories, never public issues.

## Local Verification Checklist

Run these checks from the repository root before opening a pull request:

```bash
v install --locked
v fmt -verify *.v engine/*.v
v -prod test .
node --test .github/danger/dangerfile.test.mjs
```

If you modify GPU projection kernels or shaders, also verify the relevant backend tests (`LLAMA_V_TEST_VULKAN=1`, `LLAMA_V_TEST_OPENCL=1`, `LLAMA_V_TEST_METAL=1`, or `LLAMA_V_TEST_CUDA=1`) as documented in [`README.md`](README.md).

## Bilingual Documentation

`llama.v` maintains both English ([`README.md`](README.md), [`models/README.md`](models/README.md)) and Japanese ([`README-ja.md`](README-ja.md), [`models/README-ja.md`](models/README-ja.md)) documentation. When adding or updating CLI flags, model support, or usage examples, please update both languages or note follow-up translation in the linked issue.
