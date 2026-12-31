<div align="center">
  <p>
    <img
      width="188"
      height="188"
      src="assets/llama-v-logo.svg"
      alt="llama.v logo"
    >
  </p>
  <h1>llama.v</h1>

Created and led by [@james-yusuke](https://github.com/james-yusuke) · Part of [Vlang Science](https://github.com/vlang-science)

English · [日本語](README-ja.md) ·
[Vlang Science](https://github.com/vlang-science) ·
[Portal](https://vlang-science.github.io/llama.v/) ·
[Project #9](https://github.com/orgs/vlang-science/projects/9) ·
[Maintainers](MAINTAINERS.md) ·
[Contributing](CONTRIBUTING.md) ·
[Security](SECURITY.md)

[![CI](https://github.com/vlang-science/llama.v/actions/workflows/ci.yml/badge.svg)](https://github.com/vlang-science/llama.v/actions/workflows/ci.yml)
[![Portal](https://img.shields.io/badge/Portal-llama.v-0F766E?logo=githubpages&logoColor=white)](https://vlang-science.github.io/llama.v/)
[![Project #9](https://img.shields.io/badge/Project-%239-2563EB?logo=github&logoColor=white)](https://github.com/orgs/vlang-science/projects/9)
[![V 0.5.3+](https://img.shields.io/badge/V-0.5.3%2B-5D87BF?logo=v&logoColor=white)](https://vlang.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

llama.v is a command-line tool written in V that generates text with small GGUF models, including Llama, Qwen, Gemma, GPT-2, and LFM2. It supports CPU, Vulkan, NVIDIA CUDA, Apple Metal, and OpenCL projections.

## Run on CPU

The project has been tested with V 0.5.3 at revision `ed03b9e`. Run `v install --locked` to install the pinned versions of VTL and its transitive dependencies. The repository includes `stories260K.gguf`, a sample model of about 1.2 MB.

```sh
v install --locked
v -prod -o llama-v .
./llama-v -m models/stories260K.gguf -p 'Once upon a time' -n 32
```

```text
Once upon a time, there was a little girl named Lily. She loved to play outside in the park. One day, she saw
```

`-n N` caps the number of new tokens. `-n auto` (or `--auto`) generates until the model's end token or the context available within the cache limit. Use `--temp 0.8 --seed 42` for seeded sampling. Run `./llama-v --help` for all options.

For example, add `--top-k 40 --top-p 0.95 --min-p 0.05` to a seeded run to narrow its candidate set. Use `--samplers 'penalties;top-k;top-p;min-p;temperature'` to select the order. The default temperature is zero. The V `engine.new_sampler` API supports the same stages and keeps the seed and accepted token history per sampler.

Use `--mirostat 1` or `--mirostat 2` with a positive `--temp` for adaptive sampling. Set the target surprise with `--mirostat-tau` and the learning rate with `--mirostat-eta`.

Use `--dry-multiplier 1.5` to penalize continuations that repeat a recent token sequence. `--dry-allowed-length` sets the unpenalized repeat length, and `--dry-penalty-last-n` sets the history window. Repeat `--dry-sequence-breaker TEXT` to replace the default boundaries. Use `--dry-sequence-breaker none` to clear them.

Use `--samplers 'min-p;adaptive-p' --min-p 0.03 --adaptive-target 0.2` to favor tokens near a target probability. `--adaptive-decay` controls how quickly the target responds to accepted tokens.

For fill-in-the-middle prompts, select `--samplers 'top-k;infill;temperature' --top-k 8`. Pass the prefix, suffix and model-specific delimiters via `--prompt`. In V, set `SamplerOptions.infill_vocab` with `model.infill_vocabulary()` and include the `.infill` stage. [Qwen2.5-Coder example](models/README.md#download-and-run)

Use `--grammar` or `--grammar-file` to constrain the generated continuation with GBNF. The start rule defaults to `root` and can be selected with `--grammar-root`. The V API exposes the same constraint through `model.new_grammar`.

```sh
./llama-v -m models/stories260K.gguf -n auto -p 'Output: ' \
  --grammar 'root ::= "{\"ok\":true}"'
```

Add `--grammar-trigger-word TEXT` or `--grammar-trigger-token ID` to defer the constraint until a literal string or token occurs in the generated continuation. The grammar starts at the trigger itself. The V API accepts the same triggers through `GrammarOptions`.

The `--json-schema` and `--json-schema-file` options convert a JSON Schema to GBNF. In V, use `model.new_json_schema_grammar` to constrain sampling or `engine.json_schema_to_grammar` to get the GBNF source. [Supported schema constraints](docs/engine-parity.md#reproduce-the-reference)

```sh
./llama-v -m models/stories260K.gguf -n auto -p 'Output: ' \
  --json-schema '{"properties":{"ok":{"const":true}},"required":["ok"]}'
```

For Qwen3-family models, `--thinking` formats a plain question as a thinking turn. `--until-answer` enables thinking, reserves room for the answer, and defaults to automatic generation. [Qwen3.5 example](models/README.md#download-and-run)

## 1:1 `llama.cpp` Drop-In Replacement

`llama-v` dispatches automatically by `argv[0]` basename or explicit subcommand (`cli`, `server`, `bench`, `embedding`, `tokenize`), allowing tools such as OpenWebUI, LangChain, Continue, Aider, Cline, OpenCode, and `llama-bench` scripts to swap `llama-v` in place of `llama.cpp` with zero external dependencies.

Create the standard drop-in symlinks in one step:

```sh
make compat-bins
# Creates: llama-cli, llama-server, llama-bench, llama-embedding, llama-tokenize -> llama-v
```

### `llama-server` (OpenAI + Native `llama.cpp` HTTP/SSE + Prefix KV Cache)

```sh
./llama-server -m models/stories260K.gguf --host 127.0.0.1 --port 8080 \
  --alias stories-260k -c 512 -np 2 --api-key "$LLAMA_API_KEY" --metrics --slots
```

Supported endpoints:

- OpenAI-compatible: `POST /v1/chat/completions` (JSON + SSE `stream: true` + `response_format` JSON Schema to GBNF), `POST /v1/completions` (JSON + SSE), `POST /v1/embeddings` (single string or batch array), `GET /v1/models`
- Native `llama.cpp`: `POST /completion` (JSON + SSE with `cache_prompt`, `stop`, `grammar`, `timings`), `POST /tokenize`, `POST /detokenize`, `GET /health`, `GET /props`, `GET /slots`, `GET /metrics` (Prometheus text format)
- Shared Prefix KV Cache (`cache_prompt: true` by default): automatically detects the longest common prefix across sequential and multi-turn requests, truncates the slot KV cache in O(1), and evaluates only the new suffix tokens (reported in `timings.cache_n` and `llamacpp_kv_prefix_cache_tokens_saved_total`).
- Security: `--api-key` is wrapped in `x.secret.Secret` (redacted in logs and never exposed by `/props`) and verified with `crypto.subtle.constant_time_compare`.

```sh
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $LLAMA_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"stories-260k","messages":[{"role":"user","content":"Once upon a time"}],"max_tokens":16,"temperature":0}'
```

### `llama-cli`, `llama-bench`, `llama-embedding`, and `llama-tokenize`

```sh
./llama-cli -m models/stories260K.gguf -p 'Once upon a time' -n 32 -t 4 -ngl 0 --no-display-prompt
./llama-bench -m models/stories260K.gguf -p 32,64 -n 64,128 -r 3 -t 1 -o md
./llama-embedding -m models/stories260K.gguf -p 'Once upon a time' --pooling mean
./llama-tokenize -m models/stories260K.gguf -p 'Once upon a time' --ids
```

## Image prompts

TinyGemma3, Qwen3-VL-2B and EmbeddingGemma 2 accept image prompts through `--mmproj` and `--image`. Repeat
`--image` to supply multiple images and place one `<__media__>` marker
per image in the prompt. With no markers, the CLI places the images before
the text. Context size includes the projected image positions.
[Download and run](models/README.md#download-and-run)

V callers can open an image projector with `model.open_image_projector`,
encode an `RgbImage`, prepare the prompt with `model.prepare_image_prompt`,
and pass it to `context.decode_image_prompt`. For Qwen3-VL, the prompt's
`token_count` gives the required KV slots and `position_count` gives the
next rotary position. File decoding in the CLI uses V's standard `stbi` module.

## Audio transcription

Qwen3-ASR-0.6B uses `--mmproj` and `--audio` to transcribe WAV, native
FLAC, and MPEG Audio Layers I–III (`.mp1`, `.mp2`, `.mp3`). WAV accepts
little-endian PCM, IEEE float, G.711 A-law and μ-law, and 4-bit Microsoft
and IMA ADPCM. Audio is mixed to mono and resampled to 16 kHz.
Repeat `--audio` for multiple clips. To place clips within a custom prompt, use
one `<__media__>` marker per clip. The context must fit the audio positions
and the input and generated tokens. [Download and run](models/README.md#download-and-run)

The V API uses `engine.decode_audio` to obtain mono 16 kHz samples.
Pass them to `projector.encode` after `model.open_audio_projector`, then use
`model.prepare_audio_prompt` and `context.decode_audio_prompt`. [Reference comparison](docs/engine-parity.md#qwen3-asr-audio-comparison)

## Embeddings

```sh
./llama-v -m models/stories260K.gguf --embedding --pooling mean -p 'Once upon a time'
```

`--embedding` prints JSON vectors for the input. `--pooling none` returns one vector per token. `mean`, `cls`, and `last` return one vector per input. The CLI uses L2 normalization by default. Use `--embd-normalize -1` for raw vectors. V callers can pass token IDs to `model.embed`.

EmbeddingGemma 300M and EmbeddingGemma 2 support text embeddings through `--embedding` and `Model.embed`. Both use bidirectional attention and return a 768-dimensional vector with default mean pooling.
EmbeddingGemma 2 embeds text, images and audio in one prompt. Combine `--embedding` and `--mmproj` with `--image` and `--audio` in the order of the `<__media__>` markers. V callers can use `Model.prepare_media_prompt` with a sequence of `MediaInput` values and pass the result to `Model.embed_media_prompt`. [Downloads and examples](models/README.md#download-and-run)

Add `--audio-stream` to project audio files in batches before pooling the final embedding. For live PCM input in V, call `Model.open_audio_stream`, then use `push` and `step` as mono 16 kHz samples arrive. Use `flush(false)` at a pause or `flush(true)` at the end, then call `step` again. [Streaming comparison](docs/engine-parity.md#embeddinggemma-2-audio-streaming)

With FFmpeg and FFprobe installed, supply `--video FILE` for a sampled video in the same prompt. V clients can also build a `VideoEmbedding` from projected frames with `new_video_embedding`. [Video example](models/README.md#download-and-run)

## Speculative decoding

```sh
./llama-v -m models/SmolLM2-135M-Instruct-Q8_0.gguf \
  --model-draft models/SmolLM2-135M.Q8_0.gguf --spec-draft-n-max 4 \
  -p 'Once upon a time' -n 32
```

The draft and target GGUF files must share compatible token IDs. The target sampler and grammar decide the output. With `--until-answer`, drafting starts after the thinking phase so the reserved answer budget still controls the transition.

Add `--spec-draft-sampling probabilistic` to sample proposals and verify them by probability ratio, with a draw from the target's remaining probability mass after a rejection. A fixed `--seed` makes this mode reproducible.

`--spec-type ngram-simple` drafts from repeated text in the token history and runs with one model. Use `--spec-ngram-simple-size-n` to set the suffix length and `--spec-ngram-simple-size-m` to cap the proposed continuation. With `--spec-type ngram-simple,draft-simple` and a draft model, history lookup runs first.

`ngram-map-k` indexes the token history and adjusts proposal length using the last accepted prefix for each key. `ngram-map-k4v` tracks up to four continuations per key and uses their frequencies to decide whether to draft. Each mode has its own `--spec-ngram-map-…-size-n` and `--spec-ngram-map-…-size-m` flags. Use `--spec-ngram-map-k4v-min-hits` to set the minimum number of key hits before drafting.

`ngram-mod` chains continuations from a fixed-size hash table. Its default lookup length is 24 tokens. Set the length with `--spec-ngram-mod-n-match` and the proposal limits with `--spec-ngram-mod-n-min` and `--spec-ngram-mod-n-max`. In V, call `NgramMod.new_sequence()` to share the index while tracking each sequence's accepted tokens separately.

`--spec-type ngram-cache` proposes up to eight tokens from the current history, a saved dynamic cache, or a static corpus cache. Use `--lookup-cache-dynamic PATH` to reuse and update counts across runs. Use `--lookup-cache-static PATH` to read a corpus cache. Both accept the pinned llama.cpp lookup file format and use token IDs from the model's tokenizer.

## LoRA adapters

Use `--lora adapter.gguf` at scale 1 or `--lora-scaled adapter.gguf:0.6` for a custom scale. Repeat the flags to combine multiple GGUF adapters for the base model.

```sh
./llama-v -m base.gguf --lora-scaled adapter.gguf:0.6 -p 'Once upon a time'
```

V callers can load adapters with `model.load_lora` and pass `LoraSelection` values to a context or to `model.embed`. An adapter belongs to the model that loaded it. Context snapshots use the same adapter selection and scales when restored.

For activated LoRA (aLoRA), the CLI applies the adapter from the first token of its last matching invocation in the prompt. V callers can use `decode_prompt` for the same behavior or call `set_loras` to switch adapters between decode calls while keeping the previously computed cache.

## Control vectors

Use `--control-vector vector.gguf` at scale 1 or `--control-vector-scaled vector.gguf:0.75` to set a scale. The CLI adds the scaled directions from all supplied files at each active block. `--control-vector-layer-range 2 4` selects blocks 2 through 4 inclusive. Each GGUF `direction.N` tensor is an F32 vector with the model's embedding width. Block 0 has no direction.

V callers can load and combine files with `model.load_control_vectors`. Pass the result as `control_vector` when creating a context or when calling `model.embed`. `set_control_vector` updates future decode calls and keeps the populated cache. Restoring a snapshot requires the same control directions.

## Run on GPU

Select a backend with `--backend vulkan`, `--backend cuda`, `--backend metal`, or `--backend opencl`. The `--gpu` shortcut selects the first compiled GPU backend in the order Vulkan, CUDA, Metal, OpenCL.

```mermaid
flowchart TB
    accTitle: CPU and GPU work during text generation
    input["Prompt and GGUF model"] --> host["CPU inference<br/>Tokenize and normalize<br/>RoPE and recurrent state<br/>KV mirror"]
    host <-->|"--gpu-attention"| attn["GPU causal attention<br/>Persistent KV cache"]
    host --> text["CPU<br/>Sample and decode"]
    host <-->|"Projections and logits"| backend["Matrix-vector products"]
    backend -->|"--backend cpu"| cpu["VTL and packed GGUF routines"]
    backend -->|"--backend vulkan"| vulkan["VTL tensors and VSL shader dispatch"]
    backend -->|"--backend cuda"| cuda["NVIDIA driver and embedded PTX"]
    backend -->|"--backend metal"| metal["Metal framework and embedded compute shader"]
    backend -->|"--backend opencl"| opencl["OpenCL runtime and embedded kernels"]
```

### Split projections between CPU and GPU

For a model larger than available VRAM, start with `--n-gpu-layers auto` on a GPU build. The planner reads the GGUF tensor sizes before uploading any model weights. It keeps the largest suffix of transformer blocks that fits. For example, 24 of 40 blocks puts blocks 0–15 on CPU and 16–39 on GPU.

```sh
./llama-v --backend cuda --n-gpu-layers auto -m models/Qwen3.5-0.8B-Q4_0.gguf -c 256 -n 32 -p 'Hello'
./llama-v --backend vulkan --n-gpu-layers 2 -m models/stories260K.gguf -p 'Once upon a time' -n 8
```

| Option | Behavior |
| --- | --- |
| `--n-gpu-layers 0` | Run entirely on CPU, even with `--gpu`. |
| `--n-gpu-layers N` | Place exactly the last N blocks' projections on the selected GPU. An oversized request fails before prefill. |
| `--n-gpu-layers auto` | Account for device buffers and headroom, retry smaller placements on allocation failure and allow zero GPU blocks. |
| `--gpu-experts auto` | Fit the same number of experts in each offloaded MoE layer, starting with ID 0. |
| `--gpu-experts dynamic` | Start with the same budget as `auto` and reuse GPU slots for experts recently selected more often in each layer. |
| `--gpu-experts 0,3,7` | Place just those routed IDs on GPU in each offloaded layer. The router still selects its normal top-k. |
| `--gpu-attention` | Run causal attention and keep the KV cache on GPU for offloaded full-attention layers. |
| `--host-kv-type TYPE` | Store keys and values in RAM as `f32` (default), `f16` or `q8_0`. Works on CPU and with GPU offload. |
| `--gpu-kv-type TYPE` | Set GPU KV storage with `--gpu-attention`. Defaults to the host format. |
| `--cpu-moe` | With layer placement, run routed experts on CPU. The router projection follows the block. |
| `--gpu-budget-mib N` | Cap GPU weights in MiB. Device workspace and headroom also have to fit in available memory. |

A positive count or `auto` selects the first compiled GPU backend when no backend is specified. Omitting `--n-gpu-layers` keeps the existing backend behavior. In V, pass `backend: .cuda, n_gpu_layers: -1` to `engine.open_model` for automatic placement. Use `cpu_moe: true` to keep routed experts in RAM.

Use GPU attention and expert placement with a positive layer count or `auto`. Choose one of `--gpu-experts` and `--cpu-moe` for MoE. An empty `gpu_experts: []int{}` enables automatic placement in V. Set `gpu_attention: true` for a single causal context. Multi-sequence batch contexts still use host attention and require omitting `--gpu-attention`.

For a single sequence, use `--host-kv-type q8_0` to save RAM. With `--gpu-attention`, the GPU reuses the same packed rows. Leave `--gpu-kv-type` unset or match the compact host format. To compress only the GPU cache, keep the host default and use `--gpu-attention --gpu-kv-type q8_0`. F16 halves KV storage. Q8_0 uses about 27% of F32 for head widths divisible by 32. Both can change generated tokens. Recurrent state stays F32.

In V, pass `host_kv_type: .fp16` or `.q8_0` to `engine.open_model`. Use `gpu_kv_type` with `gpu_attention: true` for an explicit GPU format. `model.max_cache_positions()` accounts for the host format and `context.cache_bytes()` reports the allocated host cache including rollback buffers. Multi-sequence and shared batch contexts require F32 host KV.

For adaptive placement in V, set `dynamic_experts: true` and leave `gpu_experts` unset. With `--gpu-experts`, the CLI prints CPU and GPU route counts, completed replacements and their transfer volume to stderr. The same counters are available from `context.expert_stats()`. Compare `auto` and `dynamic` with the same prompt and budget. Repeated routes can benefit, while frequent uploads can increase latency.

[Qwen3.5-35B-A3B and an 8 GiB GPU](models/README.md#qwen35-35b-a3b) · [Placement estimates and test scope](docs/engine-parity.md#expert-placement-and-device-attention)

The log on stderr gives the assigned weight sizes, CPU KV and recurrent storage, estimated GPU buffers and output projection device. The output head can use the GPU when all blocks and the head fit. The CPU handles token lookup, normalization, recurrent updates, sampling, LoRA and separate media encoders in this mode. GPU projections exchange vectors with the host during prefill and decoding. The GGUF stays mapped and decoded dense tensors stay in RAM, so CPU-assigned bytes alone understate host memory needs. [Memory accounting and hardware checks](docs/engine-parity.md#layer-offloading)

### Metal on macOS

The native Metal backend uses the macOS system framework and an embedded compute shader. It has been tested on an Apple M4.

```sh
v -prod -d metal -o llama-v .
./llama-v --backend metal -m models/stories260K.gguf -p 'Once upon a time' -n 32
LLAMA_V_TEST_METAL=1 v -prod -d metal test engine/projection_test.v engine/reference_test.v
```

### Vulkan on macOS

Tested on Apple M4 with MoltenVK 1.4.2. The build links MoltenVK directly. MoltenVK logs warnings and errors by default. Set `MVK_CONFIG_LOG_LEVEL=3` to include its initialization details.

```sh
brew install vulkan-headers
mkdir -p .build/moltenvk/link
curl -fL https://github.com/KhronosGroup/MoltenVK/releases/download/v1.4.2/MoltenVK-macos.tar \
  -o .build/moltenvk/MoltenVK-macos.tar
tar -xf .build/moltenvk/MoltenVK-macos.tar -C .build/moltenvk

ln -sf ../MoltenVK/MoltenVK/dynamic/dylib/macOS/libMoltenVK.dylib \
  .build/moltenvk/link/libMoltenVK.dylib
ln -sf libMoltenVK.dylib .build/moltenvk/link/libvulkan.dylib

moltenvk_link="$PWD/.build/moltenvk/link"
v -prod -d vulkan -ldflags "-L$moltenvk_link -Wl,-rpath,$moltenvk_link" -o llama-v .
```

### Vulkan on Linux

Install the Vulkan headers and loader (`libvulkan-dev` on Debian and Ubuntu) and a Vulkan driver for your GPU.

```sh
v -prod -d vulkan -o llama-v .
```

After building, run the following command. The CLI reports the selected GPU on standard error.

```sh
./llama-v --gpu -m models/stories260K.gguf -p 'Once upon a time' -n 32
```

### NVIDIA CUDA on Windows and Linux

CUDA requires an NVIDIA driver and a Pascal GPU (compute capability 6.0) or newer. The executable embeds the projection kernel as PTX and keeps uploaded matrices on the GPU across tokens. [NVIDIA CUDA Driver API](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/driver-api.html)

On Windows x86-64, build from a Visual Studio 2022 developer shell. The release package runs after extraction on a machine with the NVIDIA driver and Visual C++ runtime.

```powershell
v install --locked
v -prod -cc msvc -d use_bundled_libgc -d cuda_driver -o llama-v.exe .
.\llama-v.exe --backend cuda -m models/stories260K.gguf -p 'Once upon a time' -n 32
```

On 64-bit Linux, build with `v -prod -d cuda_driver -o llama-v .` and pass `--backend cuda`. To test projections on a CUDA GPU, set `LLAMA_V_TEST_CUDA=1` and run `v -prod -d cuda_driver test .` with the same C compiler flags as the build.

### OpenCL on Linux, macOS, and Windows

OpenCL compiles the embedded projection kernels at runtime on a 64-bit system with an OpenCL C 1.2 device compiler. On Linux, install the OpenCL ICD loader (`ocl-icd-libopencl1` on Ubuntu) and an OpenCL driver for your device. macOS uses the system framework. On Windows, use a Visual Studio 2022 developer shell and a device driver that installs the system OpenCL loader. [OpenCL ICD loader](https://github.com/KhronosGroup/OpenCL-ICD-Loader)

```sh
v -prod -d opencl -o llama-v .
./llama-v --backend opencl -m models/stories260K.gguf -p 'Once upon a time' -n 8
LLAMA_V_TEST_OPENCL=1 v -prod -d opencl test engine/projection_test.v engine/reference_test.v engine/offload_test.v
```

On Linux, builds with `-d opencl` and threaded Boehm GC reserve `SIGRTMIN+5` to resume worker threads. This avoids a conflict with LLVM's `SIGXCPU` handler when using PoCL. If you embed the engine, leave this real-time signal available even when you select another backend at runtime.

On Windows, use `v -prod -cc msvc -d use_bundled_libgc -d opencl -o llama-v.exe .`. Explicit `--backend opencl` searches for GPUs first, then accelerators, then CPU devices such as PoCL. `--gpu` requires a GPU when it selects OpenCL.

### Where VSL is used

VTL provides tensor storage and dense Vulkan projections. The CPU path imports `vsl.blas` for dense matrix-vector projections (`sgemv`) and `vsl.float.float32` for vectorized attention, softmax, activation, and residual operations. The packed Vulkan path directly imports `vsl.vulkan` to allocate buffers and dispatch the GGUF projection shader. VSL is also a dependency of the pinned VTL release. The CUDA, Metal, and OpenCL paths call their platform APIs directly and use VTL tensors for dense weights on the host. [CPU backend](engine/backend.v) · [Packed Vulkan implementation](engine/gpu_quantized_d_vulkan.v) · [Dependency lockfile](v.mod.lock)

## CI and releases

GitHub Actions runs on pull requests, pushes to `main` or `test/llama-cpp-v-port`, and manual dispatches. It builds CPU, Vulkan, and OpenCL packages for Linux x86-64, CPU, Vulkan, and Metal packages for Apple Silicon, and a CUDA package for Windows x86-64. The macOS Metal and Windows CUDA packages also include OpenCL. Each package is tested with `stories260K.gguf`, and the Linux OpenCL job also runs packed projections on the PoCL CPU device. [Workflow](.github/workflows/ci.yml)

Pushing a version tag such as `v0.1.0` runs the same checks and publishes the archives and `SHA256SUMS` to GitHub Releases. The macOS Vulkan package includes MoltenVK. The Linux Vulkan package requires a Vulkan loader (`libvulkan1` on Ubuntu) and a GPU driver for `--gpu`. [GitHub Releases](https://github.com/vlang-science/llama.v/releases)

## Model support

The V engine port tracks inference compatibility against llama.cpp v1.1.1. [Parity matrix and reference tests](docs/engine-parity.md)

The CLI uses the `engine` V module. Open a model with `engine.open_model`, tokenize a prompt with `model.tokenize`, and pass the tokens to `context.decode` for logits at the last position. Use `model.new_context` for each independent sequence. Call `context.reset` to reuse a sequence slot and close each context before closing the model. [V API example](engine_api_test.v)

Use `context.decode_batch` with one Boolean per input token to retrieve logits at selected positions in a single sequence. Each result includes its absolute position in the context. [Batch output example](engine_api_test.v)

Use `model.new_batch_context` to decode interleaved tokens from multiple sequences. The sequences share the projection backend and keep independent KV caches, positions and recurrent state. The cache budget applies to the entire batch context. [Interleaved sequence example](engine_api_test.v)

Use `model.new_shared_batch_context` to give attention-only sequences a common KV pool. Put the other sequence IDs in `BatchToken.shared_with` to decode a shared prefix once, or use `share_sequence_range` to attach an existing range to another sequence. [Shared-cache behavior and tests](docs/engine-parity.md#shared-batch-kv-cache)

For text batches with single-axis attention and no recurrent state, use `remove_sequence_range` to evict cached tokens and `shift_sequence_positions` or `divide_sequence_positions` to change their positions. The next decode starts after the highest retained position. `keep_sequence` clears the other slots. Save and restore edited sequences with `save_sequence` and `restore_sequence`. [Cache operations and comparison results](docs/engine-parity.md#batch-cache-edits)

For Qwen3.5 and LFM2, set `recurrent_rollback_slots` when creating a context to undo a suffix of the latest eligible decode. Use `Context.rollback_recurrent` for one sequence or `BatchContext.remove_sequence_range` for a batch slot. [Recurrent rollback limits and tests](docs/engine-parity.md#recurrent-state-rollback)

`context.save_state` returns versioned bytes for the KV cache, recurrent state and last logits. Use `context.restore_state` with the same GGUF files, host KV format and enough capacity for the saved prefix. `context.logits` retrieves the restored logits. [State round-trip example](engine_api_test.v)

- Little-endian GGUF v2 and v3 with `llama`, `qwen2`, `qwen3`, `qwen3moe`, text-only `qwen35` and `qwen35moe`, `qwen3vl` for Qwen3-VL and Qwen3-ASR, `gemma`, `gemma2`, `gemma3`, dense and routed `gemma4` text layers, `gemma-embedding`, `gemma-embedding2`, `gpt2`, `phi3`, `bitnet`, or dense causal `lfm2` layers. For a split model, pass the first `*-00001-of-*.gguf` file to `-m` and keep the remaining shards in the same directory. Qwen3.5 alternates gated full attention with Gated DeltaNet. The CPU updates its recurrent state, and the selected backend runs its projections.
- GGUF loading validates the storage layouts of all 36 tensor types in the pinned reference. Q4_1 and Q5_1 projections use Q8_1 activations. [Tensor and projection checks](docs/engine-parity.md#auxiliary-gguf-tensors-and-q8_1-projections)
- F32, F16, BF16, F8_E4M3, Q1_0, Q2_0, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, TQ1_0, TQ2_0, MXFP4, and NVFP4 weights. F16, BF16, and F8_E4M3 weights are expanded to F32. The CPU reads packed matrices from the memory-mapped GGUF. Vulkan, CUDA, Metal, and OpenCL upload the packed blocks and decode them during projection. [Weight format verification](docs/engine-parity.md#k-quants-and-iq4)
- The defaults are 12 GiB for the total mapped GGUF size, 768 MiB for decoded host weights, 12 GiB for GPU weights, and 128 MiB for the KV cache and recurrent state per context. Override them in MiB with `--model-budget-mib`, `--host-weight-budget-mib`, `--gpu-budget-mib`, and `--cache-budget-mib`, or set the byte limits in V `engine.ModelOptions`. Pass `--no-mmap` to read GGUF shards into RAM instead of memory-mapping, and `--mlock` to lock model pages in RAM (best-effort). Start Qwen3.5 with `-c 256` for short prompts.
- Qwen3.5 0.8B, 2B, 4B, and 9B text models, Qwen3 0.6B, and DeepSeek-R1-Distill-Qwen 1.5B were tested on CPU and on Apple M4 with Vulkan. [Model downloads and examples](models/README.md)
- CPU and Apple M4 GPU outputs were checked against llama.cpp for `stories260K`, four variants of `stories15M`, and Q8_0 builds of `stories42M`, `SmolLM2-135M`, and `SmolLM2-135M-Instruct`.
- Llama 3.2 1B Instruct Q4_0 was tested on CPU and Apple M4 Vulkan. [Model download and example](models/README.md#download-and-run)
- Phi-3 Mini 4K and 128K Instruct use fused QKV and a fused SwiGLU gate and up projection. For LongRoPE, the 128K model chooses its frequency factors from the padded sequence capacity. Both Q4_K_M downloads list the MIT License. [Model downloads and examples](models/README.md#download-and-run)
- BitNet b1.58-large 700M matched the reference token choices on Apple M4 CPU, Vulkan, Metal, and OpenCL with the published Q2_K file and a generated TQ2_0 conversion. [Model download and example](models/README.md#bitnet-b158-large-700m)
- LFM2-350M Q4_0 runs short causal convolution and attention layers on CPU and Apple M4 Vulkan. The selected GPU backend runs the projections. [Model download and example](models/README.md#download-and-run)
- The original Gemma 2B Instruct Q4_0 uses full causal attention and shares its input and output weights. [Model download and example](models/README.md#download-and-run)
- Gemma 2 2B Instruct Q4_0 alternates local and global attention and applies soft-capping to attention and output logits. [Model download and example](models/README.md#download-and-run)
- Gemma 3 270M Instruct Q8_0 uses local and global attention with separate RoPE settings. CPU, Vulkan, and Metal passed the token comparisons on Apple M4. Pass the Gemma turn markers in the prompt. [Model download and example](models/README.md#download-and-run)
- Gemma 4 E2B Instruct Q4_0 generates text from text, images, audio, and sampled video. Add `--mmproj` and supply the media with `--image`, `--audio`, or `--video`. [Model downloads and examples](models/README.md#download-and-run)
- Gemma 4 26B-A4B Instruct IQ1_S supports text generation. Each routed layer runs a shared feed-forward network and selects 8 of 128 experts per token. [Download and run](models/README.md#gemma-4-26b-a4b-instruct-moe)
- Additional text decoders include GPT-NeoX, OLMo, SmolLM3, GLM4, ERNIE 4.5, BLOOM and StarCoder. The coverage table links to the tested GGUF layouts. [Architecture coverage](docs/pinned-inference-inventory.md#gguf-model-architectures)
- The official `Qwen2.5-0.5B-Instruct` Q4_0 and the `Tiny-Moe` Q8_0 conversion were tested on CPU and on Apple M4 with Vulkan. [Model downloads and examples](models/README.md)
- `Loggenix MoE 0.12B-A0.08B` v2 Q8_0 was tested on CPU and on Apple M4 with Vulkan. The published model routes each token to two of its eight experts. [Loggenix download and example](models/README.md#download-and-run)

## License

The llama.v source code is MIT-licensed. [llama.v license](LICENSE) · [Model sources and licenses](models/README.md#sources-and-licenses)

VTL and its VSL dependency use the MIT License. MoltenVK, used for the macOS Vulkan build, uses Apache-2.0. [VTL license](https://github.com/vlang-science/vtl/blob/v0.2.0-beta.6/LICENSE) · [VSL license](https://github.com/vlang-science/vsl/blob/v0.2.0-beta.6/LICENSE) · [MoltenVK license](https://github.com/KhronosGroup/MoltenVK/blob/v1.4.2/LICENSE)

See the [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) for the model file format.
