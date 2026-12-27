# llama.cpp engine parity

The comparison target is llama.cpp v1.1.1 at commit
`1579b02545274244eb159d204218d8dfab37baf0`. The intended interface is a V engine
with the existing CLI. The upstream binaries and libraries are test inputs,
while the shipped engine uses V, VTL/VSL and the platform GPU drivers.

| Area | Current coverage |
| --- | --- |
| Model loading | Little-endian GGUF v2/v3 with 64-bit tensor offsets, sharded files, and storage layouts for all 36 pinned GGML tensor types. Tests check missing shards, metadata mismatches, duplicate names, range errors and offsets above 4 GiB. Mapped files, decoded weights, GPU weights and caches have configurable byte budgets. |
| Model architectures | Llama, Qwen2, Qwen3, Qwen3 MoE, Qwen3.5 dense and MoE text, Qwen3-VL with DeepStack, Qwen3-ASR, Gemma, Gemma 2 and Gemma 3 text, dense Gemma 4 text with E2B image, audio and video input, Gemma 4 26B-A4B MoE text, EmbeddingGemma 300M text, EmbeddingGemma 2 text, images, audio clips and video, TinyGemma3 vision, GPT-2, Phi-3 Mini 4K and 128K, BitNet, dense causal LFM2, and the [22 additional text decoder layouts](#text-decoder-comparisons). |
| Weights | F32, F16, BF16, F8_E4M3, Q1_0, Q2_0, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, TQ1_0, TQ2_0, MXFP4, and NVFP4. F16, BF16, and F8_E4M3 use F32 projection storage. Q4_1 and Q5_1 round activations to Q8_1. K-quant, IQ1, IQ2, IQ3, IQ4_XS, TQ1_0, and TQ2_0 projections round activations to Q8_K. IQ4_NL, Q1_0, Q2_0, MXFP4, and NVFP4 use Q8_0 rounding. The CPU uses integer inner products for Q4_1, Q5_1, Q2_K, Q3_K, IQ1, IQ2, IQ3, both IQ4 formats, Q1_0, Q2_0, TQ1_0, TQ2_0, MXFP4, and NVFP4. |
| Tokenization | SentencePiece-style Llama and byte-level BPE, including Llama 3, Gemma 4 and GPT-2. End-of-generation IDs match the recorded model fixtures. |
| Inference state | V contexts use F32 KV by default. Single sequences also support F16 or Q8_0 KV. Recurrent state stays F32. Gemma 2, Gemma 3 and Gemma 4 local layers mask cached tokens outside the sliding window. Gemma 4 layers can share KV storage and use different row widths. Batch contexts track cache rows and positions per sequence. |

## Text decoder comparisons

The text decoder replays cover EXAONE, InternLM2, MainCoder, Qwen, Seed-OSS
and XVERSE. The compact F32 GGUFs use deterministic synthetic weights.
They exercise separated and fused QKV, Qwen's fused bias, EXAONE's RoPE
frequency factors, MainCoder's query and key normalization after RoPE, and
Seed-OSS's norm before the feed-forward network. The default V test suite
compares token IDs, EOG IDs, greedy token selections and sampled logits.

Additional replays cover Apertus xIELU, Arcee squared ReLU, ChatGLM and GLM4
fused SwiGLU, GLM4 post-normalization, dense ERNIE 4.5, PLaMo parallel
feed-forward, and SmolLM3 layers with and without RoPE. The published
ERNIE 4.5 0.3B Q8_0 file matched 4 of 4 greedy selections and EOG IDs on the
Apple M4 CPU. Its maximum sampled absolute logit error was 0.3317.
[Pinned Apache-2.0 GGUF](https://huggingface.co/mradermacher/ERNIE-4.5-0.3B-Base-PT-GGUF/blob/8b8fddb3ea3dd83bc4c916627dd04d6bd5349815/ERNIE-4.5-0.3B-Base-PT.Q8_0.gguf) · [Reference fixture](../tests/reference/ernie4_5-0.3b.json)

The remaining replays cover Baichuan, BLOOM, CodeShell, GPT-NeoX, OLMo,
Orion, Phi-2, StarCoder and StarCoder2. They include ALiBi, affine and
non-affine LayerNorm, partial RoPE, parallel residuals, learned position
embeddings and byte-level BPE. The published Pythia 14M file with mixed
quantization matched 4 of 4 greedy selections and EOG IDs on the Apple M4
CPU. Its maximum sampled absolute logit error was 1.2533.
[Original Apache-2.0 model](https://huggingface.co/EleutherAI/pythia-14m) · [Pinned GGUF](https://huggingface.co/tensorblock/pythia-14m-GGUF/blob/af376adc5b0aa6e6eb42fe47ef1395dc7f8da2e3/pythia-14m-Q3_K_M.gguf) · [Reference fixture](../tests/reference/pythia-14m.json)

All 22 F32 replays matched the prompt and EOG IDs and all 110 greedy
selections within the logit tolerance on Apple M4 CPU, VTL Vulkan, Metal,
and OpenCL. The fixture models and observations are under
`tests/reference/text-models`.

```sh
reference=.build/port-reference
python3 tests/reference/text_models.py "$reference/upstream" "$reference/build"
v -prod test engine/reference_test.v
```

## Completion checks

The port reaches parity when the features, input formats and backends in the
pinned inference engine have matching reference tests. Record the model SHA-256,
backend, inputs and numerical tolerance for each check. [Inference API](https://github.com/ggml-org/llama.cpp/blob/v1.1.1/include/llama.h)

The [pinned inference inventory](pinned-inference-inventory.md) lists the
registered model architectures, tensor types, tokenizer variants, multimodal
projectors and backends. Run `python3 tests/reference/inventory.py CHECKOUT --check`
to compare the inventory with a clean checkout of the baseline revision.

| Feature | Current implementation | Required comparison |
| --- | --- | --- |
| Model loading and inference | Supported text models and weights listed above | Exercise the pinned GGUF versions, tensor kinds, tokenizer families and inference architectures. Compare token IDs, end conditions, tensor operations and fixed-sequence logits. |
| Batches and sequences | Selected logit positions, interleaved sequences, independent or shared KV storage, and bounded suffix rollback for Qwen3.5 and LFM2. | Port shared recurrent state, position shifts in supported recurrent caches and automatic sliding-window cache reuse. |
| State save and restore | V snapshots include the position, final logits, host KV in its selected format and F32 recurrent state. A batch context can save and restore one sequence independently, including edited positions and pending key rotations. | Compare additional state types and upstream sequence operations as they are ported. |
| Sampling and constraints | Greedy and seeded CPU distribution, Mirostat v1/v2, adaptive-p, configurable order, logit bias, repeat/frequency/presence and DRY penalties, top-n-sigma, top-k, typical, top-p, min-p, XTC, infill, and static and dynamic temperature. GBNF constrains generated tokens eagerly or after a token or literal trigger. JSON Schema converts to the same GBNF engine. Pinned comparisons check sampler traces, grammar and schema masks, and EOG. | Port backend sampling and regular-expression grammar triggers. Expand schema comparison to regex edge cases, one-sided integer limits, numeric constant spellings, overlapping `allOf` properties and further vocabularies. |
| Adapters and embeddings | GGUF LoRA with token embedding, dense and routed expert weights, adapter switching with a populated cache, and aLoRA invocation matching. GGUF control vectors support scales, inclusive layer ranges and switching on an existing cache. Causal models and both bidirectional EmbeddingGemma text encoders support per-token output and mean, CLS and last-token pooling. | Check adapters across more model architectures and port the remaining encoders and reranker pooling. |
| Speculative decoding | Separate GGUF models propose greedy or probabilistic tokens. Token history proposals support `ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, shared-index `ngram-mod`, and `ngram-cache` with pinned-format file persistence. Tests compare proposals, rejection, EOG, grammar and continuation after cache rollback. | Port model-specific draft architectures and compare their acceptance, rollback, and logits. |
| Image and audio inference | TinyGemma3 uses Gemma 3 SigLIP image projection. Qwen3-VL-2B uses spatial M-RoPE and three DeepStack projections. Gemma 4 E2B generates text from mixed media, and EmbeddingGemma 2 embeds mixed media. Both use the Gemma 4 projectors and support incremental audio projection. Qwen3-ASR-0.6B transcribes WAV, native FLAC, and MPEG Audio Layers I–III. Reference tests check projected rows, text IDs, positions, EOG, and either fixed-sequence logits or pooled embeddings. | Verify larger checkpoints, port temporal video layouts and soundtracks for other model families, port the other streaming audio and media architectures and input formats, and verify draft-model decoding with multimodal inputs. [Multimodal support](https://github.com/ggml-org/llama.cpp/blob/v1.1.1/docs/multimodal.md) |

## Backend verification

Build and package checks cover the selected targets in GitHub Actions. Device
verification requires running inference on the matching backend and comparing
it with the CPU reference. [Pinned backend list](https://github.com/ggml-org/llama.cpp/blob/v1.1.1/ggml/src/CMakeLists.txt)

| Backend | Build and package | Inference |
| --- | --- | --- |
| CPU | Linux and macOS CPU packages, plus CPU tests in the Windows CUDA build | Bundled F32 comparison on CI and extended reference fixtures on Apple Silicon |
| Vulkan | Linux and macOS Vulkan packages | Software projection and bundled-model CI on Mesa Lavapipe. Hardware projection and inference on Apple M4 with MoltenVK. |
| CUDA | Windows CUDA package and embedded PTX | NVIDIA device verification pending |
| Metal | Apple Silicon Metal package and embedded projection shader | Apple M4 dense and packed projections, with fixed-sequence inference fixtures for stories260K, Qwen3.5-0.8B, Loggenix MoE, Llama 3.2 1B and LFM2-350M |
| OpenCL | Linux OpenCL package, Apple Silicon Metal package, and Windows CUDA package | CI runs projections and stories260K on PoCL's CPU device. Apple M4 hardware runs dense and packed projections, text decoding, image prompts and audio transcription. Linux and Windows GPU checks are pending. |
| BLAS, CANN, ET, HIP, HRX, MUSA, OpenVINO, RPC, SYCL, VirtGPU, WebGPU, Hexagon, zDNN, ZenDNN | Pending | Pending |

Metal runs the supported F32 and packed GGUF matrix-vector products. F16 and
BF16 weights are expanded on the host and uploaded as F32. By default, attention, recurrent
state, normalization and sampling run on CPU. On Apple M4, the Metal path
matched the greedy token IDs in all five pinned fixtures. The maximum absolute
logit differences for the quantized models are rounded below. The F32
stories260K fixture passed its existing per-score tolerance.

| Metal fixture | Maximum absolute logit difference | Greedy IDs matched |
| --- | ---: | ---: |
| Qwen3.5-0.8B Q4_0 | 1.0463 | 4 / 4 |
| Loggenix MoE Q8_0 | 0.0983 | 4 / 4 |
| Llama 3.2 1B Q4_0 | 0.2014 | 6 / 6 |
| LFM2-350M Q4_0 | 0.2366 | 4 / 4 |

```sh
LLAMA_V_TEST_METAL=1 v -prod -d metal test engine/projection_test.v engine/reference_test.v
LLAMA_V_TEST_METAL=1 LLAMA_V_EXTENDED_PARITY=1 LLAMA_V_LLAMA32_PARITY=1 LLAMA_V_LFM2_PARITY=1 \
  v -prod -d metal test engine/reference_test.v
```

OpenCL keeps the supported dense and packed GGUF matrices on the selected
device. Gemma 3 uses Q8_0 integer inner products with the same block accumulation
order as the V CPU path. Qwen3-VL and Qwen3-ASR use reconstructed Q8_0 activations
for GPU projections. By default, attention, normalization, recurrent state and
sampling run on the host. Remaining GGML OpenCL operations and device-specific kernels
still need to be ported.

The Apple M4 driver exposes OpenCL C 1.2. The tests compare against the pinned
CPU reference because the pinned OpenCL backend requires OpenCL C 2.0 or newer
and additional device capabilities. The prompt and EOG IDs matched in each text
replay below. The bundled F32 stories260K case met the per-score tolerance and
matched every greedy ID. [Pinned OpenCL device requirements](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/ggml/src/ggml-opencl/ggml-opencl.cpp#L9867)

| OpenCL fixture on Apple M4 | Maximum absolute logit difference | Greedy IDs matched |
| --- | ---: | ---: |
| Qwen3.5-0.8B Q4_0 | 1.1228 | 4 / 4 |
| Loggenix MoE Q8_0 | 0.0983 | 4 / 4 |
| Llama 3.2 1B Q4_0 | 0.2235 | 6 / 6 |
| LFM2-350M Q4_0 | 0.2579 | 4 / 4 |
| Gemma 3 270M Q8_0 conversation | 0.8932 | 3 / 3 |
| Gemma 3 270M Q8_0 sliding window | 0.6070 | 2 / 2 |
| DistilGPT2 Q4_K_S | 1.1772 | 3 / 4 |
| DistilGPT2 Q2_K | 0.000012 | 4 / 4 |
| DistilGPT2 Q3_K_S | 0.9230 | 2 / 4 |
| SmolLM2-135M-Instruct IQ4_XS | 0.8530 | 3 / 4 |

The OpenCL regressions allow the recorded greedy differences in DistilGPT2
Q4_K_S, DistilGPT2 Q3_K_S and SmolLM2 IQ4_XS only when the two candidate logits
are within 0.5 in both engines. IQ4_XS uses an absolute OpenCL limit of 0.9.

```sh
LLAMA_V_TEST_OPENCL=1 v -prod -d opencl test engine/projection_test.v engine/reference_test.v
```

## Layer offloading

The optional `ModelOptions.n_gpu_layers` controls the projection backend for each
GGUF matrix. The CLI maps `auto` to `-1`. Zero avoids GPU initialization and
a positive integer selects exactly that many trailing transformer blocks.
The count covers transformer blocks only. The output head, including a tied
embedding matrix, is a separate placement decision after all blocks fit.
This follows the suffix placement in the [pinned llama.cpp loader](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/llama-model.cpp#L1928-L1953).

`open_model` maps the GGUF shards, validates the host budget and calculates
projection costs from tensor shapes and storage types before decoding dense
matrices. Each context owns a projection cache. A batch shares one. Before
prefill, the engine reserves reusable vectors and uploads only selected
matrices. If a device allocation fails in auto mode, it releases the partial
cache and retries with the output head or another block on the host.
CUDA and Vulkan compare consecutive input vectors byte for byte so projections
that share an input can reuse the device copy.

| Backend | Memory used for placement |
| --- | --- |
| CUDA | Driver free and total bytes from `cuMemGetInfo_v2` after context, PTX and codebook setup |
| Vulkan | Budget less usage for VSL's host-visible coherent storage heap via `VK_EXT_memory_budget`. A Vulkan 1.1 query instance matches the selected device because pinned VSL creates a 1.0 instance. If identification or the extension is unavailable, the heap size is a ceiling. |
| Metal | Recommended working set less the device's current allocation count in bytes |
| OpenCL | Global memory ceiling and maximum allocation size. Core OpenCL exposes no portable free-memory counter. |

The planner allows 5% headroom on CUDA and 20% on estimated budgets for
driver allocations, alignment and temporary buffers. It counts packed GGUF
matrix bytes, decoded F32 matrix bytes, activation and output buffers, and
backend-specific workspace. `--gpu-budget-mib` caps weights independently.
The log reports assigned bytes. The full GGUF stays mapped, including
inactive experts, and decoded dense weights retain host storage. The host
cache budget covers KV, recurrent state and rollback. RoPE,
normalization, sampling and LoRA use CPU memory. Separate image and audio
projectors run on CPU in this mode.

Routed MoE blocks normally reserve all their expert matrices on the selected
device and evaluate only the router's top-k. With `--cpu-moe` the expert
matrices stay on the host, while the router and shared projections follow
their block. A routed expert moves as a unit. Splitting an individual
matrix across devices remains future work.

### Expert placement and device attention

`--gpu-experts 1,3` keeps every gate, up and down matrix of routed experts
1 and 3 in each GPU block. The same rule handles fused gate/up weights.
`--gpu-experts auto` reserves non-expert projections, the output head when
possible, the requested context's device KV buffers and workspace. A binary
search finds the largest equal number of resident IDs per block, starting at
zero. The IDs are static. Top-k routing still uses every router logit. A
failed automatic allocation releases the device cache and reduces the expert
count before reducing layers. Vulkan also observes a conservative allocation
count limit because VSL allocates one storage buffer per matrix or shard.

With `--gpu-experts dynamic`, each offloaded MoE layer starts with the
automatic plan. The top-k router sees every expert. A selected CPU expert
can replace the least frequently selected GPU expert when its count leads
by at least three. Counts halve every 32 visits to the layer. A layer
can replace one expert per four visits at most. These thresholds limit
transfers on short bursts and let the cache adapt to a change of topic.

The [cache](../engine/expert_cache.v) overwrites a slot synchronously before
computing the selected experts. The physical buffers keep their original
shape and allocation. Gate, up and down weights (including fused gate/up)
stay together. Packed weights retain their GGUF representation. Per-expert
scales and LoRA indexing follow the logical ID. An interrupted copy returns
an error and disables that slot until the context is recreated. The CPU
can still use the original mapped matrices after a reset.

Each projector owns its history. Independent contexts have separate slots.
Batch sequences share a projector and its counters. Reset and state restore
keep this performance state warm. Snapshots do not serialize it. In the V
API, `Context.expert_stats()` and `BatchContext.expert_stats()` report
`gpu_routes`, `cpu_routes`, `replacements` and `uploaded_bytes`. One route
means one selected expert in one layer, counted after placement. The last
two fields count completed replacements only, excluding the initial upload.

`--gpu-attention` supports one causal sequence with head widths up to 512.
The [shared kernel](../shaders/attention.h) runs one group per query head,
appends the new post-RoPE K/V row and uses online softmax for grouped-query
attention, sliding windows, softcapping and ALiBi. The host sends Q and the new
row and reads the result. Edited caches and non-causal spans use host
attention. Multi-sequence batches must omit this option. Gated DeltaNet
recurrent updates remain on CPU.

`--gpu-kv-type` selects device storage for both K and V. The host
[packs each new row](../engine/gpu_kv.v) before transfer. CUDA, Vulkan,
Metal and OpenCL read the same layout and accumulate attention in F32.
The planner charges the packed size for the device cache and input buffer.
By default the CPU mirror stays F32. After a restore, the next decode
repacks that F32 prefix or directly reuses compact host rows. Vulkan
uploads the whole allocated buffer because the
pinned VSL buffer loader requires it. Other backends upload just the prefix.

| Type | Storage per KV head and position, width 256 | Encoding |
| --- | ---: | --- |
| `f32` (default) | 2,048 bytes | Original key and value bits |
| `f16` | 1,024 bytes | One pair of binary16 values per word |
| `q8_0` | 544 bytes | Signed bytes with independent binary16 scales for each group of up to 32 keys or values. Each head ends on a word boundary. |

F16 and Q8_0 can change logits, expert routing and generated text.
Use F32 if a value or scale overflows binary16.

| Check | Result |
| --- | --- |
| [Synthetic Qwen3.5 MoE replay](../tests/reference/text-models/qwen35moe.json) | Three DeltaNet layers, one full-attention layer and top-2 of four routed experts plus a sigmoid-gated shared expert. Five greedy IDs and sampled logits checked against pinned llama.cpp. |
| Apple M4 Vulkan, Metal and OpenCL | Full F32 logits and Q4_0 decode passed. All three KV types passed snapshot replay and numerical checks with 16 query heads and two KV heads of width 256. Compact formats also passed width 35 with a short final group. |
| Loggenix Q8_0 on Vulkan | IDs 1, 3 and 7 resident per block. Ten greedy tokens matched CPU. |
| Gemma 4 26B-A4B IQ1_S on Metal | 1,024 MiB weight cap, 30 attention layers, one resident expert of 128 per block. Same short arithmetic answer as CPU. With dynamic placement, GPU KV allocations were 15.47 MiB (F32), 7.73 MiB (F16) and 4.11 MiB (Q8_0). |
| [35B-A3B UD-Q2_K_XL](../models/README.md#qwen35-35b-a3b) | Full weights on Apple M4. CPU and Metal with all three KV formats matched the first eight greedy tokens from the pinned CPU build. |
| [35B-A3B Q4_K_M](../models/README.md#qwen35-35b-a3b) | The 733 tensor shapes were exercised with a sparse, zero-filled model on Metal. The CUDA placement test uses a simulated 8 GiB device with 7 GiB free. Generation with the full Q4_K_M weights and NVIDIA hardware remain unverified. |

The following Apple M4 Metal runs used the same greedy prompts from the
[model guide](../models/README.md), `--n-gpu-layers auto --gpu-attention`
and a fixed weight budget. The Loggenix run used `-c 128 -n 22 --temp 0`.
Both placements matched CPU output on these prompts. GPU route counts
measure placement. Timing also depends on transfers and device throughput.

| Model | Weight cap | Slots per layer | GPU routes with `auto` | GPU routes with `dynamic` | Replacements | Replacement uploads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Loggenix Q8_0 | 105 MiB | 3/8 | 284/656 | 445/656 | 21 | 16.73 MiB |
| Gemma 4 26B-A4B IQ1_S | 1,024 MiB | 1/128 | 69/5,280 | 383/5,280 | 47 | 84.69 MiB |

The [planner test](../engine/offload_test.v) simulates an 8 GiB CUDA device
with 7 GiB free and a 6 GiB weight cap for 35B-A3B Q4_K_M. All 40 blocks
fit with 10 full-attention layers. At 2,048 positions all three formats
leave room for 58 of 256 routed experts per block (6,110.59 MiB of weights).

| Context capacity | F32 GPU KV | F16 GPU KV | Q8_0 GPU KV |
| ---: | ---: | ---: | ---: |
| 2,048 | 80 MiB | 40 MiB | 21.25 MiB |
| 32,768 | 1,280 MiB | 640 MiB | 340 MiB |

At 32,768 positions the two compact formats keep all 58 slots. F32 fits
49 slots. These are placement estimates. Allow host memory for mapped weights,
host KV and recurrent state. The CLI sizes the actual cache to the prompt and
requested generation limit. On an RTX 5050, run the linked model guide,
compare the logged plan with `nvidia-smi` and check greedy output against
`--n-gpu-layers 0` without the expert, attention or GPU KV flags.

To regenerate the compact F32 fixture, use the pinned source checkout and
its CPU build with `python3 tests/reference/text_models.py CHECKOUT BUILD --architecture qwen35moe`.

The full UD-Q2_K_XL replay used the model guide's arithmetic prompt.
Metal placed 2,016.85 MiB of weights across 40 blocks and the output
projection, with 18 dynamic slots per block. The CPU held 142.81 MiB
for KV and recurrent state in addition to the model mapping. The table
shows the maximum absolute error over the pinned CPU reference's top 16
logits at each of eight steps. This short prompt does not measure quality
on long inputs or throughput on discrete GPUs.

| Apple M4 execution | GPU KV at 2,048 positions | Max logit error | Greedy IDs matched |
| --- | ---: | ---: | ---: |
| CPU | 0 MiB | 1.2857 | 8/8 |
| Metal F32 | 80 MiB | 1.5919 | 8/8 |
| Metal F16 | 40 MiB | 1.6057 | 8/8 |
| Metal Q8_0 | 21.25 MiB | 0.9512 | 8/8 |

To reproduce the [35B-A3B text replay](../tests/reference/qwen35moe-35b.json),
download the UD-Q2_K_XL file from the [model guide](../models/README.md#qwen35-35b-a3b).
The optional test verifies the file hash, the prompt and end-of-generation IDs,
and the top 16 reference scores at each step. It allocates 2,048 positions.
The GPU test uses dynamic expert placement with a 2,048 MiB weight cap and
defaults to Q8_0 KV. Set `LLAMA_V_TEST_GPU_KV_TYPE` to `f32` or `f16` to compare.

```sh
LLAMA_V_QWEN35_MOE_35B_MODELS="$PWD/models" v -prod test engine/reference_test.v
LLAMA_V_QWEN35_MOE_35B_MODELS="$PWD/models" LLAMA_V_TEST_METAL=1 v -prod -d metal test engine/reference_test.v
```

Regenerate the observations with `python3 -B tests/reference/generate.py CHECKOUT BUILD --case qwen35moe-35b` using the pinned CPU build.

### Host KV storage

`--host-kv-type f16` or `--host-kv-type q8_0` selects a compact layout
for a single causal context, including CPU-only inference. GPU attention
inherits the host format when `--gpu-kv-type` is omitted. The engine rejects
conflicting compact host and GPU formats to avoid a second quantization.
Keep the default F32 host cache to select a different device format.

The [host cache](../engine/host_kv.v) stores each post-RoPE row once per
owning layer. It includes short final Q8_0 blocks and omits shared Gemma 4
rows and recurrent layers. CPU attention expands one head at a time into a
reusable F32 buffer. GPU attention copies the same words into the current
input or reads a restored prefix directly from the host cache. Compact
snapshots retain the packed scales and codes, identify the host format in
the high bits of the version field and require the same format on restore.
Existing F32 snapshots keep their original encoding. Multi-sequence and
shared batch contexts and bidirectional encoders require the F32 setting.

For Qwen3.5-35B-A3B, 30 DeltaNet layers use 62.8125 MiB of F32 state.
The remaining ten layers have two KV heads of width 256. These capacity
calculations assume a 128 MiB host cache budget with no rollback slots.

| Host format | Bytes per position | Host KV + recurrent state at 2,048 positions | Maximum positions |
| --- | ---: | ---: | ---: |
| F32 | 40,960 | 142.81 MiB | 1,668 |
| F16 | 20,480 | 102.81 MiB | 3,337 |
| Q8_0 | 10,880 | 84.06 MiB | 6,282 |

On Apple M4 the [full UD-Q2_K_XL replay](../tests/reference/qwen35moe-35b.json)
allocated 2,048 positions within the 128 MiB budget for both compact formats.
Metal used 2,016.85 MiB of weights, 18 dynamic expert slots per block and
the same KV format as the host. Each run matched the eight greedy IDs.
The figures below are maximum absolute differences across the pinned CPU
reference's top 16 logits at each step on the short arithmetic prompt.

| Host KV | CPU error | Metal error | Host KV + recurrent state | Metal KV |
| --- | ---: | ---: | ---: | ---: |
| F16 | 0.8792 | 1.6057 | 102.81 MiB | 40 MiB |
| Q8_0 | 0.9499 | 0.9512 | 84.06 MiB | 21.25 MiB |

`context.cache_bytes()` counts host KV, recurrent and rollback buffers.
Weights, scratch space, snapshots and GPU memory require separate space.
`model.max_cache_positions()` assumes no rollback slots. `new_context`
also checks the cost of any requested slots.

To run the optional full-weight test above with the default 128 MiB host
budget, set `LLAMA_V_TEST_HOST_KV_TYPE=f16` or `q8_0`. Leave
`LLAMA_V_TEST_GPU_KV_TYPE` unset to test the inherited device format.

### Reproduce the offload checks

The CPU suite uses a recording projector to check dispatch, repeated decode,
KV contents, allocation failure and cleanup. Hardware tests compare full
logit vectors and greedy tokens against the CPU across two context lifetimes.
The bundled five-block `stories260K` covers two blocks, all five, and a cap
that fits two. For the optional Q4_0 test, first download
`models/stories15M-q4_0.gguf` using the [model guide](../models/README.md#download-and-run).

```sh
LLAMA_V_TEST_CUDA=1 LLAMA_V_TEST_OFFLOAD_Q4=1 v -prod -d cuda_driver test engine/offload_test.v
LLAMA_V_TEST_VULKAN=1 v -prod -d vulkan test engine/offload_test.v
```

On macOS, add the MoltenVK linker flags from the [build instructions](../README.md#vulkan-on-macos).
For Windows CUDA, run the following in a Visual Studio developer PowerShell
with V and the NVIDIA driver installed.

```powershell
$env:LLAMA_V_TEST_CUDA = "1"
v -prod -cc msvc -d use_bundled_libgc -d cuda_driver test engine/offload_test.v
.\llama-v.exe --backend cuda --n-gpu-layers auto --gpu-attention --gpu-kv-type q8_0 -m models/stories260K.gguf -p "Once upon a time" -n 8
```

For the reported RTX 5050, repeat the last command with the original GGUF
and prompt. Compare the plan on stderr and GPU memory in `nvidia-smi` before,
during and after inference. Check the CPU baseline with `--n-gpu-layers 0`.
On `stories15M-q4_0.gguf`, `--gpu-budget-mib 1 --n-gpu-layers 4` should fail
before prefill. With `auto` and the same cap, one block fits when the device
has sufficient free memory.

Apple M4 tests passed for F32 and Q4_0 using Vulkan, Metal and OpenCL.
Gemma 4 26B-A4B IQ1_S with `--backend metal --n-gpu-layers auto --cpu-moe
--gpu-budget-mib 256` assigned 15/30 blocks and 243.06 MiB to Metal.
It produced the same short answer as the CPU on the model guide's arithmetic
prompt. NVIDIA hardware still needs verification.

## Batch cache edits

`BatchContext` accepts half-open ranges `[start, end)` for removal, addition and
integer division of positions. A negative bound opens that side of the range.
Adding a negative offset evicts rows that move below zero. A range can have gaps,
and division can place several cached rows at the same position. The position
query returns the inclusive minimum and maximum, or `(-1, -1)` for an empty
slot. The next input token uses the maximum plus one. [Pinned memory API](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/include/llama.h#L781-L848)

The port compacts removed rows, applies position edits to cached keys before
the next batch decode, and uses logical positions for Gemma 3's local
attention mask. Snapshots of an edited sequence retain its positions and any
pending key rotations. Restore them into a batch sequence slot.

The pinned test compares position bounds, output positions, greedy IDs and the
top 16 reference logits after each decode. The bundled stories260K fixture
exercises two interleaved sequences, holes, duplicate positions, negative
eviction and reuse of an emptied slot. Optional fixtures use Gemma 3's 512-token
attention window and Phi-3 Mini 128K's long factors. The pinned CPU probe uses
F32 keys and values and disables architecture-specific weight repacking. On
Apple M4, the probe with repacking enabled changed one Phi-3 greedy selection
after combined division and shifting. [Pinned model parameters](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/include/llama.h#L357-L365)

| Apple M4 replay | Greedy IDs matched | Maximum sampled logit error |
| --- | ---: | ---: |
| stories260K F32, CPU | 6 / 6 | 0.00000572 |
| stories260K F32, VTL Vulkan | 6 / 6 | 0.00000954 |
| stories260K F32, Metal | 6 / 6 | 0.00000763 |
| stories260K F32, OpenCL | 6 / 6 | 0.00000668 |
| Gemma 3 270M Q8_0, CPU | 2 / 2 | 2.15593 |
| Phi-3 Mini 128K Q4_K_M, CPU | 4 / 4 | 2.43613 |

```sh
python3 tests/reference/generate.py .build/port-reference/upstream .build/port-reference/build --case cache
v -prod engine/reference_test.v
LLAMA_V_CACHE_EDIT_MODELS=models v -prod engine/reference_test.v
```

## Shared batch KV cache

`model.new_shared_batch_context` takes a capacity for each sequence and a
separate total capacity for KV cells. A token with additional sequence IDs in
`BatchToken.shared_with` runs one inference step and adds one cell to the pool.
Each member can append its own suffix. [Pinned unified cache](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/include/llama.h#L421-L427)

```mermaid
flowchart LR
    A[Sequence 0] --> P[Shared prefix cells]
    B[Sequence 1] --> P
    A --> S0[Sequence 0 suffix]
    B --> S1[Sequence 1 suffix]
```

`share_sequence_range` attaches the selected cells to another sequence and
preserves its existing memberships. Repeating the same attachment is
idempotent. `copy_sequence` replaces the destination with the source's cells.
Removing a sequence's membership frees a cell when its last owner leaves.
Moving or dividing a shared cell's position affects all owners. An individual
sequence snapshot restores its own cells in the destination pool. [Pinned range copy](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/llama-kv-cache.cpp#L494-L535)

Shared inputs require matching position bounds and RoPE offsets. When member histories have
diverged within those bounds, the V API uses the history of `sequence_id`
for attention. The pinned engine selects a member by iterating an unordered
set. The comparison fixture uses shared inputs over a common history, then
compares separate continuations after range attachment, removal and position
edits. [Pinned batch membership](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/llama-batch.cpp#L228-L249)

With 16 pooled cells and two sequence capacities of 32, the stories260K
fixture matched all seven greedy IDs and cached position bounds on Apple M4.
The maximum sampled logit error was `0.00000906` on CPU, `0.00001574` on VTL
Vulkan, `0.00001097` on Metal and `0.00000525` on OpenCL. The optional Gemma 3
and Phi-3 cache fixtures also run in pooled mode on CPU. [Shared reference fixture](../tests/reference/cache-shared.json)

```sh
python3 tests/reference/generate.py .build/port-reference/upstream .build/port-reference/build --case cache-shared
v -prod engine/reference_test.v
```

## Recurrent state rollback

Set `recurrent_rollback_slots` in `ContextOptions` to reserve rollback memory
inside the context cache budget. A decode of 2 through `slots + 1` tokens
allows one suffix removal that keeps at least its first token. Batch slots
track their most recent input chunk independently. For a single context,
`rollback_recurrent(count)` takes the number of tokens to remove. For a batch
slot, `remove_sequence_range` can remove the suffix by position. [Pinned rollback rules](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/llama-memory-recurrent.cpp#L202-L265)

Qwen3.5 retains one recurrent state and the projected inputs for the following
tokens. Rollback replays the retained Gated DeltaNet inputs without running the
attention layers or matrix projections again. LFM2 restores the saved
short-convolution history directly. Speculative verification can use the same
rollback to retain an accepted prefix. The public rollback APIs discard logits
from the removed suffix. A state file contains the restored live state, and
further rollback becomes available after a new eligible decode.

The pinned probes use three slots, F32 KV, and CPU inference with weight
repacking disabled. The fixtures compare positions and logits after rollback,
and check rejection after an oversized chunk and after a completed rollback.
They also cover continued decoding in a second sequence and removal of older
attention rows while keeping the recurrent tail. [Qwen3.5 fixture](../tests/reference/cache-rollback-qwen35.json) · [LFM2 fixture](../tests/reference/cache-rollback-lfm2.json)

All four greedy IDs matched for each model and backend. The largest absolute
difference among the 16 reference logits at each output was as follows.

| Apple M4 backend | Qwen3.5-0.8B Q4_0 | LFM2-350M Q4_0 |
| --- | ---: | ---: |
| CPU | 0.34703 | 0.45023 |
| VTL Vulkan | 0.31154 | 0.45023 |
| Metal | 0.35010 | 0.45024 |
| OpenCL | 0.29956 | 0.45023 |

```sh
python3 tests/reference/generate.py .build/port-reference/upstream .build/port-reference/build \
  --case cache-rollback-qwen35 --case cache-rollback-lfm2
LLAMA_V_RECURRENT_ROLLBACK_MODELS=models v -prod engine/reference_test.v
```

## Reproduce the reference

The checked-in fixtures contain the source revision, model SHA-256, exact
prompt and context size, end-of-generation IDs and the top 16 logits at each
step. The reference runs on CPU with one thread and F32 K/V storage. The test
feeds both engines the upstream token at each step so a different sampled
token cannot change the inputs for the later comparisons.

```sh
mkdir -p .build/port-reference/upstream
git init .build/port-reference/upstream
git -C .build/port-reference/upstream fetch --depth=1 \
  https://github.com/ggml-org/llama.cpp.git 1579b02545274244eb159d204218d8dfab37baf0
git -C .build/port-reference/upstream checkout --detach FETCH_HEAD
cmake -S .build/port-reference/upstream -B .build/port-reference/build \
  -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF -DGGML_ACCELERATE=OFF \
  -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF \
  -DLLAMA_BUILD_MTMD=ON
cmake --build .build/port-reference/build --target llama llama-common mtmd --parallel
python3 tests/reference/generate.py .build/port-reference/upstream .build/port-reference/build
v -prod engine/reference_test.v
LLAMA_V_EXTENDED_PARITY=1 v -prod engine/reference_test.v
LLAMA_V_LLAMA32_PARITY=1 v -prod engine/reference_test.v
LLAMA_V_LFM2_PARITY=1 v -prod engine/reference_test.v
LLAMA_V_GEMMA3_PARITY=1 LLAMA_V_GEMMA3_LONG_PARITY=1 v -prod engine/reference_test.v
v -prod engine/sampler_reference_test.v
v -prod engine/grammar_reference_test.v
v -prod engine/embedding_reference_test.v
v -prod engine/lora_reference_test.v
LLAMA_V_EXTENDED_PARITY=1 v -prod engine/lora_reference_test.v
v -prod engine/draft_rejection_test.v
v -prod engine/ngram_draft_test.v
```

Use `--case stories` when regenerating the bundled fixture alone. For the
extended run, put the checksummed Qwen3.5-0.8B Q4_0 and Loggenix 0.12B Q8_0 GGUFs
in `models/`. The Llama 3.2 and LFM2 runs use their checksummed Q4_0 GGUFs.
[Model sources and licenses](../models/README.md)

Use `--case samplers` to regenerate the sampler fixture without loading a GGUF.
It records nine traces from the pinned CPU sampler. Equal logits use ascending
token IDs in the V stage sorts for deterministic ties. The CLI retains its
zero-temperature default, and seeded runs use the 32-bit MT19937 stream.

Use `--case grammar` to regenerate the GBNF fixture on `stories260K`. It compares
full vocabulary masks after each accepted token, covering
recursion, bounded repetition, Unicode split across tokens, whole-token rules
and EOG. The lazy cases compare activation on a token ID and on literal text
that starts inside a token and ends in the next. The V grammar rejects
malformed UTF-8 prefixes including leading bytes F5–FF, which the pinned
grammar can allow in negated character ranges.
The CLI applies eager GBNF before the other sampler stages.
[Pinned GBNF reference](https://github.com/ggml-org/llama.cpp/blob/v1.1.1/grammars/README.md)

Use `--case json-schema` to regenerate the schema fixture on `stories260K`.
It compares candidate masks and EOG for ordered objects, typed extra
properties, recursive local references, tuples, unions, anchored patterns,
string formats, constants and supported intersections. Object output lists
required properties in schema declaration order, followed by optional
properties and then extra properties. Declaring `properties` closes the
object by default. The converter warns when a pattern falls back to an
unconstrained JSON string. Invalid or empty ranges and counts above the V
grammar repetition limit report an error. [Pinned schema converter](https://github.com/ggml-org/llama.cpp/blob/v1.1.1/common/json-schema-to-grammar.cpp)

Use `--case embeddings` to regenerate the raw per-token and pooled embedding
fixture for the bundled model. Each component must pass
`0.0001 + 0.0001 × abs(reference)`. The CLI emits a JSON array with one row
per output and defaults to L2 normalization. The V API defaults to raw
embeddings.
With mean pooling and L2 normalization, the maximum CPU–Vulkan difference
on Apple M4 was `9.0e-8` for `stories260K` and `2.27e-7` for
`Qwen3.5-0.8B Q4_0`.
For the same Qwen input on CPU, the raw token embeddings differed from the
pinned Q4_0 reference by up to `5.8462`, with cosine similarity `0.9892`
across the recorded rows. Using identical dequantized F32 weights in both
engines reduced the maximum difference to `0.000124`. All 4,096 components
in that run met the bundled model's comparison tolerance.

### EmbeddingGemma 300M

The encoder evaluates all tokens together using bidirectional attention. Every
sixth layer of the published Q8_0 model attends across the full sequence. Other
layers use symmetric local attention and separate RoPE frequencies. The two
dense embedding projections run after pooling. `Model.embed` evaluates an
independent sequence, and `--embedding` exposes it in the CLI.
[Pinned encoder graph](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/models/gemma-embedding.cpp) · [Model download](../models/README.md#download-and-run)

Both replays match all prompt and end-of-generation IDs. The second replay
shortens the local window from 512 to 4 so the five input tokens cross the
symmetric window boundary in both directions. The figures compare every
component of the 768-dimensional vectors from `none`, `mean`, `cls` and `last`
pooling before L2 normalization.
[Published window](../tests/reference/embeddinggemma.json) · [Shortened window](../tests/reference/embeddinggemma-swa4.json)

| Apple M4 backend | Minimum cosine, window 512 | Minimum cosine, window 4 | Maximum relative L2 error across both |
| --- | ---: | ---: | ---: |
| CPU | 0.999406 | 0.999531 | 3.45% |
| Vulkan (MoltenVK) | 0.999483 | 0.999470 | 3.36% |
| Metal | 0.999507 | 0.999403 | 3.47% |
| OpenCL | 0.999406 | 0.999531 | 3.45% |

Download the published GGUF before generating both fixtures. The generator
derives the shortened-window GGUF locally. Windows CI checks CUDA compilation.
NVIDIA device inference is pending.

```sh
reference=.build/port-reference
python3 tests/reference/generate.py "$reference/upstream" "$reference/build" --models models \
  --case embeddinggemma --case embeddinggemma-swa4
LLAMA_V_EMBEDDING_GEMMA_MODELS=models v -prod test engine/embedding_reference_test.v
```

Apple BLAS in the pinned CPU build uses F32 activations for projections with
at least 32 token rows. The V encoder uses F32 activations for its Q8_0
projections at the same threshold on macOS CPU. The 605-token case crosses the
published model's local window and matches every token ID. The relative L2
error after mean pooling fell from 7.17% to 0.0502%, with cosine similarity
0.99999987 on Apple M4. The same repeated phrase yielded relative errors of
6.69% at 30 tokens and 0.57% at 32 tokens. The short quantized path still shows
prompt-dependent differences. Long-input GPU parity is pending.
[Pinned BLAS backend](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/ggml/src/ggml-blas/ggml-blas.cpp) · [605-token Apple CPU replay](../tests/reference/embeddinggemma-long.json)

Regenerate the long fixture with the pinned macOS build using Apple BLAS.

```sh
python3 tests/reference/generate.py "$reference/upstream" "$reference/build" --models models \
  --case embeddinggemma-long
LLAMA_V_EMBEDDING_GEMMA_MODELS=models LLAMA_V_EMBEDDING_GEMMA_LONG=1 \
  v -prod test engine/embedding_reference_test.v
```

### EmbeddingGemma 2 text encoder

The public Q8_0 text GGUF uses 256-dimensional attention heads and two KV
heads in local layers. Global layers use 512-dimensional heads and one KV
head. The encoder uses symmetric local attention, value RMS normalization,
per-layer input projections with a GELU gate, and a 768-dimensional output
projection before pooling. Its tokenizer runs BPE on raw UTF-8 and preserves
newline runs and byte fallback.
[Pinned encoder graph](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/models/gemma-embedding2.cpp) · [Model download](../models/README.md#download-and-run)

The 14-token replays match the input and end-of-generation IDs exactly. The
second replay changes the local window from 1,024 to 4. It exposes larger
per-token numerical differences in Q8_0. The table reports the worst
relative L2 error over all rows and pooling modes, alongside the mean-pooled
error. These measurements use raw output vectors on Apple M4.
[Published window](../tests/reference/embeddinggemma2.json) · [Shortened window](../tests/reference/embeddinggemma2-swa4.json)

| Backend | Published window, worst row | Published window, mean | Shortened window, worst row | Shortened window, mean |
| --- | ---: | ---: | ---: | ---: |
| CPU | 6.26% | 1.11% | 18.56% | 1.45% |
| Vulkan (MoltenVK) | 6.09% | 1.19% | 15.82% | 1.41% |
| Metal | 8.50% | 1.15% | 21.65% | 1.66% |
| OpenCL | 6.26% | 1.11% | 18.56% | 1.45% |

With 605 tokens and F32 activations on Apple M4 CPU, the mean-pooled relative
error is 0.0207% for the published window and 0.0102% for the shortened window.
Long-input GPU parity for the text fixtures is pending.
[Published window, Apple CPU](../tests/reference/embeddinggemma2-long.json) · [Shortened window, Apple CPU](../tests/reference/embeddinggemma2-swa4-long.json)

```sh
reference=.build/port-reference
python3 tests/reference/generate.py "$reference/upstream" "$reference/build" --models models \
  --case embeddinggemma2 --case embeddinggemma2-swa4
LLAMA_V_EMBEDDING_GEMMA2_MODELS=models v -prod test engine/embedding_reference_test.v
```

Regenerate the two 605-token fixtures with the pinned macOS Apple BLAS build.

```sh
python3 tests/reference/generate.py "$reference/upstream" "$reference/build" --models models \
  --case embeddinggemma2-long --case embeddinggemma2-swa4-long
LLAMA_V_EMBEDDING_GEMMA2_MODELS=models LLAMA_V_EMBEDDING_GEMMA_LONG=1 \
  v -prod test engine/embedding_reference_test.v
```

### EmbeddingGemma 2 image encoder

The published Q8_0 projector contains both vision and audio tensors. The
vision path resizes RGB images to align with the 3 × 3 pooling grid, applies
separate position embeddings and rotary coordinates for each image axis, and
projects the pooled patches to 512-dimensional rows. The bidirectional text
encoder reads the projected rows alongside the text and returns a
768-dimensional mean-pooled embedding.
[Pinned vision graph](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/tools/mtmd/models/gemma4v.cpp)

The fixture checks a cat image and a prompt that interleaves Japanese and
English text with the cat image and a generated RGB pattern. The cases use
85 and 171 sequence positions. The test hashes the model files and image,
compares text tokens, end-of-generation IDs and positions exactly, and
compares every projected component and the raw pooled vectors. The relative
L2 test limits are 10% for the projected rows and 5% for pooled output.
[Reference fixture](../tests/reference/embeddinggemma2-vision.json)

| Backend on Apple M4 | Worst image projection error | Worst pooled embedding error |
| --- | ---: | ---: |
| CPU | 2.91% | 1.77% |
| Vulkan (MoltenVK) | 3.24% | 2.20% |
| Metal | 3.06% | 2.27% |
| OpenCL | 3.37% | 2.31% |

Place both EmbeddingGemma 2 GGUFs and `91_cat.png` in `models/`. The pinned
cat image is also used by the TinyGemma3 example. Regenerate the fixture with
the pinned macOS Apple BLAS build. [Model and image downloads](../models/README.md#download-and-run)

```sh
reference=.build/port-reference
python3 tests/reference/generate.py "$reference/upstream" "$reference/build" --models models \
  --case embeddinggemma2-vision
LLAMA_V_EMBEDDING_GEMMA2_VISION_MODELS=models v -prod test media_cli_test.v
LLAMA_V_EMBEDDING_GEMMA2_VISION_MODELS=models LLAMA_V_EMBEDDING_GEMMA2_VISION_BACKEND=vulkan \
  v -prod -d vulkan test media_cli_test.v
```

### EmbeddingGemma 2 audio encoder

The audio projector reads the audio weights from the same Q8_0 GGUF. It
processes mono 16 kHz clips in independent 30-second segments. The frontend
uses a 20 ms Hann window, 10 ms frame steps and HTK log-mel magnitudes. Two
stride-2 convolutions reduce the frame count, then the Conformer layers apply
clipped linear projections, local causal attention with relative position
embeddings and a depthwise convolution. The final audio rows have 512
components and pass through the same bidirectional embedding encoder as text.
[Pinned audio graph](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/tools/mtmd/models/gemma4a.cpp)

The replay uses the public speech sample and a prompt that interleaves
generated PCM and speech with Japanese and English text. The cases use 279
and 308 positions. The test compares input IDs, end-of-generation IDs, and
positions exactly. It also compares every projected component and the raw
mean-pooled vector, with relative L2 limits of 10% and 6%, respectively.
[Reference fixture](../tests/reference/embeddinggemma2-audio.json)

| Backend on Apple M4 | Worst audio projection error | Worst pooled embedding error |
| --- | ---: | ---: |
| CPU | 2.81% | 1.18% |
| Vulkan (MoltenVK) | 3.14% | 1.19% |
| Metal | 3.46% | 1.26% |
| OpenCL | 2.74% | 1.23% |

A separate CPU comparison used a 30.2-second generated WAV to exercise the
segment boundary. Both engines produced segments of 750 and 5 projected audio
rows. The pooled embedding had 3.48% relative L2 error over 759 sequence positions.

Place the published EmbeddingGemma 2 GGUFs and `jfk.wav` in `models/`.
The Qwen3-ASR example uses the same speech sample. Regenerate the reference
with the pinned macOS Apple BLAS build. [Model and audio downloads](../models/README.md#download-and-run)

```sh
reference=.build/port-reference
python3 tests/reference/generate.py "$reference/upstream" "$reference/build" --models models \
  --case embeddinggemma2-audio
LLAMA_V_EMBEDDING_GEMMA2_AUDIO_MODELS=models v -prod test media_cli_test.v
LLAMA_V_EMBEDDING_GEMMA2_AUDIO_MODELS=models LLAMA_V_EMBEDDING_GEMMA2_AUDIO_BACKEND=metal \
  v -prod -d metal test media_cli_test.v
```

### EmbeddingGemma 2 audio streaming

`Model.open_audio_stream` opens an independent Gemma 4 audio encoder stream.
Push finite mono 16 kHz PCM and call `step` to collect projected rows. The
default step interval of 320 ms rounds up to a 480 ms attention block.
`flush(false)` queues complete rows at a pause. `flush(true)` ends input and
allows a partial row. The stream emits the start and end delimiter token
IDs and their raw embedding rows once. Its encoder state resets at every
30-second boundary. Collect the `AudioEmbedding` batches with `append` for
use in a media prompt. The CLI's `--audio-stream` takes files and pools
after processing the prompt. [Pinned streaming API](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/tools/mtmd/mtmd.h)

The pinned replay checks the emitted row count at every step, the flush
targets, both delimiter IDs, and EOF. It compares all 277 projected and
delimiter rows for the speech input, seven rows from the 30-second boundary
through EOF for repeated speech, and both delimiter rows for empty input.
[Reference fixture](../tests/reference/embeddinggemma2-audio-stream.json)

| Backend on Apple M4 | Speech relative L2 | Segment boundary relative L2 |
| --- | ---: | ---: |
| CPU | 1.67% | 1.13% |
| Vulkan (MoltenVK) | 2.01% | 1.24% |
| Metal | 2.05% | 1.17% |
| OpenCL | 1.65% | 1.08% |

The empty input's delimiter embeddings matched exactly on all four backends.

```sh
reference=.build/port-reference
python3 tests/reference/generate.py "$reference/upstream" "$reference/build" --models models \
  --case embeddinggemma2-audio-stream
LLAMA_V_EMBEDDING_GEMMA2_AUDIO_STREAM_MODELS=models v -prod test media_cli_test.v
LLAMA_V_EMBEDDING_GEMMA2_AUDIO_STREAM_MODELS=models LLAMA_V_EMBEDDING_GEMMA2_AUDIO_STREAM_BACKEND=metal \
  v -prod -d metal test media_cli_test.v
```

### EmbeddingGemma 2 mixed media

Each `<__media__>` marker inserts one projected input with its own image or
audio delimiters. The bidirectional encoder evaluates the combined sequence
in one pass before pooling. The CLI checks the marker count before opening
either projector, then releases each projector after encoding its inputs.

The two reference prompts use a cat image, a speech recording and text.
One puts the image before the recording with text between them and uses 369
positions. The other starts with the recording and image in adjacent slots
and uses 365 positions. The fixture reuses the standalone image and audio
projection files and records exact text and end-of-generation IDs, position
counts and raw pooled vectors for both orders. The test limits relative L2
error to 10% for projected rows and 6% for pooled vectors.
[Mixed-media fixture](../tests/reference/embeddinggemma2-mixed.json)

| Backend on Apple M4 | Worst projection error | Worst pooled embedding error |
| --- | ---: | ---: |
| CPU | 2.81% | 1.34% |
| Vulkan (MoltenVK) | 3.14% | 1.52% |
| Metal | 3.05% | 1.72% |
| OpenCL | 2.95% | 1.49% |

Use the published EmbeddingGemma 2 GGUFs, `91_cat.png` and `jfk.wav`.
Regenerate with the pinned macOS Apple BLAS build.
[Model and media downloads](../models/README.md#download-and-run)

```sh
reference=.build/port-reference
python3 tests/reference/generate.py "$reference/upstream" "$reference/build" --models models \
  --case embeddinggemma2-mixed
LLAMA_V_EMBEDDING_GEMMA2_MIXED_MODELS=models v -prod test media_cli_test.v
LLAMA_V_EMBEDDING_GEMMA2_MIXED_MODELS=models LLAMA_V_EMBEDDING_GEMMA2_MIXED_BACKEND=metal \
  v -prod -d metal test media_cli_test.v
```

### EmbeddingGemma 2 video embeddings

The CLI uses FFprobe to identify the source frame rate and display geometry,
and FFmpeg to sample RGB frames. V projects the frames with the same Gemma 4
vision encoder used for images. One video prompt marker expands to the pinned
video prefix, individually delimited frame rows and timestamp labels. Callers
can supply their own projected frames through `new_video_embedding`.
[Pinned video helper](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/tools/mtmd/mtmd-helper.cpp)

The generated one-second YUV fixture exercises the default four-frame
sequence at 346 positions and a 2 fps sequence with a 250 ms timestamp
interval at 187 positions. Checks compare token IDs, end-of-generation IDs,
frame order, projected components and the raw pooled vector. The test limits
relative L2 error to 10% for projected rows and 6% for pooled vectors.
[Video fixture](../tests/reference/embeddinggemma2-video.json)

| Backend on Apple M4 | Worst frame projection error | Worst pooled embedding error |
| --- | ---: | ---: |
| CPU | 2.35% | 1.61% |
| Vulkan (MoltenVK) | 2.54% | 1.66% |
| Metal | 2.66% | 1.51% |
| OpenCL | 2.53% | 1.55% |

Separate Apple M4 CPU checks exercised MP4 decoding and a prompt combining
sampled video with a speech recording. Their pooled relative L2 errors were
1.37% and 1.14%, respectively.

Regenerate with a pinned macOS Apple BLAS build that enables `MTMD_VIDEO`,
and run with the published EmbeddingGemma 2 GGUFs and FFmpeg on `PATH`.
[Model downloads](../models/README.md#download-and-run)

```sh
reference=.build/port-reference
python3 tests/reference/generate.py "$reference/upstream" "$reference/build" --models models \
  --case embeddinggemma2-video
LLAMA_V_EMBEDDING_GEMMA2_VIDEO_MODELS=models v -prod test media_cli_test.v
LLAMA_V_EMBEDDING_GEMMA2_VIDEO_MODELS=models LLAMA_V_EMBEDDING_GEMMA2_VIDEO_BACKEND=metal \
  v -prod -d metal test media_cli_test.v
```

### LoRA and control vectors

Use `--case lora` and `--case lora-moe` to regenerate the synthetic adapters and
their reference logits. The tests replay fixed tokens through the bundled
`stories260K` F32 model and the optional Loggenix Q8_0 MoE. The bundled case
compares the full vocabulary with a maximum absolute error of `0.003`; the
MoE case samples every 149th logit with a maximum absolute error of `0.20`.
Both cases can run on Apple Silicon Vulkan using `LLAMA_V_LORA_VULKAN=1`
and a Vulkan build. The tests also check that snapshots require the original
adapter selection and scales.
The bundled fixture also switches adapters between decode calls and compares
aLoRA prompt processing to partitioned reference decode calls. The CLI scans
the prompt for the last complete invocation sequence and applies the adapter
from its first token. Adapters with no matching invocation are inactive
throughout that request.
For a `stories260K` variant with tied token embeddings and output weights,
the pinned graph aborted when applying the token embedding adapter directly.
Using the same update merged into the F32 weight as the reference gave a
maximum absolute logit difference of `0.00000334` on the V CPU path.
[Pinned LoRA loader](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/llama-adapter.cpp)

Use `--case control-vector` to regenerate two synthetic GGUF control vectors
and the pinned output. The reference combines positive and negative scales,
restricts them to one block, and enables and disables them with a populated
cache. The loader accepts file indices 1 through the model layer count. The
inference graph applies directions at block indices 1 through the layer count
minus 1, including the last block. Tests compare 256 logits per frame on
`stories260K` with a maximum absolute error of `0.003`. Native snapshots
validate the merged control directions on restore.
[Pinned control-vector loader](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/common/common.cpp#L2005)

The `Context.verify_draft` API verifies caller-supplied token IDs after prompt
prefill. `DraftContext.step` proposes with a second model and synchronizes
both contexts, and the CLI exposes it through `--model-draft`. Tokenizer type,
automatic BOS and shared token text from ID 5 onward must match. Vocabulary
sizes may differ by up to 128 IDs. Drafting stops if the target emits an ID
outside the draft vocabulary or the draft context fills up. Target batch
evaluation still projects the tokens one at a time.
[Pinned speculative example](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/examples/speculative-simple/speculative-simple.cpp)

The local F32 `stories260K` target and a Q5_0 draft produced the same greedy
continuation as the pinned example at the same token count. The example
emitted 29 tokens with `-n 24`; the V CLI keeps its output cap at 24.
The released `stories15M` and `stories42M` GGUFs checked here differ at
token ID 30143 and fail the shared vocabulary check. The bundled model
and its Q5_0 conversion, and the base and Instruct SmolLM2-135M GGUFs,
passed it.

`--spec-draft-sampling probabilistic` samples from the draft's top ten
candidates at the target temperature. Target verification accepts with
probability `min(1, p/q)` and samples the positive residual `max(0, p-q)`
after rejection. Use `--case draft-rejection` to regenerate the pinned
acceptance and residual-draw trace. The test checks all 24 recorded trials against
`llama-common` and compares the target distribution with 12,000
deterministic trials. The V verifier applies grammar before sampling and
updates Mirostat from the committed token. The pinned rejection helper can
update Mirostat from its provisional target sample.
[Pinned rejection verifier](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/common/sampling.cpp)

Use `--case ngram-simple` to regenerate the history lookup fixture. It
checks the most recent match, history boundaries and whether enough
tokens follow the match. `ngram-simple` can run alone or ahead of a
separate draft model as a fallback.
[Pinned n-gram lookup](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/common/ngram-map.cpp)

Use `--case ngram-map` to regenerate the indexed lookup fixture. The test
compares both modes with the pinned implementation across hash collisions,
acceptance feedback, competing continuations, and changes to the prompt
boundary. The CLI tries the selected history methods in the pinned order
`ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod`, `ngram-cache`,
and then the draft GGUF. Use `--case ngram-mod` to regenerate the fixture covering chained
lookups, collision replacement, incremental indexing and low acceptance.
The two-sequence fixture compares shared lookups and index resets with
independent acceptance feedback for each sequence.

Use `--case ngram-cache` to regenerate the context, dynamic and static lookup
fixtures and the serialized counts saved by the pinned engine. The V port
compares counts independently of record order. For equal candidate scores it
uses the lower token ID. The upstream choice follows C++ hash-map iteration
order. V skips suffix orders longer than the available history.
[Pinned cache implementation](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/common/ngram-cache.cpp)

Use `--case dry --case dry-bpe` to regenerate DRY fixtures from stories260K
and Qwen3.5-0.8B. They compare fixed-history logits and greedy IDs for
repetition windows and single- and multi-token sequence breakers. Set
`LLAMA_V_EXTENDED_PARITY=1` to include the Qwen3.5 fixture when testing.
[Pinned DRY sampler](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/llama-sampler.cpp#L3288)

Use `--case adaptive` to regenerate the adaptive-p fixture. It checks seeded
selections, transformed probabilities, masked candidates and feedback when
the accepted token differs from the sampler's proposal. V preserves the
Apple Silicon reference's random draw for a single-candidate selection.
[Pinned adaptive-p sampler](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/llama-sampler.cpp#L3723)

Use `--case infill --case infill-bpe` to regenerate the infill fixtures.
They compare EOG filtering, prefix-pair merges, both confidence thresholds,
the fallback token and seeded selection. If GGUF omits the EOT ID, V
uses the lowest matching marker ID before falling back to EOS. The pinned
implementation discovers fallback markers in C++ hash-map order.
[Pinned infill sampler](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/llama-sampler.cpp#L4062)

Use `--case infill-coder` and `LLAMA_V_CODER_PARITY=1` to regenerate and replay
the Qwen2.5-Coder-0.5B Q4_0 completion. The test checks prompt tokens, the four
infill tokens that produce `return a + b`, and the following EOG token.
[Model download](../models/README.md#download-and-run)

### TinyGemma3 vision comparison

The CPU reference uses pinned `libllama` and `libmtmd` with F32 K/V
storage. Download the two GGUFs and the `91_cat.png` and `11_truck.png`
inputs from the fixed TinyGemma3 revision. The generator creates the
non-square RGB pattern used in the second case. [Pinned downloads](https://huggingface.co/ggml-org-dev/tinygemma3-GGUF/tree/c2b2bd4f9472312bc448f29abeeb3af76ec00df5)

```sh
python3 tests/reference/generate.py .build/port-reference/upstream .build/port-reference/build \
  --case vision --vision-models models
LLAMA_V_VISION_MODELS=models v -prod media_cli_test.v
```

Each image is resized with the pinned aspect-preserving bilinear filter,
normalized, encoded by SigLIP and projected to decoder width. The decoder
uses bidirectional attention within each image block and retains the
resulting K/V entries for later text. The reference checks 273 decoder
positions in the single-image case and 535 in the two-image case. A
snapshot test checks that inference can resume after an image prompt.

| Apple M4 backend | Maximum projected-value error | Maximum sampled logit error | Greedy IDs matched |
| --- | ---: | ---: | ---: |
| CPU | 0.01442 | 0.06413 | 8/8 |
| VTL Vulkan | 0.01449 | 0.06051 | 8/8 |
| Metal | 0.01234 | 0.11505 | 8/8 |
| OpenCL | 0.01442 | 0.06234 | 8/8 |

With a matching GPU build, set `LLAMA_V_VISION_BACKEND` to `vulkan`, `metal`,
or `opencl` to run the same comparison on the device.

### Qwen3-VL-2B image comparison

The fixture uses the official Q4_K_M decoder, the Q8_0 vision projector and
the TinyGemma3 cat image. The generator also creates a 192 × 128 patterned
image for the two-image case. Both cases use pinned CPU `libmtmd` with an
F32 K/V cache. [Downloads and checksums](../models/README.md#download-and-run)

```sh
python3 tests/reference/generate.py .build/port-reference/upstream .build/port-reference/build \
  --case qwen3vl-vision --qwen3vl-models models
LLAMA_V_QWEN3VL_MODELS=models v -prod media_cli_test.v
```

The test compares the text tokens and EOG IDs, the full projected rows
including the three DeepStack branches, the next M-RoPE position and the top
16 reference logits across 20 fixed-sequence steps. The single-image and
two-image prompts occupy 24 and 58 cache slots and advance the rotary cursor
by 18 and 34 positions, respectively. A snapshot round trip checks that the
decoder restores this offset and resumes with the same logits.

| Apple M4 backend | Images | Maximum projected error | Relative projection RMS | Maximum sampled logit error | Greedy IDs matched |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 1 | 0.14535 | 1.71% | 1.06146 | 12/12 |
| CPU | 2 | 1.63969 | 6.92% | 2.19590 | 8/8 |
| VTL Vulkan | 1 | 0.16532 | 1.79% | 0.91022 | 12/12 |
| VTL Vulkan | 2 | 1.15051 | 6.07% | 1.35437 | 7/8 |
| Metal | 1 | 0.16131 | 1.77% | 1.31479 | 12/12 |
| Metal | 2 | 1.82831 | 6.62% | 1.45136 | 7/8 |
| OpenCL | 1 | 0.17709 | 1.84% | 0.86144 | 12/12 |
| OpenCL | 2 | 1.20447 | 6.54% | 1.89929 | 8/8 |

On the final step of the two-image case, the pinned CPU reference chose
token 576 over token 3070 by 0.396 logits. Vulkan and Metal reversed that pair.
The test accepts that final top-two reversal only when both margins are
under 0.5.

For the device comparison, build with the matching backend and set
`LLAMA_V_QWEN3VL_BACKEND` to `vulkan`, `metal`, or `opencl`. This fixture exercises
still images and the causal decoder.

### Qwen3-ASR text decoder comparison

Place `Qwen3-ASR-0.6B-Q8_0.gguf` from the pinned Apache-2.0 revision in
`models/`. The fixture checks text tokenization, EOG IDs and four replay
steps with the model's `<asr_text>` delimiter. [Pinned download](https://huggingface.co/ggml-org/Qwen3-ASR-0.6B-GGUF/tree/b98bf4381df3b400b929dcaff0dc83b6dafe221b)

```sh
python3 tests/reference/generate.py .build/port-reference/upstream .build/port-reference/build \
  --case qwen3-asr-text --models models
LLAMA_V_ASR_MODELS=models v -prod test engine/reference_test.v
```

On Apple M4, the prompt and EOG IDs matched on all tested backends. The test
allows a maximum absolute logit error of 0.65. On the same fixture, disabling
llama.cpp's additional CPU buffers changed sampled logits by up to 0.359,
with the same greedy IDs.

| Apple M4 backend | Maximum sampled logit error | Greedy IDs matched |
| --- | ---: | ---: |
| CPU | 0.51122 | 4/4 |
| VTL Vulkan | 0.44007 | 4/4 |
| Metal | 0.48172 | 4/4 |
| OpenCL | 0.36080 | 4/4 |

### Qwen3-ASR audio comparison

Download the Q8_0 model, its projector, and the 11-second `jfk.wav` from
the pinned sources. The generator verifies all three SHA-256 checksums and
uses CPU `libmtmd` with F32 K/V storage in the decoder. [Downloads](../models/README.md#download-and-run)

```sh
python3 tests/reference/generate.py .build/port-reference/upstream .build/port-reference/build \
  --case audio --audio-models models
LLAMA_V_ASR_MODELS=models v -prod media_cli_test.v
```

The V front end computes a 128-bin log-mel spectrogram and uses 800-frame
encoder windows. The sample crosses a window boundary, producing 104 and 39
projected rows and 158 positions in total with the prompt text. The test
checks every projected value, all text and EOG IDs, and the top 16 reference
logits at each of 30 steps through the end of the transcription. It also
checks saved-context continuation on CPU.

| Apple M4 backend | Maximum projected-value error | Maximum sampled logit error | Greedy IDs matched |
| --- | ---: | ---: | ---: |
| CPU | 0.01079 | 0.56764 | 30/30 |
| VTL Vulkan | 0.02710 | 0.60428 | 30/30 |
| Metal | 0.00932 | 0.88110 | 30/30 |
| OpenCL | 0.02525 | 0.62945 | 30/30 |

Set `LLAMA_V_ASR_BACKEND` to `vulkan`, `metal`, or `opencl` with a matching build.
Audio decoding, channel mixing, resampling, the spectrogram and convolution
run on CPU. The selected backend runs the audio encoder and text decoder
matrix-vector projections.

The V WAV decoder supports little-endian RIFF/WAVE with integer PCM (8, 16,
24, and 32 bit), IEEE float (32 and 64 bit), and G.711 A-law and μ-law. It
also reads the corresponding WAVEFORMATEXTENSIBLE subtypes. It averages
channels and uses linear interpolation with a fourth-order low-pass filter
to produce mono 16 kHz. Golden waveform tests compare every sample at
8, 11.025, 16, 44.1, and 48 kHz, including all 256 codes of each G.711 encoding.
The decoder also handles mono and stereo 4-bit Microsoft and IMA ADPCM.
[Pinned audio loader](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/tools/mtmd/mtmd-helper.cpp#L294) · [WAV waveform fixtures](../tests/reference/wav.json)

The 48 kHz ASR fixture recodes `jfk.wav` as stereo 24-bit WAVEFORMATEXTENSIBLE.
It checks the resampled input through the audio projector and transcription
decoder. The derived clip has SHA-256
`6c4d9a87e81d7d4a033898ef7479753fa66b6071aaa9051ed729e82ad52f7a54`.

```sh
python3 tests/reference/wav_fixtures.py models/jfk.wav models/jfk-48k.wav
python3 tests/reference/generate.py .build/port-reference/upstream .build/port-reference/build \
  --case wav --case audio-resampled --audio-models models
LLAMA_V_ASR_RESAMPLED_MODELS=models v -prod media_cli_test.v
```

All four Apple M4 runs matched the prompt tokens and the 30 greedy tokens
through EOG. The 48 kHz fixture allows a sampled logit error of 1.6 on OpenCL
and 1.1 on the other backends. Disabling additional CPU buffers in the pinned
engine changed the shared top-16 logits by up to 0.69617 while preserving all
30 greedy tokens. The regular CI runs the smaller waveform fixtures without
the optional Qwen3-ASR model files.

| Apple M4 backend | Maximum projected-value error | Maximum sampled logit error | Greedy IDs matched |
| --- | ---: | ---: | ---: |
| CPU | 0.02818 | 0.83622 | 30/30 |
| VTL Vulkan | 0.02041 | 0.91397 | 30/30 |
| Metal | 0.03052 | 0.75386 | 30/30 |
| OpenCL | 0.02933 | 1.53542 | 30/30 |

#### Native FLAC

The V decoder handles fixed and variable block sizes, constant and verbatim
subframes, both predictors, both Rice parameter widths, escaped partitions,
and the three stereo decorrelation modes. It checks frame CRCs and enforces
the same decoded sample budget as WAV. Waveform fixtures compare every sample
with pinned miniaudio and run in the regular CI. [FLAC specification](https://www.rfc-editor.org/rfc/rfc9639.html) · [FLAC waveform fixtures](../tests/reference/flac.json)

The pinned CPU reference produced byte-identical projected rows and the same
logits through EOG when fed the 48 kHz clip as WAV and as FLAC. The V test
checks that the two inputs decode to identical mono samples before reusing
the 48 kHz transcription reference. CPU, VTL Vulkan, Metal, and OpenCL on
Apple M4 reproduced the WAV results in the table above. With `flac` 1.5.0,
the command below produced the encoded fixture with SHA-256
`b8a57cded97a4e65f439a1ca7bfbde35c5b096499beaea26ab2d9540ea494aeb`.

```sh
flac --verify --no-padding --no-seektable -o models/jfk-48k.flac models/jfk-48k.wav
python3 tests/reference/generate.py .build/port-reference/upstream .build/port-reference/build --case flac
LLAMA_V_ASR_FLAC_MODELS=models v -prod media_cli_test.v
```

#### WAV ADPCM

The waveform fixtures cover both codecs in mono and stereo, including short
final blocks, resampling, and IMA ADPCM in WAVEFORMATEXTENSIBLE. The V
decoder uses a nonzero Microsoft ADPCM sample count from the `fact` chunk
and computes the IMA ADPCM count from its blocks, matching the
pinned RIFF decoder. Microsoft ADPCM files with an explicit custom
coefficient table use that table in V. The pinned decoder uses the seven
standard coefficient pairs. [WAV waveform fixtures](../tests/reference/wav.json) · [WAVEFORMATEX](https://learn.microsoft.com/en-us/windows/win32/api/mmreg/ns-mmreg-waveformatex)

The Qwen3-ASR reference covers both 16 kHz encodings of `jfk.wav`.
The V and pinned decoders produced byte-identical mono F32 samples for
both inputs, with 177,567 frames for IMA and 176,000 for Microsoft ADPCM.
The corresponding 48 kHz stereo encodings differed by at most
`3 × 10⁻⁸` per sample after resampling. Every Apple M4 backend matched the
30 greedy tokens through EOG for each 16 kHz fixture.

| Apple M4 backend | Maximum projected-value error, both clips | Maximum sampled logit error, IMA | Maximum sampled logit error, Microsoft |
| --- | ---: | ---: | ---: |
| CPU | 0.02236 | 0.80602 | 0.80569 |
| VTL Vulkan | 0.00834 | 0.89730 | 0.54996 |
| Metal | 0.01378 | 1.04607 | 0.67916 |
| OpenCL | 0.01196 | 1.06610 | 0.90810 |

FFmpeg 9.0.2 generated the files below. The reference generator verifies
their SHA-256 checksums along with both GGUFs and the original WAV.

```sh
for codec in adpcm_ima_wav adpcm_ms; do
  ffmpeg -i models/jfk.wav -fflags +bitexact -flags:a +bitexact \
    -c:a "$codec" "models/jfk-$codec.wav"
done
python3 tests/reference/generate.py .build/port-reference/upstream .build/port-reference/build \
  --case wav --case audio-adpcm --audio-models models
LLAMA_V_ASR_ADPCM_MODELS=models v -prod media_cli_test.v
```

#### MP3

The V decoder implements MPEG-1, MPEG-2, and MPEG-2.5 Layer III. It reads
mono and stereo frames, including CBR, VBR, and free-format streams. It
uses Xing/Info frame counts and encoder delay and padding for gapless
output. Frame parsing, the bit reservoir, Huffman decoding, and the
synthesis filters run in V. [Pinned dr_mp3 implementation](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/vendor/miniaudio/miniaudio.h#L93721) · [MP3 waveform fixtures](../tests/reference/mp3.json)

The regular CI compares short waveform fixtures with pinned miniaudio.
The optional Qwen3-ASR test uses 16 kHz mono CBR and 48 kHz stereo VBR
versions of `jfk.wav`. FFmpeg 9.0.2 and its libmp3lame encoder produced
the SHA-256-checked inputs.

On Apple M4, the decoders produced 176,000 and 176,001 mono 16 kHz
samples respectively. The maximum absolute sample difference was 0.000031.
All four backends matched the prompt and the 30 greedy tokens through
EOG for each clip. The 48 kHz MP3 fixture allows a projected-value error
of 0.075. Feeding the pinned miniaudio PCM into the V projector still
produced a maximum projected-value error of 0.06834 on Apple M4 CPU.

| Apple M4 backend | Maximum projected-value error, 16/48 kHz | Maximum sampled logit error, 16/48 kHz |
| --- | ---: | ---: |
| CPU | 0.01893 / 0.06241 | 0.54738 / 0.54147 |
| VTL Vulkan | 0.01532 / 0.02369 | 0.96854 / 0.74636 |
| Metal | 0.00986 / 0.06498 | 0.65018 / 0.80369 |
| OpenCL | 0.02185 / 0.01335 | 0.81764 / 0.83264 |

```sh
python3 tests/reference/wav_fixtures.py models/jfk.wav models/jfk-48k.wav
ffmpeg -i models/jfk.wav -fflags +bitexact -flags:a +bitexact \
  -c:a libmp3lame -b:a 48k models/jfk-16k.mp3
ffmpeg -i models/jfk-48k.wav -fflags +bitexact -flags:a +bitexact \
  -c:a libmp3lame -q:a 4 models/jfk-48k.mp3
python3 tests/reference/generate.py .build/port-reference/upstream .build/port-reference/build \
  --case mp3 --case audio-mp3 --audio-models models
LLAMA_V_ASR_MP3_MODELS=models v -prod media_cli_test.v
```

#### MPEG Audio Layers I and II

The raw MPEG audio decoder implements MPEG-1 and MPEG-2 Layers I and II.
The CI fixtures cover mono, stereo, joint stereo, Layer II allocation
profiles, grouped quantizers, and scalefactor reuse. The V API
`engine.decode_audio_mpeg` accepts all three layers. [Layer II syntax](https://www.etsi.org/deliver/etsi_ts/103400_103499/103466/01.01.01_60/ts_103466v010101p.pdf#page=32) · [Waveform fixtures](../tests/reference/mpeg.json)

The Qwen3-ASR test uses two 48 kHz mono versions of `jfk.wav`. FFmpeg
9.0.2 encodes the Layer II source, and the fixture generator requantizes
its subband samples into Layer I. The V and pinned decoders both
produced 176,257 samples at 16 kHz for each clip on Apple M4. The maximum
absolute sample difference was 0.000012. All four backends matched the
prompt tokens and the 30 greedy tokens through EOG for each clip.

| Apple M4 backend | Maximum projected-value error, Layer I / II | Maximum sampled logit error, Layer I / II |
| --- | ---: | ---: |
| CPU | 0.02001 / 0.03651 | 0.58307 / 0.72984 |
| VTL Vulkan | 0.01731 / 0.01168 | 0.62116 / 0.72055 |
| Metal | 0.02147 / 0.01159 | 0.61688 / 0.62368 |
| OpenCL | 0.01029 / 0.01181 | 0.82315 / 0.61955 |

```sh
ffmpeg -i models/jfk.wav -ar 48000 -ac 1 -fflags +bitexact -flags:a +bitexact \
  -c:a mp2 -b:a 128k models/jfk-48k.mp2
python3 tests/reference/mpeg_layer12_fixtures.py models/jfk-48k.mp2 models/jfk-48k.mp1
python3 tests/reference/generate.py .build/port-reference/upstream .build/port-reference/build \
  --case mpeg --case audio-mpeg --audio-models models
LLAMA_V_ASR_MPEG_MODELS=models v -prod media_cli_test.v
```

## Baseline observations

| Model | Prompt IDs | Greedy IDs on the fixed sequence | Remaining differences on Apple M4 CPU |
| --- | --- | --- | --- |
| stories260K F32 | Exact | 8/8 | EOG exact. All sampled top logits pass `0.001 + 0.001 × abs(reference)`. |
| Qwen3.5-0.8B Q4_0 | Exact | 4/4 | EOG exact. Maximum observed logit error 1.046 after correcting partial RoPE. |
| Loggenix MoE Q8_0 | Exact | 4/4 | EOG exact. Maximum observed logit error 0.0983. |
| Llama 3.2 1B Instruct Q4_0 | Exact | 6/6 | EOG exact. Maximum observed logit error 0.2014. |
| LFM2-350M Q4_0 | Exact | 4/4 | EOG exact. Maximum observed logit error 0.2366. |
| DistilGPT2 Q4_K_S | Exact | 4/4 | EOG exact. Maximum observed logit error 1.1550. |
| DistilGPT2 Q2_K | Exact | 4/4 | EOG exact. Maximum observed logit error 0.000016. |
| DistilGPT2 Q3_K_S | Exact | 3/4 | EOG exact. Maximum observed logit error 0.9039. |
| SmolLM2-135M-Instruct IQ4_XS | Exact | 4/4 | EOG exact. Maximum observed logit error 0.3612. |

`stories260K` converted to BF16 with the pinned `llama-quantize` matched all
eight reference greedy IDs on Apple M4 CPU. The maximum observed logit error
was 0.043. The same GGUF generated the same text on the Apple M4 Vulkan path.
The Q5_0 and Q5_1 conversions also matched all eight greedy IDs, with maximum
logit errors of 0.1303 and 0.1019, and generated the same text with Vulkan.

Using the same dequantized F32 Qwen3.5 weights in both engines reduced the
maximum observed error from 2.797 to 0.0000343 after the partial RoPE correction.

### Original Gemma 2B Instruct

The original Gemma uses full causal attention in every layer, tied input and
output weights, and a GEGLU feed-forward network. It scales the input embedding
by the square root of the embedding width and the rotated query by the inverse
square root of the head width. Q4_0 projections round activations to Q8_0.
[Pinned Gemma graph](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/models/gemma.cpp) · [Pinned model download](../models/README.md#download-and-run)

The Q4_0 replay checks exact prompt IDs, the complete end-of-generation ID set
and all eight greedy IDs for a 33-token prompt. This older GGUF stores
`<start_of_turn>` as a normal token, so both engines split the marker within the
prompt. The model generates `The capital of France is Paris.` and reaches the
eight-token generation limit. [Replay fixture](../tests/reference/gemma-2b-it.json)

| Apple M4 backend | Maximum absolute error in recorded logits | Greedy IDs matched |
| --- | ---: | ---: |
| CPU | 0.34204 | 8 / 8 |
| Vulkan (MoltenVK) | 0.42773 | 8 / 8 |
| Metal | 0.29357 | 8 / 8 |
| OpenCL | 0.27163 | 8 / 8 |

Download the pinned GGUF before generating the fixture. Windows CI checks CUDA
compilation. NVIDIA device inference and larger original Gemma variants are
pending.

```sh
reference=.build/port-reference
python3 tests/reference/generate.py "$reference/upstream" "$reference/build" --models models \
  --case gemma-2b-it
LLAMA_V_GEMMA_MODELS=models v -prod test engine/reference_test.v
```

### Gemma 2 2B Instruct

Gemma 2 uses tied input and output weights, post-attention and post-FFN RMS
normalization, GEGLU, and soft-capping in attention and final logits.
The public 2B Instruct GGUF alternates 4,096-token local layers with global
layers. Its Q4_0 projections round activations to Q8_0. The CPU uses an integer
dot product and GPU projections use the reconstructed activation values.
[Pinned Gemma 2 graph](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/models/gemma2.cpp) · [Pinned model download](../models/README.md#download-and-run)

The second replay changes the GGUF's local window from 4,096 to 8 tokens.
Its 21-token prompt crosses the shortened window and changes the first
logits. Both replays matched the prompt token IDs, end-of-generation IDs,
and all four greedy IDs, including the end-of-turn token. The maximum
absolute error among the recorded logits is shown below.
[Original window](../tests/reference/gemma2-2b.json) · [Shortened window](../tests/reference/gemma2-2b-swa8.json)

| Apple M4 backend | 4,096-token window | 8-token window |
| --- | ---: | ---: |
| CPU | 0.50754 | 0.66825 |
| Vulkan (MoltenVK) | 0.40412 | 0.58799 |
| Metal | 0.34958 | 0.47610 |
| OpenCL | 0.42803 | 0.67365 |

Download the original GGUF before generating the two reference fixtures.
The generator derives the shortened-window GGUF locally from the pinned
download. Windows CI checks CUDA compilation. NVIDIA device inference is pending.

```sh
reference=.build/port-reference
python3 tests/reference/generate.py "$reference/upstream" "$reference/build" --models models \
  --case gemma2-2b --case gemma2-2b-swa8
LLAMA_V_GEMMA2_MODELS=models v -prod test engine/reference_test.v
```

### Gemma 3 270M Instruct

Use `--case gemma3-270m --case gemma3-270m-swa` to regenerate the Gemma 3
270M Instruct Q8_0 fixtures. They exercise SentencePiece turn markers and
whitespace, post-attention and post-FFN RMS normalization, GEGLU, and
different RoPE settings for the local and global layers. The 526-token
fixture crosses the model's 512-token local attention window. Local layers
retain the dense cache layout used by the V state and batch APIs. Gemma 3
CPU and OpenCL projections use Q8_0 activation blocks and integer dot products.
Vulkan, CUDA and Metal use reconstructed activations. Larger Gemma 3
variants and image input still need dedicated reference tests. [Pinned Gemma 3 graph](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/models/gemma3.cpp) · [Model download](../models/README.md#download-and-run)

The prompt token IDs and EOG IDs matched on each tested backend. This table
reports maximum absolute errors among the recorded logits and the number of
matching greedy selections on Apple M4.

| Gemma 3 270M Q8_0 fixture | CPU | VTL Vulkan | Metal |
| --- | ---: | ---: | ---: |
| Conversation, 22 prompt tokens | 0.8932 · 3/3 | 2.2920 · 3/3 | 1.8444 · 3/3 |
| Sliding window, 526 prompt tokens | 0.6070 · 2/2 | 1.5024 · 2/2 | 0.4386 · 2/2 |

Expanding the same Q8_0 weights to F32 in both engines reduced the CPU
conversation error to 0.03085. The remaining Q8_0 errors include differences
in accumulation between the packed CPU and GPU kernels.

### Gemma 4 E2B Instruct

The dense text decoder loads per-layer token embeddings and projects the
initial model embedding to every layer. Local and global attention use
different head widths. Full-attention layers apply proportional RoPE using
the factors from the GGUF. The last 20 layers of E2B reuse the KV rows of
earlier layers with the corresponding attention type. Prompt rows without a
requested output stop after the last layer that writes KV. The port also
applies value RMS normalization, layer output scales and the final logit
softcap. [Pinned Gemma 4 graph](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/models/gemma4.cpp) · [GGUF and model license](../models/README.md#download-and-run)

The short fixture matches prompt IDs, EOG IDs, and all eight greedy token
selections on Apple M4. It compares the top 16 pinned logits at every step.
The CPU replay with 541 prompt tokens crosses the 512-token sliding window.
A separate CPU replay shifts and removes KV positions and checks state
round trips with both per-sequence and shared batch-cache allocation.
[Short prompt](../tests/reference/gemma4-e2b.json) · [Sliding-window prompt](../tests/reference/gemma4-e2b-swa.json) · [Cache edits](../tests/reference/cache-gemma4.json)

| Apple M4 backend | Short maximum absolute logit error | Sliding-window maximum error | Cache-edit maximum error |
| --- | ---: | ---: | ---: |
| CPU | 0.2839 | 0.2249 | 0.3071 |
| Vulkan (MoltenVK) | 0.2696 | — | — |
| Metal | 0.2796 | — | — |
| OpenCL | 0.2669 | — | — |

These text comparisons use the published E2B Instruct Q4_0 weights.
The separate Gemma 4 assistant architecture remains to be ported.

```sh
reference=.build/port-reference
python3 tests/reference/generate.py "$reference/upstream" "$reference/build" --models models \
  --case gemma4-e2b --case gemma4-e2b-swa --case cache-gemma4
LLAMA_V_GEMMA4_MODELS=models LLAMA_V_GEMMA4_LONG_MODELS=models LLAMA_V_GEMMA4_CACHE_MODELS=models \
  v -prod test engine/reference_test.v
LLAMA_V_GEMMA4_MODELS=models LLAMA_V_TEST_METAL=1 v -prod -d metal test engine/reference_test.v
```

### Gemma 4 26B-A4B Instruct MoE

Each routed layer in the public model scores 128 experts from the
post-attention residual. An independent RMS normalization and the GGUF
router's input-channel scales precede that projection. The decoder
renormalizes the top eight routing weights and projects only those experts.
Their down projections use the stored per-expert scales. The shared GEGLU
and routed GEGLU branches each apply their own output normalization before
the sum enters the residual path. The loader supports both fused and split
expert gate and up tensors. [Pinned Gemma 4 graph](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/models/gemma4.cpp#L365-L416)

Both fixtures use the same 21-token prompt and check the full list of EOG
IDs, the greedy selections, and the top 16 pinned logits at each decode
step. The BF16 fixture has randomly initialized weights and uses the same
8-of-128 routing configuration as the 26B checkpoint.
The public IQ1_S checkpoint generates `4` and then the end-of-turn token.
[BF16 fixture](../tests/reference/gemma4-moe-tiny.json) · [IQ1_S fixture](../tests/reference/gemma4-moe-26b.json) · [Model download](../models/README.md#gemma-4-26b-a4b-instruct-moe) · [Licenses](../models/README.md#sources-and-licenses)

| Apple M4 backend | BF16 maximum absolute logit error and greedy matches | IQ1_S maximum absolute logit error and greedy matches |
| --- | ---: | ---: |
| CPU | 0.01810 · 6/6 | 3.60243 · 2/2 |
| VTL Vulkan (MoltenVK) | 0.01810 · 6/6 | 2.20409 · 2/2 |
| Metal | 0.01810 · 6/6 | Untested |
| OpenCL | 0.01810 · 6/6 | Untested |

The IQ1_S file mixes several quantizations, including Q4_0 in the down
projections. The routed decoder pairs Q4_0 projections with Q8_0 activations.
The measured logit error still includes accumulated projection differences
and changes in selected experts near the routing cutoff. The replay permits
absolute errors of 0.04 for BF16 and 4.0 for IQ1_S and requires exact greedy
IDs for both. The unified Gemma 4 projector remains to be ported.

```sh
reference=.build/port-reference
python3 tests/reference/generate.py "$reference/upstream" "$reference/build" --models models \
  --case gemma4-moe-tiny --case gemma4-moe-26b
LLAMA_V_GEMMA4_MOE_MODELS=models LLAMA_V_GEMMA4_MOE_26B_MODELS=models \
  v -prod test engine/reference_test.v
```

### Gemma 4 E2B image, audio and video

The combined Q8_0 projector supplies 1,536-component rows. Gemma 4 E2B
processes them causally, advances ordinary rotary positions, and uses the
padding token for the per-layer token embeddings. Text and delimiter tokens
continue to use their own embeddings. Use `Model.prepare_media_prompt` and
`Context.decode_media_prompt` to prefill ordered images, audio clips and
sampled video frames in V. [Pinned media decoding](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/tools/mtmd/mtmd-helper.cpp) · [Model and projector downloads](../models/README.md#download-and-run)

The reference uses the TinyGemma3 example photo, a 32,001-sample excerpt of
`jfk.wav`, an interleaved audio and image prompt, and a four-frame generated
video. These cases occupy 108, 71, 161, and 360 decode positions. The replay
checks projected rows, text and EOG IDs, positions, and four greedy tokens
and their top logits per case. The CPU mixed case also saves and restores
the prefilled cache and resumes generation. [Multimodal fixture](../tests/reference/gemma4-e2b-media.json)

The streaming replay compares the opening and closing marker embeddings,
the projected rows, and the row counts at each push, pause, final flush, and
EOF. The CLI's `--audio-stream` collects the projected audio rows before
prefilling the prompt. [Streaming fixture](../tests/reference/gemma4-e2b-audio-stream.json)

On the Apple M4 CPU, all 16 greedy selections matched. The maximum
relative L2 error across the media projections was 2.56%, and the maximum
absolute error across the sampled logits was 0.5384. Streaming audio rows
and delimiters had 1.41% relative L2 error.

```sh
reference=.build/port-reference
python3 tests/reference/generate.py "$reference/upstream" "$reference/build" --models models \
  --case gemma4-e2b-media --case gemma4-e2b-audio-stream
LLAMA_V_GEMMA4_MEDIA_MODELS=models v -prod test media_cli_test.v
LLAMA_V_GEMMA4_MEDIA_MODELS=models LLAMA_V_GEMMA4_MEDIA_BACKEND=metal \
  v -prod -d metal test media_cli_test.v
```

### GPT-2

Use `--case gpt2` and `LLAMA_V_GPT2_PARITY=1` for the Q4_K_S DistilGPT2
fixture. It exercises learned position embeddings, LayerNorm, fused QKV and
GELU. The pinned CPU GELU rounds inputs and outputs to binary16 inside
the range from -10 to 10. The V implementation applies the same rounding.
[Pinned GPT-2 graph](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/models/gpt2.cpp) · [Pinned GELU kernel](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/ggml/src/ggml-cpu/vec.h#L1029)

### BitNet b1.58-large

The pinned `bitnet` graph applies RMS normalization to the attended values
before the attention output projection and to the SwiGLU result before the
feed-forward down projection. It shares token embeddings with the output
classifier and uses split-half RoPE. CI checks the normalization order with
matrices that mix channels. [Pinned BitNet graph](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/models/bitnet.cpp)

The public 700M Q2_K GGUF and a re-quantized version with TQ2_0 layer weights
and the same Q6_K embedding both matched prompt and end-of-generation IDs.
The six-step replay matched every greedy ID on each tested backend. The
absolute sampled logit limits are 0.16 and 0.18, respectively.
[Q2_K fixture](../tests/reference/bitnet-large-q2-k.json) · [TQ2_0 fixture](../tests/reference/bitnet-large-tq2-0.json)

| Apple M4 backend | Q2_K maximum error | TQ2_0 maximum error |
| --- | ---: | ---: |
| CPU | 0.10443 | 0.09298 |
| Vulkan (MoltenVK) | 0.11332 | 0.11015 |
| Metal | 0.11239 | 0.09025 |
| OpenCL | 0.12699 | 0.14701 |

Download the Q2_K GGUF to `models/`. Generate the second GGUF and the replay
fixtures with a CPU build of the pinned revision. For GPU comparisons use
`-d vulkan`, `-d metal`, or `-d opencl` and set the matching `LLAMA_V_TEST_*`
variable to `1`. NVIDIA device verification remains pending.
[Model download](../models/README.md#bitnet-b158-large-700m)

```sh
reference=.build/port-reference
"$reference/build/bin/llama-quantize" --pure --allow-requantize --token-embedding-type q6_K \
  models/bitnet_b1_58-large.Q2_K.gguf models/bitnet_b1_58-large.TQ2_0.gguf TQ2_0 1
python3 tests/reference/generate.py "$reference/upstream" "$reference/build" \
  --case bitnet-large-q2-k --case bitnet-large-tq2-0
LLAMA_V_BITNET_MODELS=models v -prod test engine/reference_test.v
```

### Phi-3 Mini 4K Instruct

Microsoft's official Q4_K_M GGUF uses fused QKV, split-half RoPE, query scaling
before attention and a fused SwiGLU projection. SentencePiece trims ASCII
whitespace after the model's chat delimiters. The reference replays the full
answer and checks EOG token 32007. Layouts with attention biases remain pending. [Pinned Phi-3 graph](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/models/phi3.cpp) · [Model and license](../models/README.md#sources-and-licenses)

```sh
python3 tests/reference/generate.py .build/port-reference/upstream .build/port-reference/build \
  --case phi3-mini --models models
LLAMA_V_PHI3_MODELS=models v -prod test engine/reference_test.v
```

All four backends matched the prompt IDs, all three EOG IDs and all eight
greedy selections on Apple M4. The table reports maximum absolute differences
among the reference logits and the regression limits.

| Backend | Maximum absolute logit difference | Test limit |
| --- | ---: | ---: |
| CPU | 1.33977 | 1.5 |
| VTL Vulkan | 0.86313 | 1.0 |
| Metal | 2.28130 | 2.4 |
| OpenCL | 1.11693 | 1.3 |

With the pinned engine's additional CPU buffers disabled, its shared top-16
logits changed by up to 1.0280 over the first four steps with the same greedy IDs.

### Phi-3 Mini 128K LongRoPE

The Q4_K_M GGUF places the short and long frequency factor tensors at model
level. Phi-3 divides each RoPE phase by its selected factor and applies the
GGUF attention scale to both the sine and cosine. The pinned engine uses the
sequence capacity rounded up to a multiple of 256 to select the factors.
Contexts that use different factors reject restores and copies of populated
KV caches between them. [Pinned factor selection](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/llama-model.cpp#L3006) · [Model and license](../models/README.md#sources-and-licenses)

The fixtures use the same short prompt at capacities of 64 and 4,097 positions.
The pinned engine pads those capacities to 256 and 4,352, selecting opposite
sides of the 4,096-position boundary. In the first frame, the pinned logit for
token 3444 rises by 1.5665 when switching to long factors. The V test checks
for the shift alongside tokenization, EOG and fixed-sequence logits. Each
backend matched both greedy selections, including EOG, with both factor sets.

| Apple M4 backend | Maximum absolute logit difference with short factors | Maximum absolute logit difference with long factors |
| --- | ---: | ---: |
| CPU | 0.85563 | 0.65963 |
| VTL Vulkan | 0.93543 | 0.66917 |
| Metal | 1.00786 | 0.57084 |
| OpenCL | 0.69160 | 0.67543 |

The regression limits are 1.2 for short factors and 0.85 for long factors.
Verification with a full 128K-token prompt and the YaRN extrapolation port
remain pending.

```sh
python3 tests/reference/generate.py .build/port-reference/upstream .build/port-reference/build \
  --case phi3-mini-128k-short --case phi3-mini-128k-long --models models
LLAMA_V_PHI3_LONG_MODELS=models v -prod test engine/reference_test.v
```

### K-quants and IQ4

Use `--case k-quants --case gpt2-q2-k --case gpt2-q3-k` to regenerate the
tensor fixture and the two DistilGPT2 replays. The tensor fixture compares
dequantization and 9 × 768 projections against the pinned GGML CPU library,
including its Q8_K activation dot product. Run the model comparisons with
`LLAMA_V_K_QUANT_PARITY=1`. On Apple M4 the fixed token sequences produced
these maximum sampled logit errors and greedy ID matches.

| Weights | CPU error and IDs | Vulkan error and IDs | Metal error and IDs |
| --- | --- | --- | --- |
| Q4_K_S | 1.1550 · 4/4 | 1.0774 · 4/4 | 1.1586 · 4/4 |
| Q2_K | 0.000016 · 4/4 | 0.000012 · 4/4 | 0.000010 · 4/4 |
| Q3_K_S | 0.9039 · 3/4 | 0.000031 · 4/4 | 0.9230 · 2/4 |

Q3_K_S still changes near-tied greedy selections on CPU and Metal. The
regression fixture checks their logits on the fixed upstream token sequence
and records how many greedy choices differ. CUDA device verification remains
pending.

Use `--case iq4 --case smollm-iq4-xs` to regenerate the nonlinear quantization
and model fixtures. Both IQ4 formats use the pinned GGML 16-value lookup
table. Vulkan and CUDA dispatch by tensor type, since Q4_0 and IQ4_NL use
the same 18-byte block size. The SmolLM2 GGUF uses both IQ4 formats.
With `LLAMA_V_IQ4_PARITY=1` on Apple M4, tokenization and EOG matched
across all three backends. Vulkan and Metal matched three of four greedy
IDs, with maximum logit errors of 0.6102 and 0.4527.
[Pinned IQ4 decoders](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/ggml/src/ggml-quants.c#L2741)

### Auxiliary GGUF tensors and Q8_1 projections

The reader retains the original bytes of I8, I16, I32, I64, F64, Q8_1, and
Q8_K auxiliary tensors in mapped GGUF files. It validates their sizes,
offsets, and block-aligned row widths. A model layer that requests an
auxiliary tensor as a weight gets a load error. The storage fixture comes
from the pinned GGUF writer and checks the Q8_1 and Q8_K activation codes,
scales, and sums against the reference. [Pinned GGML type traits](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/ggml/src/ggml.c#L642) · [Storage fixture](../tests/reference/auxiliary-tensors.json)

Q4_1 and Q5_1 projections quantize 32 activations at a time using the portable
Q8_1 reference rounding. The plain scale and the scaled activation sum each
round independently to F16. The CPU computes an integer inner product and
adds the weight minimum times the stored sum. Vulkan, CUDA, Metal, and
OpenCL use the same integer inner products and independently rounded sums.
The dedicated Vulkan kernel computes one row per invocation and accumulates
blocks in order. The projection tests cover rows across multiple workgroups.
[Pinned Q8_1 rounding](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/ggml/src/ggml-quants.c#L299-L332) · [Affine tensor fixture](../tests/reference/affine-quants.json)

The model replay uses Q4_1 and Q5_1 conversions of the bundled stories260K.
Their feed-forward down projections stay F16 because their row width is 172.
The pinned quantizer creates the two files locally from the checked-in model.
All prompt IDs, end-of-generation IDs, and eight greedy token IDs matched.
[Q4_1 replay](../tests/reference/stories-q4-1.json) · [Q5_1 replay](../tests/reference/stories-q5-1.json)

| Apple M4 backend | Q4_1 maximum sampled logit error | Q5_1 maximum sampled logit error |
| --- | ---: | ---: |
| CPU | 0.082582 | 0.000002 |
| Vulkan (MoltenVK) | 0.000002 | 0.000002 |
| Metal | 0.082582 | 0.000002 |
| OpenCL | 0.082582 | 0.000002 |

The differences above are the maximum absolute errors across the reference
top 16 logits at each frame. The model tests use limits of 0.15 for Q4_1 and
0.03 for Q5_1. Windows CI checks the CUDA build. NVIDIA device inference is pending.

```sh
reference=.build/port-reference
out="$reference/tensor-types"
mkdir -p "$out"
for kind in Q4_1 Q5_1; do
  "$reference/build/bin/llama-quantize" --pure models/stories260K.gguf \
    "$out/stories260K-$kind.gguf" "$kind" 1
done
python3 tests/reference/generate.py "$reference/upstream" "$reference/build" --models "$out" \
  --case auxiliary-tensors --case affine-quants --case stories-q4-1 --case stories-q5-1
LLAMA_V_AFFINE_MODELS="$out" v -prod test engine/gguf_files_test.v engine/projection_test.v engine/reference_test.v
```

### IQ1 codebook weights

IQ1_S and IQ1_M store 256 weights in 50 and 56 bytes, respectively. Both use
the same 2,048-entry grid of eight ternary values, packed into two bytes per
entry. Each block also stores scale and offset information. IQ1_M packs
the four nibbles of its FP16 scale alongside its local scale indices. The
tensor fixture checks every grid entry and both offset signs. The CPU
uses integer inner products against Q8_K activations. Vulkan, CUDA, Metal,
and OpenCL reconstruct the same activations and decode the weights during
projection. [Pinned block definitions](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/ggml/src/ggml-common.h#L425-L438) · [Codebook](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/ggml/src/ggml-common.h#L1131-L1649) · [MIT license](../licenses/llama.cpp.txt) · [Tensor fixture](../tests/reference/iq1.json)

The DistilGPT2 fixture contains two IQ1 matrices with the remaining weights
expanded to F32. Each public SmolLM2 build includes 27 matrices of its
named IQ1 type plus IQ4_NL and Q8_0 tensors. Prompt IDs, end-of-generation
IDs, and the six greedy token IDs matched for all three fixtures. The table
reports the maximum absolute error across the reference top 16 logits per
frame. The limits are 0.05 for DistilGPT2, 1.1 for IQ1_S, and 1.75 for IQ1_M.
[Mixed DistilGPT2](../tests/reference/iq1-model.json) · [SmolLM2 IQ1_S](../tests/reference/smollm-iq1-s.json) · [SmolLM2 IQ1_M](../tests/reference/smollm-iq1-m.json)

| Apple M4 backend | DistilGPT2 mixed IQ1 | SmolLM2 IQ1_S | SmolLM2 IQ1_M |
| --- | ---: | ---: | ---: |
| CPU | 0.02995 | 0.56341 | 1.29050 |
| Vulkan (MoltenVK) | 0.02120 | 0.84736 | 0.99212 |
| Metal | 0.01058 | 0.78540 | 0.89244 |
| OpenCL | 0.00978 | 0.53441 | 1.47522 |

Windows CI builds the CUDA backend. NVIDIA device inference is pending.
Download the two public models and DistilGPT2 Q4_K_S to `models/` before
running the replay. [Model downloads](../models/README.md#download-and-run)

```sh
reference=.build/port-reference
python3 tests/reference/iq_codebooks.py "$reference/upstream" --check
python3 tests/reference/generate.py "$reference/upstream" "$reference/build" \
  --case iq1 --case iq1-model --case smollm-iq1-s --case smollm-iq1-m --iq1-models models
LLAMA_V_IQ1_MODELS=models v -prod test engine/projection_test.v engine/reference_test.v
```

### IQ2 codebook weights

IQ2_XXS, IQ2_XS, and IQ2_S use 66-, 74-, and 82-byte blocks of 256 weights.
The CPU uses integer inner products with Q8_K activations. The GPU kernels
use the same packed codebooks and reconstructed Q8_K inputs. The codebook
file stores eight two-bit magnitude indices per little-endian 16-bit word.
The tensor fixture exercises every entry across the three codebooks.
[Pinned codebooks](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/ggml/src/ggml-common.h#L560-L1016) · [MIT license](../licenses/llama.cpp.txt) · [Tensor fixture](../tests/reference/iq2.json)

The DistilGPT2 fixture uses all three IQ2 types in selected matrices and
expands the other matrices to F32. Its builder uses uniform importance
weights for the blocks that require an importance array. The public SmolLM2
files also use IQ4_NL, Q2_K, and Q8_0. Prompt, end-of-generation, and all six
greedy token IDs matched for each replay on the tested backends.
[Mixed fixture](../tests/reference/iq2-model.json) · [SmolLM2 IQ2_XXS](../tests/reference/smollm-iq2-xxs.json) · [SmolLM2 IQ2_XS](../tests/reference/smollm-iq2-xs.json)

| Apple M4 backend | DistilGPT2 mixed IQ2 maximum error | SmolLM2 IQ2_XXS maximum error | SmolLM2 IQ2_XS maximum error |
| --- | ---: | ---: | ---: |
| CPU | 0.00271 | 0.74821 | 0.90125 |
| Vulkan (MoltenVK) | 0.00666 | 0.55266 | 0.63703 |
| Metal | 0.00899 | 0.61341 | 0.71856 |
| OpenCL | 0.00554 | 0.79078 | 1.28556 |

The maximum sampled logit error limits are 0.05 for DistilGPT2, 0.9 for
SmolLM2 IQ2_XXS, and 1.0 for SmolLM2 IQ2_XS. The IQ2_XS OpenCL replay uses
a limit of 1.4. The CUDA kernel is built in Windows CI. NVIDIA device
inference remains pending.

Download the two SmolLM2 GGUFs and the DistilGPT2 Q4_K_S source file to
`models/`. Generate the fixtures from the pinned CPU build. To run the same
replay on a GPU, use the backend flag and matching `LLAMA_V_TEST_*` variable.
[Model downloads](../models/README.md#download-and-run)

```sh
reference=.build/port-reference
python3 tests/reference/iq_codebooks.py "$reference/upstream" --check
python3 tests/reference/generate.py "$reference/upstream" "$reference/build" \
  --case iq2 --case iq2-model --case smollm-iq2-xxs --case smollm-iq2-xs --iq2-models models
LLAMA_V_IQ2_MODELS=models v -prod test engine/projection_test.v engine/reference_test.v
```

### IQ3 codebook weights

IQ3_XXS and IQ3_S store 256 weights in 98 and 110 bytes, respectively. Their
shared codebook file appends four-byte grid entries after the IQ2 tables. The
CPU takes integer inner products against Q8_K activations. Vulkan, CUDA,
Metal, and OpenCL decode the packed block against reconstructed Q8_K inputs.
The tensor fixture exercises every grid entry for both weight types.
[Pinned codebooks](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/ggml/src/ggml-common.h#L1017-L1117) · [MIT license](../licenses/llama.cpp.txt) · [Tensor fixture](../tests/reference/iq3.json)

The DistilGPT2 fixture changes two matrices to IQ3 and expands the other
matrices to F32. The public SmolLM2 IQ3 builds each contain 30 matrices of
their named type along with IQ4_NL and Q8_0 tensors. The release labeled
IQ2_S uses 27 IQ2_XS tensors and three IQ3_S tensors alongside IQ4_NL and Q8_0.
[DistilGPT2 mixed IQ3](../tests/reference/iq3-model.json) · [SmolLM2 IQ3_XXS](../tests/reference/smollm-iq3-xxs.json) · [SmolLM2 IQ3_S](../tests/reference/smollm-iq3-s.json) · [SmolLM2 IQ2_S release](../tests/reference/smollm-iq2-s.json)

Prompt token IDs, end-of-generation IDs, and all six greedy token IDs matched
for each fixture. The table records the maximum absolute error among the
reference top 16 logits at each frame. The tests use limits of 0.05 for the
mixed DistilGPT2 model and 1.5 for each public SmolLM2 model.

| Apple M4 backend | DistilGPT2 mixed IQ3 | SmolLM2 IQ3_XXS | SmolLM2 IQ3_S | SmolLM2 IQ2_S release |
| --- | ---: | ---: | ---: | ---: |
| CPU | 0.00542 | 0.55117 | 0.89278 | 0.78955 |
| Vulkan (MoltenVK) | 0.00610 | 0.79733 | 0.71106 | 0.98009 |
| Metal | 0.00534 | 0.90384 | 0.75659 | 1.02064 |
| OpenCL | 0.00958 | 0.57438 | 0.68769 | 0.85628 |

With the earlier `What is 2 + 2? Answer with one digit.` ChatML prompt, the
public IQ3_XXS model's second greedy token was 5482 on the pinned CPU and on
Vulkan. V selected 803 on CPU, Metal, and OpenCL. The reference logits were
29.35765 and 29.20461, respectively. The public model fixtures use a fixed
number-sequence prompt whose reference greedy logits have wider margins.
CUDA compilation is covered on Windows. NVIDIA device inference is pending.

Download the three SmolLM2 GGUFs and the DistilGPT2 Q4_K_S source file to
`models/` before generating the fixtures. Select a GPU using the build
flag and corresponding `LLAMA_V_TEST_*` variable. [Model downloads](../models/README.md#download-and-run)

```sh
reference=.build/port-reference
python3 tests/reference/iq_codebooks.py "$reference/upstream" --check
python3 tests/reference/generate.py "$reference/upstream" "$reference/build" \
  --case iq3 --case iq3-model --case smollm-iq3-xxs --case smollm-iq3-s --case smollm-iq2-s --iq3-models models
LLAMA_V_IQ3_MODELS=models v -prod test engine/projection_test.v engine/reference_test.v
```

### FP4, FP8, and low-bit weights

The tensor fixture checks Q1_0, Q2_0, MXFP4, and NVFP4 against pinned GGML
dequantization and Q8_0 inner products. It also checks all 256 F8_E4M3 encodings.
The text model loader reads the companion F32 `.scale` tensor for NVFP4 and
F8_E4M3 and applies it to projection outputs. It accepts a scalar, one scale
per output row, or one scale per expert or expert output row. It validates
`.input_scale` calibration data. The portable kernels use Q8_0 or F32 inputs,
and native FP8/FP4 activation calibration remains pending.
[Block layouts](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/ggml/src/ggml-common.h#L179-L227) · [CPU inner products](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/ggml/src/ggml-cpu/quants.c#L132-L377)

The DistilGPT2 fixture uses the five formats in selected tensors and expands
the other quantized matrices to F32 to isolate the new formats. The fixed
prompt and EOG IDs matched on all tested backends. The replay requires exact
greedy IDs and a maximum sampled logit error of 0.05.
[Reference fixture](../tests/reference/compact-model.json)

| Apple M4 backend | Greedy IDs | Maximum sampled logit error |
| --- | --- | --- |
| CPU | 6/6 | 0.00495 |
| Vulkan (MoltenVK) | 6/6 | 0.00335 |
| Metal | 6/6 | 0.02373 |
| OpenCL | 6/6 | 0.00417 |

The CUDA projection is included in the Windows CUDA build. NVIDIA device
inference and scaled tensors in multimodal projectors remain pending.

Download the checksummed DistilGPT2 Q4_K_S GGUF to `models/`, then generate and
replay the fixtures from the pinned CPU build. For a GPU replay, use `-d vulkan`,
`-d metal`, `-d opencl`, or `-d cuda_driver` and set the corresponding `LLAMA_V_TEST_VULKAN`,
`LLAMA_V_TEST_METAL`, `LLAMA_V_TEST_OPENCL`, or `LLAMA_V_TEST_CUDA` variable to `1`.
[Model download](../models/README.md#download-and-run)

```sh
python3 tests/reference/generate.py .build/port-reference/upstream .build/port-reference/build \
  --case compact-quants --case compact-model
LLAMA_V_COMPACT_MODELS=.build/port-reference/compact-quants v -prod test engine/reference_test.v
```

### Ternary weights

TQ1_0 and TQ2_0 pack 256 weights in 54 and 66 bytes, respectively. The
tensor fixture checks block expansion and Q8_K inner products on three
blocks per row and checks the matrix slices loaded for three experts. The CPU
computes the dot product in integers before applying the two block scales.
The GPU kernels consume the same rounded activations
expanded to F32. [Pinned block layouts](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/ggml/src/ggml-common.h#L270-L288) · [Tensor fixture](../tests/reference/ternary-quants.json)

The two DistilGPT2 fixtures use the pinned quantizer in pure mode for every
eligible matrix. The prompt and end-of-generation IDs match on the tested
backends. Both replays require exact greedy IDs and a maximum sampled logit
error of `0.0001`. [TQ1_0 fixture](../tests/reference/gpt2-tq1-0.json) · [TQ2_0 fixture](../tests/reference/gpt2-tq2-0.json)

| Apple M4 backend | TQ1_0 error and IDs | TQ2_0 error and IDs |
| --- | --- | --- |
| CPU | 1.91 × 10⁻⁶ · 6/6 | 1.91 × 10⁻⁶ · 6/6 |
| Vulkan (MoltenVK) | 1.91 × 10⁻⁶ · 6/6 | 1.91 × 10⁻⁶ · 6/6 |
| Metal | 2.38 × 10⁻⁶ · 6/6 | 2.38 × 10⁻⁶ · 6/6 |
| OpenCL | 1.91 × 10⁻⁶ · 6/6 | 1.91 × 10⁻⁶ · 6/6 |

The CUDA kernel is part of the Windows CUDA build. NVIDIA device inference
remains pending.

With the verified DistilGPT2 Q4_K_S model and a pinned CPU build of llama.cpp,
re-quantize the model and record the reference outputs. Set the same backend
flags and environment variables as in the preceding GPU replay to run the
ternary tests on a device. [Source model download](../models/README.md#download-and-run)

```sh
reference=.build/port-reference
ternary_models="$reference/ternary-models"
mkdir -p "$ternary_models"
for kind in TQ1_0 TQ2_0; do
  "$reference/build/bin/llama-quantize" --pure --allow-requantize \
    models/distilgpt2.Q4_K_S.gguf "$ternary_models/distilgpt2.$kind.gguf" "$kind" 1
done
python3 tests/reference/generate.py "$reference/upstream" "$reference/build" \
  --models "$ternary_models" --case ternary-quants --case gpt2-tq1-0 --case gpt2-tq2-0
LLAMA_V_TERNARY_MODELS="$ternary_models" v -prod test engine/reference_test.v
```

The Loggenix MoE fixtures verify packed tensors with two of eight experts
selected per token. Both formats matched prompt and EOG IDs and reached the
same EOG after three greedy selections on every tested backend. The maximum
sampled logit errors for both formats were 0.05759 on CPU, 0.10813 on Vulkan,
0.08652 on Metal, and 0.05801 on OpenCL. The replays allow up to 0.15 and
require every greedy ID to match. [TQ1_0 fixture](../tests/reference/moe-tq1-0.json) · [TQ2_0 fixture](../tests/reference/moe-tq2-0.json)

```sh
reference=.build/port-reference
ternary_moe="$reference/ternary-moe"
mkdir -p "$ternary_moe"
for kind in tq1_0 tq2_0; do
  "$reference/build/bin/llama-quantize" --pure --allow-requantize \
    models/loggenix-moe-0.12B-A0.08B-v2.Q8_0.gguf "$ternary_moe/loggenix-moe-$kind.gguf" "$kind" 1
done
python3 tests/reference/generate.py "$reference/upstream" "$reference/build" \
  --models "$ternary_moe" --case moe-tq1-0 --case moe-tq2-0
LLAMA_V_TERNARY_MOE_MODELS="$ternary_moe" v -prod test engine/reference_test.v
```

### Reference test limits

The bundled case gates CI. The extended cases require exact prompt and EOG
IDs. They also require exact greedy IDs outside the recorded Q4_K_S, Q3_K_S and IQ4_XS differences.
The maximum logit error limits are 1.25 for Qwen3.5 Q4_0, 0.15 for Loggenix Q8_0,
0.30 for Llama 3.2 Q4_0, and 0.35 for LFM2 Q4_0. The limits for DistilGPT2
Q4_K_S, Q2_K and Q3_K_S are 1.25, 0.01 and 1.1 respectively. The limit for
SmolLM2-135M-Instruct IQ4_XS is 0.75 on the other backends and 0.9 on OpenCL.
[Upstream license](../licenses/llama.cpp.txt)
