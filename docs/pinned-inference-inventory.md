# Pinned inference inventory

Source revision `1579b02545274244eb159d204218d8dfab37baf0` (llama.cpp v1.1.1). Coverage indicates a V implementation or a supported layout with the evidence listed. The [feature and backend parity checks](engine-parity.md) define the remaining verification for each area.

## GGUF model architectures

V has inference layouts for 39 of 183 model architectures. Multimodal projector types are listed separately. [Architecture names](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/llama-arch.cpp) · [Model dispatcher](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/llama-model.cpp)

| Architecture | Evidence |
| --- | --- |
| `apertus` | [F32 xIELU decoder replay](../tests/reference/text-models/apertus.json) |
| `arcee` | [F32 squared-ReLU decoder replay](../tests/reference/text-models/arcee.json) |
| `baichuan` | [13B-style ALiBi decoder replay](../tests/reference/text-models/baichuan.json) |
| `bitnet` | [BitNet b1.58-large Q2_K](../tests/reference/bitnet-large-q2-k.json), [TQ2_0 layers](../tests/reference/bitnet-large-tq2-0.json) |
| `bloom` | [F32 ALiBi and BPE replay](../tests/reference/text-models/bloom.json) |
| `chatglm` | [F32 fused SwiGLU decoder replay](../tests/reference/text-models/chatglm.json) |
| `codeshell` | [F32 tied token embeddings and BPE replay](../tests/reference/text-models/codeshell.json) |
| `ernie4_5` | [F32 decoder replay](../tests/reference/text-models/ernie4_5.json), [ERNIE 4.5 0.3B Base PT Q8_0](../tests/reference/ernie4_5-0.3b.json) |
| `exaone` | [F32 decoder replay](../tests/reference/text-models/exaone.json) |
| `gemma` | [Gemma 2B Instruct Q4_0](../tests/reference/gemma-2b-it.json) |
| `gemma-embedding` | [EmbeddingGemma 300M Q8_0](../tests/reference/embeddinggemma.json), [Symmetric local attention replay](../tests/reference/embeddinggemma-swa4.json), [605-token Apple CPU replay](../tests/reference/embeddinggemma-long.json) |
| `gemma-embedding2` | [EmbeddingGemma 2 Q8_0 text](../tests/reference/embeddinggemma2.json), [Symmetric local attention replay](../tests/reference/embeddinggemma2-swa4.json), [605-token Apple CPU](../tests/reference/embeddinggemma2-long.json), [605-token Apple CPU with shortened window](../tests/reference/embeddinggemma2-swa4-long.json), [Image embeddings](../tests/reference/embeddinggemma2-vision.json), [Audio embeddings](../tests/reference/embeddinggemma2-audio.json), [Mixed image, audio and text](../tests/reference/embeddinggemma2-mixed.json), [Video embeddings](../tests/reference/embeddinggemma2-video.json), [Gemma 4 audio streaming](../tests/reference/embeddinggemma2-audio-stream.json) |
| `gemma2` | [Gemma 2 2B Instruct Q4_0](../tests/reference/gemma2-2b.json), [Gemma 2 local attention replay](../tests/reference/gemma2-2b-swa8.json) |
| `gemma3` | [Gemma 3 270M Q8_0](../tests/reference/gemma3-270m.json), [TinyGemma3 vision](../tests/reference/vision.json) |
| `gemma4` | [Gemma 4 E2B Instruct Q4_0 text](../tests/reference/gemma4-e2b.json), [541-token sliding-window replay](../tests/reference/gemma4-e2b-swa.json), [KV position edits](../tests/reference/cache-gemma4.json), [Image, audio and video](../tests/reference/gemma4-e2b-media.json), [Audio streaming](../tests/reference/gemma4-e2b-audio-stream.json), [26B-A4B Instruct IQ1_S text](../tests/reference/gemma4-moe-26b.json), [128-expert BF16 replay](../tests/reference/gemma4-moe-tiny.json). Unified projectors pending. |
| `glm4` | [F32 fused SwiGLU and post-normalization replay](../tests/reference/text-models/glm4.json) |
| `gpt2` | [DistilGPT2 Q4_K_S](../tests/reference/gpt2.json), [DistilGPT2 mixed quantization](../tests/reference/compact-model.json), [Mixed IQ1 layers](../tests/reference/iq1-model.json), [Mixed IQ2 layers](../tests/reference/iq2-model.json), [Mixed IQ3 layers](../tests/reference/iq3-model.json), [TQ1_0](../tests/reference/gpt2-tq1-0.json), [TQ2_0](../tests/reference/gpt2-tq2-0.json) |
| `gptneox` | [F32 parallel residual replay](../tests/reference/text-models/gptneox.json), [Pythia 14M mixed-quant replay](../tests/reference/pythia-14m.json) |
| `internlm2` | [F32 decoder replay](../tests/reference/text-models/internlm2.json) |
| `lfm2` | [LFM2-350M Q4_0](../tests/reference/lfm2.json) |
| `llama` | [stories260K F32](../tests/reference/stories.json), [stories260K Q4_1](../tests/reference/stories-q4-1.json), [stories260K Q5_1](../tests/reference/stories-q5-1.json), [Llama 3.2 1B Q4_0](../tests/reference/llama32.json), [SmolLM2 IQ1_S](../tests/reference/smollm-iq1-s.json), [SmolLM2 IQ1_M](../tests/reference/smollm-iq1-m.json), [SmolLM2 IQ2_XXS](../tests/reference/smollm-iq2-xxs.json), [SmolLM2 IQ2_XS](../tests/reference/smollm-iq2-xs.json), [SmolLM2 IQ2_S release](../tests/reference/smollm-iq2-s.json), [SmolLM2 IQ3_XXS](../tests/reference/smollm-iq3-xxs.json), [SmolLM2 IQ3_S](../tests/reference/smollm-iq3-s.json) |
| `maincoder` | [F32 decoder replay](../tests/reference/text-models/maincoder.json) |
| `olmo` | [F32 non-affine LayerNorm and QKV clamp replay](../tests/reference/text-models/olmo.json) |
| `orion` | [F32 LayerNorm and gated feed-forward replay](../tests/reference/text-models/orion.json) |
| `phi2` | [F32 partial RoPE and parallel feed-forward replay](../tests/reference/text-models/phi2.json) |
| `phi3` | [Phi-3 Mini 4K Instruct Q4_K_M](../tests/reference/phi3-mini.json), [128K short factors](../tests/reference/phi3-mini-128k-short.json), [128K long factors](../tests/reference/phi3-mini-128k-long.json) |
| `plamo` | [F32 parallel feed-forward replay](../tests/reference/text-models/plamo.json) |
| `qwen` | [F32 decoder replay](../tests/reference/text-models/qwen.json) |
| `qwen2` | [Qwen2.5-Coder Q4_0 completion](../tests/reference/infill-coder.json) |
| `qwen3` | [Qwen3-0.6B and DeepSeek distill smoke tests](engine-parity.md) |
| `qwen35` | [Qwen3.5-0.8B Q4_0](../tests/reference/qwen35.json) |
| `qwen35moe` | [Synthetic F32 text decoder replay](../tests/reference/text-models/qwen35moe.json), [35B-A3B UD-Q2_K_XL text replay](../tests/reference/qwen35moe-35b.json), [Q4_K_M placement test](engine-parity.md#expert-placement-and-device-attention) |
| `qwen3moe` | [Loggenix MoE Q8_0](../tests/reference/moe.json), [TQ1_0](../tests/reference/moe-tq1-0.json), [TQ2_0](../tests/reference/moe-tq2-0.json) |
| `qwen3vl` | [Qwen3-VL-2B images](../tests/reference/qwen3vl-vision.json), [Qwen3-ASR-0.6B WAV transcription](../tests/reference/audio.json), [48 kHz WAV transcription](../tests/reference/audio-resampled.json), [FLAC decoding and transcription](engine-parity.md#native-flac), [WAV ADPCM transcription](../tests/reference/audio-adpcm.json), [MP3 transcription](../tests/reference/audio-mp3.json), [MPEG Audio Layer I and II transcription](../tests/reference/audio-mpeg.json) |
| `seed_oss` | [F32 decoder replay](../tests/reference/text-models/seed_oss.json) |
| `smollm3` | [F32 alternating RoPE replay](../tests/reference/text-models/smollm3.json) |
| `starcoder` | [F32 learned positions and BPE replay](../tests/reference/text-models/starcoder.json) |
| `starcoder2` | [F32 RoPE and BPE replay](../tests/reference/text-models/starcoder2.json) |
| `xverse` | [F32 decoder replay](../tests/reference/text-models/xverse.json) |

<details>
<summary>Remaining architectures (144)</summary>

`afmoe`, `arctic`, `arwkv7`, `bailingmoe`, `bailingmoe2`, `bailingmoe3`, `beam`, `bert`

`chameleon`, `clef`, `clef-omni`, `clover_moe`, `cogvlm`, `cohere2`, `cohere2moe`, `command-r`

`dbrx`, `deci`, `deepseek`, `deepseek2`, `deepseek2-ocr`, `deepseek32`, `deepseek4`, `deepseek41`

`dflash`, `domynedge`, `dots1`, `dots3note`, `dream`, `eagle3`, `ergo`, `ernie4_5-moe`

`eurobert`, `exaone-moe`, `exaone4`, `falcon`, `falcon-h1`, `flint`, `gemma3n`, `gemma4-assistant`

`glm-dsa`, `glm4moe`, `glm5-next`, `gpt-oss`, `granite`, `granite_swa`, `granitehybrid`, `granitemoe`

`graniteswitch`, `grok`, `grovemoe`, `hrm_text`, `hunyuan-dense`, `hunyuan-moe`, `hunyuan_vl`, `hy_v3`

`hy_v4`, `hy_v4_flash`, `inkling2`, `inkling2_loop`, `jais`, `jais2`, `jamba`, `jina-bert-v2`

`jina-bert-v3`, `k2-horizon`, `kimi-k3`, `kimi-k31`, `kimi-linear`, `kokoro`, `kolibri1`, `laguna`

`lfm2moe`, `lfm3`, `limite`, `llada`, `llada-moe`, `llama-embed`, `llama4`, `maion-coder`

`mamba`, `mamba2`, `maple`, `mellum`, `metis16`, `mimo2`, `minicpm`, `minicpm3`

`minicpm5_moe`, `minimax-01`, `minimax-m2`, `minimax-m3`, `mistral-large4`, `mistral3`, `mistral4`, `modern-bert`

`moshi`, `mpt`, `muse-glimmer`, `muse-spark`, `nanbeige`, `nemotron`, `nemotron_h`, `nemotron_h_moe`

`neo-bert`, `nomic-bert`, `nomic-bert-moe`, `olmo2`, `olmoe`, `openelm`, `paddleocr`, `pangu-embedded`

`phimoe`, `plamo2`, `plamo3`, `plm`, `pockettts`, `qwen2moe`, `qwen2vl`, `qwen3next`

`qwen3tts`, `qwen3vlmoe`, `qwen4exp`, `raon1`, `refact`, `ricursive`, `rnd1`, `rwkv6`

`rwkv6qwen2`, `rwkv7`, `sensenova_u1`, `smallthinker`, `spark2_5`, `stablelm`, `step35`, `t5`

`t5encoder`, `talkie`, `tiny-voca`, `vllm-decision2`, `wavtokenizer-dec`, `xing4_0`, `zaya1`, `zonos3`

</details>

## GGML tensor types

GGUF reads the storage layouts for all 36 registered types. The engine uses 29 types as model weights. [Pinned registry](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/ggml/include/ggml.h)

`BF16`, `F16`, `F32`, `F8_E4M3`, `IQ1_M`, `IQ1_S`, `IQ2_S`, `IQ2_XS`

`IQ2_XXS`, `IQ3_S`, `IQ3_XXS`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, `Q1_0`

`Q2_0`, `Q2_K`, `Q3_K`, `Q4_0`, `Q4_1`, `Q4_K`, `Q5_0`, `Q5_1`

`Q5_K`, `Q6_K`, `Q8_0`, `TQ1_0`, `TQ2_0`

The remaining 7 types retain their original widths and bytes in mapped GGUF files. Q8_1 and Q8_K also serve as activation formats during quantized model inference. [Storage and activation tests](engine-parity.md#auxiliary-gguf-tensors-and-q8_1-projections)

`F64`, `I16`, `I32`, `I64`, `I8`, `Q8_1`, `Q8_K`

## Tokenizer families

V coverage recorded for 2 of 7 entries. [Pinned registry](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/include/llama.h)

`BPE`, `SPM`

<details>
<summary>Remaining entries (5)</summary>

`PLAMO2`, `PLAMO3`, `RWKV`, `UGM`, `WPM`

</details>

## Byte-level BPE pre-tokenizer variants

V coverage recorded for 12 of 69 entries. [Pinned registry](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/llama-vocab.h)

`BLOOM`, `CHATGLM4`, `CODESHELL`, `EXAONE`, `GEMMA4`, `GPT2`, `LLAMA3`, `OLMO`

`QWEN2`, `QWEN35`, `SMOLLM`, `STARCODER`

<details>
<summary>Remaining entries (57)</summary>

`AFMOE`, `BAILINGMOE`, `CHAMELEON`, `CHATGLM3`, `COMMAND_R`, `DBRX`, `DEEPSEEK3_LLM`, `DEEPSEEK_CODER`

`DEEPSEEK_LLM`, `DEFAULT`, `DOMYN_SMALL`, `EXAONE_MOE`, `FALCON`, `FLINT`, `GPT3_FINNISH`, `GPT4O`

`GRANITE_DOCLING`, `GRANITE_EMB_MULTI`, `GROK_2`, `HUNYUAN`, `HUNYUAN_DENSE`, `HY_V4`, `JAIS`, `JAIS2`

`JOYAI_LLM`, `K2_HORIZON`, `KIMI_K2`, `LAGUNA`, `LLAMA4`, `MELLUM2`, `MINERVA`, `MINICPM5`

`MINIMAX_M2`, `MMBERT`, `MPT`, `NEMOTRON_3_5_EMBD`, `PIXTRAL`, `PORO`, `RAON`, `REFACT`

`SARVAM_MOE`, `SEED_CODER`, `SMAUG`, `SOLAR_OPEN`, `SOPRANO`, `SPARK2_5`, `STABLELM2`, `SUPERBPE`

`TEKKEN`, `TEKKEN_NUM3`, `TINY_AYA`, `TRILLION`, `UFAKZEKA`, `VIKING`, `WHITESPACE`, `YOUTU`

`ZONOS3`

</details>

## Image and audio projectors

V coverage recorded for 5 of 99 entries. [Pinned registry](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/tools/mtmd/mtmd-impl.h)

`gemma3`, `gemma4a`, `gemma4v`, `qwen3a`, `qwen3vl_merger`

<details>
<summary>Remaining entries (94)</summary>

`adapter`, `chatterbox`, `chatterbox_spkenc`, `cogvlm`, `cohere2v`, `d1omni_a`, `d1omni_v`, `deepseek41v`

`deepseek4v`, `deepseekocr`, `deepseekocr2`, `dots3note_a`, `dots3note_v`, `dots_ocr`, `drama3_gen`, `exaone4_5`

`fish_s2_gen`, `fish_s2_spkenc`, `gemma3na`, `gemma3nv`, `gemma4ua`, `gemma4uv`, `glm4v`, `glm5v`

`glma`, `granite4_vision`, `granite_speech`, `higgs_audio`, `hunyuanvl`, `hy_v4_flash`, `idefics3`, `inkling2v`

`internvl`, `janus_pro`, `kimik25`, `kimik31`, `kimivl`, `kokoro`, `ldp`, `ldpv2`

`lfm2`, `lfm2a`, `lfm3a`, `lfm3a_gen`, `lfm3vl`, `lightonocr`, `ling3vl`, `llama4`

`magevl`, `meralion`, `mimo_audio`, `mimovl`, `minicpm_ocr_1_0`, `minicpmv4_6`, `minicpmv4_7`, `minimax_m3`

`minimax_music3_gen`, `mlp`, `moshi`, `moshi_gen`, `muse-glimmer`, `muse-spark-audio`, `musicflamingo`, `nemotron_omni`

`nemotron_transcribe`, `nemotron_v2_vl`, `paddleocr`, `parakeet`, `phi4`, `pixtral`, `pockettts_gen`, `pockettts_spkenc`

`qwen2.5o`, `qwen2.5vl_merger`, `qwen2a`, `qwen2vl_merger`, `qwen3tts_gen`, `qwen3tts_spkenc`, `resampler`, `sensenova_u1`

`soprano`, `step3vl`, `tiny_voca`, `ultravox`, `vibevoice_asr`, `voxcpm2_gen`, `voxcpm2_spkenc`, `voxtral`

`voxtral_rt`, `yasa2`, `youtuvl`, `yue2_gen`, `zonos3_gen`, `zonos3_spkenc`

</details>

## Backends

V coverage recorded for 5 of 19 entries. [Pinned registry](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/ggml/src/CMakeLists.txt)

`CPU`, `CUDA`, `METAL`, `OpenCL`, `Vulkan`

<details>
<summary>Remaining entries (14)</summary>

`BLAS`, `CANN`, `ET`, `Hexagon`, `HIP`, `HRX`, `MUSA`, `OPENVINO`

`RPC`, `SYCL`, `VirtGPU`, `WebGPU`, `zDNN`, `ZenDNN`

</details>
