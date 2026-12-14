"""Write or check the compatibility inventory against the pinned source tree."""

import argparse
from pathlib import Path
import re

from generate import HERE, REFERENCE, verify_checkout


INVENTORY = HERE.parent.parent / "docs" / "pinned-inference-inventory.md"
UPSTREAM = f"https://github.com/ggml-org/llama.cpp/blob/{REFERENCE}"
MODEL_EVIDENCE = {
    "baichuan": "[13B-style ALiBi decoder replay](../tests/reference/text-models/baichuan.json)",
    "bloom": "[F32 ALiBi and BPE replay](../tests/reference/text-models/bloom.json)",
    "codeshell": "[F32 tied token embeddings and BPE replay](../tests/reference/text-models/codeshell.json)",
    "gptneox": "[F32 parallel residual replay](../tests/reference/text-models/gptneox.json), "
               "[Pythia 14M mixed-quant replay](../tests/reference/pythia-14m.json)",
    "olmo": "[F32 non-affine LayerNorm and QKV clamp replay](../tests/reference/text-models/olmo.json)",
    "orion": "[F32 LayerNorm and gated feed-forward replay](../tests/reference/text-models/orion.json)",
    "phi2": "[F32 partial RoPE and parallel feed-forward replay](../tests/reference/text-models/phi2.json)",
    "starcoder": "[F32 learned positions and BPE replay](../tests/reference/text-models/starcoder.json)",
    "starcoder2": "[F32 RoPE and BPE replay](../tests/reference/text-models/starcoder2.json)",
    "apertus": "[F32 xIELU decoder replay](../tests/reference/text-models/apertus.json)",
    "arcee": "[F32 squared-ReLU decoder replay](../tests/reference/text-models/arcee.json)",
    "chatglm": "[F32 fused SwiGLU decoder replay](../tests/reference/text-models/chatglm.json)",
    "ernie4_5": "[F32 decoder replay](../tests/reference/text-models/ernie4_5.json), "
                "[ERNIE 4.5 0.3B Base PT Q8_0](../tests/reference/ernie4_5-0.3b.json)",
    "glm4": "[F32 fused SwiGLU and post-normalization replay](../tests/reference/text-models/glm4.json)",
    "plamo": "[F32 parallel feed-forward replay](../tests/reference/text-models/plamo.json)",
    "smollm3": "[F32 alternating RoPE replay](../tests/reference/text-models/smollm3.json)",
    "exaone": "[F32 decoder replay](../tests/reference/text-models/exaone.json)",
    "internlm2": "[F32 decoder replay](../tests/reference/text-models/internlm2.json)",
    "maincoder": "[F32 decoder replay](../tests/reference/text-models/maincoder.json)",
    "qwen": "[F32 decoder replay](../tests/reference/text-models/qwen.json)",
    "seed_oss": "[F32 decoder replay](../tests/reference/text-models/seed_oss.json)",
    "xverse": "[F32 decoder replay](../tests/reference/text-models/xverse.json)",
    "bitnet": "[BitNet b1.58-large Q2_K](../tests/reference/bitnet-large-q2-k.json), "
              "[TQ2_0 layers](../tests/reference/bitnet-large-tq2-0.json)",
    "gemma": "[Gemma 2B Instruct Q4_0](../tests/reference/gemma-2b-it.json)",
    "gemma-embedding": "[EmbeddingGemma 300M Q8_0](../tests/reference/embeddinggemma.json), "
                       "[Symmetric local attention replay](../tests/reference/embeddinggemma-swa4.json), "
                       "[605-token Apple CPU replay](../tests/reference/embeddinggemma-long.json)",
    "gemma-embedding2": "[EmbeddingGemma 2 Q8_0 text](../tests/reference/embeddinggemma2.json), "
                        "[Symmetric local attention replay](../tests/reference/embeddinggemma2-swa4.json), "
                        "[605-token Apple CPU](../tests/reference/embeddinggemma2-long.json), "
                        "[605-token Apple CPU with shortened window](../tests/reference/embeddinggemma2-swa4-long.json), "
                        "[Image embeddings](../tests/reference/embeddinggemma2-vision.json), "
                        "[Audio embeddings](../tests/reference/embeddinggemma2-audio.json), "
                        "[Mixed image, audio and text](../tests/reference/embeddinggemma2-mixed.json), "
                        "[Video embeddings](../tests/reference/embeddinggemma2-video.json), "
                        "[Gemma 4 audio streaming](../tests/reference/embeddinggemma2-audio-stream.json)",
    "gemma2": "[Gemma 2 2B Instruct Q4_0](../tests/reference/gemma2-2b.json), "
              "[Gemma 2 local attention replay](../tests/reference/gemma2-2b-swa8.json)",
    "gemma3": "[Gemma 3 270M Q8_0](../tests/reference/gemma3-270m.json), "
              "[TinyGemma3 vision](../tests/reference/vision.json)",
    "gemma4": "[Gemma 4 E2B Instruct Q4_0 text](../tests/reference/gemma4-e2b.json), "
              "[541-token sliding-window replay](../tests/reference/gemma4-e2b-swa.json), "
              "[KV position edits](../tests/reference/cache-gemma4.json), "
              "[Image, audio and video](../tests/reference/gemma4-e2b-media.json), "
              "[Audio streaming](../tests/reference/gemma4-e2b-audio-stream.json), "
              "[26B-A4B Instruct IQ1_S text](../tests/reference/gemma4-moe-26b.json), "
              "[128-expert BF16 replay](../tests/reference/gemma4-moe-tiny.json). Unified projectors pending.",
    "gpt2": "[DistilGPT2 Q4_K_S](../tests/reference/gpt2.json), "
            "[DistilGPT2 mixed quantization](../tests/reference/compact-model.json), "
            "[Mixed IQ1 layers](../tests/reference/iq1-model.json), "
            "[Mixed IQ2 layers](../tests/reference/iq2-model.json), [Mixed IQ3 layers](../tests/reference/iq3-model.json), "
            "[TQ1_0](../tests/reference/gpt2-tq1-0.json), [TQ2_0](../tests/reference/gpt2-tq2-0.json)",
    "lfm2": "[LFM2-350M Q4_0](../tests/reference/lfm2.json)",
    "llama": "[stories260K F32](../tests/reference/stories.json), "
             "[stories260K Q4_1](../tests/reference/stories-q4-1.json), "
             "[stories260K Q5_1](../tests/reference/stories-q5-1.json), "
             "[Llama 3.2 1B Q4_0](../tests/reference/llama32.json), "
             "[SmolLM2 IQ1_S](../tests/reference/smollm-iq1-s.json), "
             "[SmolLM2 IQ1_M](../tests/reference/smollm-iq1-m.json), "
             "[SmolLM2 IQ2_XXS](../tests/reference/smollm-iq2-xxs.json), "
             "[SmolLM2 IQ2_XS](../tests/reference/smollm-iq2-xs.json), "
             "[SmolLM2 IQ2_S release](../tests/reference/smollm-iq2-s.json), "
             "[SmolLM2 IQ3_XXS](../tests/reference/smollm-iq3-xxs.json), "
             "[SmolLM2 IQ3_S](../tests/reference/smollm-iq3-s.json)",
    "phi3": "[Phi-3 Mini 4K Instruct Q4_K_M](../tests/reference/phi3-mini.json), "
            "[128K short factors](../tests/reference/phi3-mini-128k-short.json), "
            "[128K long factors](../tests/reference/phi3-mini-128k-long.json)",
    "qwen2": "[Qwen2.5-Coder Q4_0 completion](../tests/reference/infill-coder.json)",
    "qwen3": "[Qwen3-0.6B and DeepSeek distill smoke tests](engine-parity.md)",
    "qwen3moe": "[Loggenix MoE Q8_0](../tests/reference/moe.json), "
                "[TQ1_0](../tests/reference/moe-tq1-0.json), [TQ2_0](../tests/reference/moe-tq2-0.json)",
    "qwen35moe": "[Synthetic F32 text decoder replay](../tests/reference/text-models/qwen35moe.json), "
                 "[35B-A3B placement test](engine-parity.md#expert-placement-and-device-attention)",
    "qwen35": "[Qwen3.5-0.8B Q4_0](../tests/reference/qwen35.json)",
    "qwen3vl": "[Qwen3-VL-2B images](../tests/reference/qwen3vl-vision.json), "
               "[Qwen3-ASR-0.6B WAV transcription](../tests/reference/audio.json), "
               "[48 kHz WAV transcription](../tests/reference/audio-resampled.json), "
               "[FLAC decoding and transcription](engine-parity.md#native-flac), "
               "[WAV ADPCM transcription](../tests/reference/audio-adpcm.json), "
               "[MP3 transcription](../tests/reference/audio-mp3.json), "
               "[MPEG Audio Layer I and II transcription](../tests/reference/audio-mpeg.json)",
}
WEIGHTS = {"F32", "F16", "BF16", "Q1_0", "Q2_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K",
           "Q5_K", "Q6_K", "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS",
           "MXFP4", "NVFP4", "F8_E4M3", "TQ1_0", "TQ2_0"}
AUXILIARY_TENSORS = {"Q8_1", "Q8_K", "I8", "I16", "I32", "I64", "F64"}
VOCAB = {"SPM", "BPE"}
PRETOKENIZERS = {"BLOOM", "CHATGLM4", "CODESHELL", "EXAONE", "GEMMA4", "GPT2", "LLAMA3",
                 "OLMO", "QWEN2", "QWEN35", "SMOLLM", "STARCODER"}
PROJECTORS = {"gemma3", "gemma4a", "gemma4v", "qwen3a", "qwen3vl_merger"}
BACKENDS = {"CPU", "CUDA", "METAL", "OpenCL", "Vulkan"}


def source_block(checkout, path, start):
    source = (checkout / path).read_text(encoding="utf-8")
    _, found, tail = source.partition(start)
    if not found:
        raise ValueError(f"missing declaration {start} in {path}")
    end = re.search(r"^\s*};", tail, re.MULTILINE)
    if not end:
        raise ValueError(f"unterminated declaration {start} in {path}")
    return tail[:end.start()]


def enum_values(checkout, path, enum, prefix):
    body = source_block(checkout, path, f"enum {enum} {{")
    return set(re.findall(rf"^\s*{prefix}([A-Z0-9_]+)\s*=", body, re.MULTILINE))


def columns(names):
    items = [f"`{name}`" for name in sorted(names, key=str.casefold)]
    return "\n\n".join(", ".join(items[i:i + 8]) for i in range(0, len(items), 8))


def section(name, current, upstream, source):
    if not current <= upstream:
        raise ValueError(f"entries absent from {source}: {sorted(current - upstream)}")
    pending = upstream - current
    count = f"{len(current)} of {len(upstream)}"
    shown = f"\n{columns(current)}\n" if current else ""
    return f"""## {name}

V coverage recorded for {count} entries. [Pinned registry]({UPSTREAM}/{source})
{shown}
<details>
<summary>Remaining entries ({len(pending)})</summary>

{columns(pending)}

</details>
"""

def tensor_section(checkout):
    source = "ggml/include/ggml.h"
    upstream = enum_values(checkout, source, "ggml_type", "GGML_TYPE_") - {"COUNT"}
    registered = WEIGHTS | AUXILIARY_TENSORS
    if upstream != registered or WEIGHTS & AUXILIARY_TENSORS:
        raise ValueError("GGUF tensor storage and weight coverage do not match the pinned registry")
    return f"""## GGML tensor types

GGUF reads the storage layouts for all {len(registered)} registered types. The engine uses {len(WEIGHTS)} types as model weights. [Pinned registry]({UPSTREAM}/{source})

{columns(WEIGHTS)}

The remaining {len(AUXILIARY_TENSORS)} types retain their original widths and bytes in mapped GGUF files. Q8_1 and Q8_K also serve as activation formats during quantized model inference. [Storage and activation tests](engine-parity.md#auxiliary-gguf-tensors-and-q8_1-projections)

{columns(AUXILIARY_TENSORS)}
"""


def render(checkout):
    arch_source = "src/llama-arch.cpp"
    arch_map = dict(re.findall(r'\{\s*(LLM_ARCH_\w+)\s*,\s*"([^"]+)"',
                               source_block(checkout, arch_source, "LLM_ARCH_NAMES = {")))
    dispatch_source = "src/llama-model.cpp"
    dispatch = (checkout / dispatch_source).read_text(encoding="utf-8")
    dispatch = dispatch.split("llama_model * llama_model_create(", 1)[0]
    architectures = {arch_map[key] for key in re.findall(r"case (LLM_ARCH_\w+):", dispatch)}
    # This entry describes an auxiliary conversion model. Runtime multimodal models
    # are counted by their projector registry below.
    architectures.remove("clip")
    if not MODEL_EVIDENCE.keys() <= architectures:
        raise ValueError("a covered architecture is absent from the pinned model dispatcher")
    names = architectures - MODEL_EVIDENCE.keys()
    rows = "\n".join(f"| `{name}` | {MODEL_EVIDENCE[name]} |" for name in sorted(MODEL_EVIDENCE))
    intro = f"""# Pinned inference inventory

Source revision `{REFERENCE}` (llama.cpp v1.1.1). Coverage indicates a V implementation or a supported layout with the evidence listed. The [feature and backend parity checks](engine-parity.md) define the remaining verification for each area.

## GGUF model architectures

V has inference layouts for {len(MODEL_EVIDENCE)} of {len(architectures)} model architectures. Multimodal projector types are listed separately. [Architecture names]({UPSTREAM}/{arch_source}) · [Model dispatcher]({UPSTREAM}/{dispatch_source})

| Architecture | Evidence |
| --- | --- |
{rows}

<details>
<summary>Remaining architectures ({len(names)})</summary>

{columns(names)}

</details>
"""
    vocab = enum_values(checkout, "include/llama.h", "llama_vocab_type", "LLAMA_VOCAB_TYPE_") - {"NONE", "TEST"}
    pre = enum_values(checkout, "src/llama-vocab.h", "llama_vocab_pre_type", "LLAMA_VOCAB_PRE_TYPE_")
    projector_source = "tools/mtmd/mtmd-impl.h"
    projectors = set(re.findall(r'\{\s*PROJECTOR_TYPE_\w+\s*,\s*"([^"]+)"',
                                source_block(checkout, projector_source, "PROJECTOR_TYPE_NAMES = {")))
    cmake = "ggml/src/CMakeLists.txt"
    backends = set(re.findall(r"^ggml_add_backend\((\w+)\)", (checkout / cmake).read_text(), re.MULTILINE))
    return "\n".join([
        intro,
        tensor_section(checkout),
        section("Tokenizer families", VOCAB, vocab, "include/llama.h"),
        section("Byte-level BPE pre-tokenizer variants", PRETOKENIZERS, pre, "src/llama-vocab.h"),
        section("Image and audio projectors", PROJECTORS, projectors, projector_source),
        section("Backends", BACKENDS, backends, cmake),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    verify_checkout(args.checkout, parser)
    content = render(args.checkout)
    if args.check:
        if not INVENTORY.is_file() or INVENTORY.read_text(encoding="utf-8") != content:
            parser.error(f"{INVENTORY} differs from the pinned inventory")
    else:
        INVENTORY.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
