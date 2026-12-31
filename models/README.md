# Sample models

English · [日本語](README-ja.md) · [Project README](../README.md)

## Choose a model

```mermaid
flowchart LR
    accTitle: Choose a sample model
    choose{"What do you want to try?"}
    choose -->|"Quick start"| tiny["stories260K (bundled)"]
    choose -->|"Story completion"| stories["stories15M or stories42M"]
    choose -->|"Text completion"| base["SmolLM2-135M<br/>DistilGPT2"]
    choose -->|"Try BitNet"| bitnet["BitNet b1.58-large 700M"]
    choose -->|"Answer a prompt"| chat["Gemma 2B / Gemma 2 2B / Gemma 3 270M / Gemma 4 E2B Instruct<br/>SmolLM2-135M-Instruct<br/>Qwen2.5-0.5B-Instruct<br/>Llama 3.2 1B Instruct<br/>Phi-3 Mini 4K / 128K Instruct"]
    choose -->|"Create text embeddings"| embedding["EmbeddingGemma 300M / EmbeddingGemma 2"]
    choose -->|"Embed text, images, audio or video"| media_embedding["EmbeddingGemma 2 + mmproj"]
    choose -->|"Generate text from images, audio or video"| gemma4_media["Gemma 4 E2B Instruct + mmproj"]
    choose -->|"Fill a code gap"| coder["Qwen2.5-Coder-0.5B"]
    choose -->|"Try an image prompt"| vision["TinyGemma3 + mmproj<br/>Qwen3-VL-2B + mmproj"]
    choose -->|"Transcribe speech"| asr["Qwen3-ASR-0.6B + mmproj"]
    choose -->|"Try a small convolutional model"| lfm["LFM2-350M"]
    choose -->|"Try MoE inference"| moe["Loggenix MoE (2 of 8)<br/>Tiny-Moe (2 of 2)<br/>Gemma 4 26B-A4B (8 of 128)"]
    choose -->|"Try Qwen or DeepSeek distill"| modern["Qwen3.5 0.8B–9B<br/>Qwen3 0.6B<br/>DeepSeek-R1-Distill-Qwen 1.5B"]
```

| GGUF file | Weights | Size |
| --- | --- | ---: |
| `stories260K.gguf` (bundled) | F32 | 1.2 MB |
| `stories15M-q4_0.gguf` | Q4_0 | 19.1 MB |
| `stories15M-q8_0.gguf` | Q8_0 | 26.7 MB |
| `stories15M.gguf` | F32 | 98.4 MB |
| `llama2.c-stories42M.Q8_0.gguf` | Q8_0 | 62.5 MB |
| `SmolLM2-135M.Q8_0.gguf` | Q8_0 | 144.8 MB |
| `distilgpt2.Q4_K_S.gguf` | Q4_K_S | 82.4 MB |
| `distilgpt2.Q3_K_S.gguf` | Q3_K_S | 71.7 MB |
| `distilgpt2.Q2_K.gguf` | Q2_K | 65.2 MB |
| `bitnet_b1_58-large.Q2_K.gguf` | Q2_K | 291.7 MB |
| `SmolLM2-135M-Instruct-Q8_0.gguf` | Q8_0 | 144.8 MB |
| `SmolLM2-135M-Instruct-IQ4_XS.gguf` | IQ4_XS | 90.9 MB |
| `SmolLM2-135M-Instruct.i1-IQ1_S.gguf` | IQ1_S | 82.3 MB |
| `SmolLM2-135M-Instruct.i1-IQ1_M.gguf` | IQ1_M | 82.9 MB |
| `SmolLM2-135M-Instruct.i1-IQ2_XXS.gguf` | IQ2_XXS | 83.8 MB |
| `SmolLM2-135M-Instruct.i1-IQ2_XS.gguf` | IQ2_XS | 84.6 MB |
| `SmolLM2-135M-Instruct.i1-IQ2_S.gguf` | IQ2_S (IQ2_XS + IQ3_S) | 84.8 MB |
| `SmolLM2-135M-Instruct.i1-IQ3_XXS.gguf` | IQ3_XXS | 87.0 MB |
| `SmolLM2-135M-Instruct.i1-IQ3_S.gguf` | IQ3_S | 88.2 MB |
| `qwen2.5-0.5b-instruct-q4_0.gguf` | Q4_0 | 428.7 MB |
| `Qwen2.5-Coder-0.5B-Q4_0.gguf` | Q4_0 | 353.0 MB |
| `Llama-3.2-1B-Instruct-Q4_0.gguf` | Q4_0 | 773 MB |
| `Phi-3-mini-4k-instruct-q4.gguf` | Q4_K_M | 2.39 GB |
| `Phi-3-mini-128k-instruct.Q4_K_M.gguf` | Q4_K_M | 2.39 GB |
| `LFM2-350M-Q4_0.gguf` | Q4_0 | 219.3 MB |
| `gemma-2b-it-Q4_0.gguf` | Q4_0 | 1.42 GB |
| `gemma-2-2b-it-Q4_0.gguf` | Q4_0 | 1.63 GB |
| `gemma-3-270m-it-Q8_0.gguf` | Q8_0 | 291.5 MB |
| `gemma-4-E2B-it-Q4_0.gguf` | Q4_0 | 2.84 GB |
| `mmproj-gemma-4-E2B-it-Q8_0.gguf` | Q8_0 / F16 / F32 | 557.4 MB |
| `embeddinggemma-300M-Q8_0.gguf` | Q8_0 | 333.6 MB |
| `embeddinggemma-2-Q8_0.gguf` | Q8_0 | 309.9 MB |
| `mmproj-embeddinggemma-2-Q8_0.gguf` | Q8_0 / F32 | 554.8 MB |
| `tinygemma3-Q8_0.gguf` | Q8_0 | 47.2 MB |
| `mmproj-tinygemma3.gguf` | Q8_0 / F16 / F32 | 1.04 MB |
| `Qwen3VL-2B-Instruct-Q4_K_M.gguf` | Q4_K_M | 1.11 GB |
| `mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf` | Q8_0 / F32 | 445.1 MB |
| `Qwen3-ASR-0.6B-Q8_0.gguf` | Q8_0 | 804.7 MB |
| `mmproj-Qwen3-ASR-0.6B-Q8_0.gguf` | Q8_0 / F16 / F32 | 214.4 MB |
| `Tiny-Moe.Q8_0.gguf` | Q8_0 | 157.3 MB |
| `loggenix-moe-0.12B-A0.08B-v2.Q8_0.gguf` | Q8_0 | 147.8 MB |
| `Qwen3.5-0.8B-Q4_0.gguf` | Q4_0 | 507.2 MB |
| `Qwen3.5-2B-Q4_0.gguf` | Q4_0 | 1.21 GB |
| `Qwen3.5-4B-Q4_0.gguf` | Q4_0 | 2.58 GB |
| `Qwen3.5-9B-Q4_0.gguf` | Q4_0 | 5.38 GB |
| `Qwen3-0.6B-Q8_0.gguf` | Q8_0 | 639.4 MB |
| `DeepSeek-R1-Distill-Qwen-1.5B-Q4_0.gguf` | Q4_0 | 1.07 GB |

## Download and run

Run these commands from the repository root after building `llama-v`. The quick start uses the bundled `stories260K`. [Build and quick start](../README.md#run-on-cpu)

For limited VRAM, add `--backend cuda --n-gpu-layers auto` to a text example, or select another compiled GPU backend. Add `--cpu-moe` for the Loggenix or Gemma 4 MoE examples to keep routed experts on the host. Allow for the entire mapped GGUF, including inactive experts, plus decoded weights and the context cache. For files over the default 12 GiB mapping limit, set `--model-budget-mib` to cover all shards. [Layer placement](../README.md#split-projections-between-cpu-and-gpu)

ERNIE 4.5 0.3B Base PT Q8_0 and Pythia 14M Q3_K_M have CPU reference
comparisons with the pinned llama.cpp. The comparison includes the exact GGUF
downloads, model licenses, and fixture hashes. [Text decoder comparisons](../docs/engine-parity.md#text-decoder-comparisons)

<details>
<summary>TinyGemma3 image input</summary>

```bash
revision=c2b2bd4f9472312bc448f29abeeb3af76ec00df5
base="https://huggingface.co/ggml-org-dev/tinygemma3-GGUF/resolve/$revision"
for file in tinygemma3-Q8_0.gguf mmproj-tinygemma3.gguf test/91_cat.png; do
  curl -fL "$base/$file" -o "models/${file##*/}"
done
printf '%s  %s\n' \
  7566ae7219c93ea2ecc692a931ee122d30c55261d0e2c3347acb8b939d2e9abd models/tinygemma3-Q8_0.gguf \
  93c2ba8c34574dd8f2dfda64931fc20943de2f941bfe03e6e9eca68951b80604 models/mmproj-tinygemma3.gguf \
  0114454ebe3620fd130e727997d9ad9b21a441d242b60e0f756f9623cbc54148 models/91_cat.png \
  | shasum -a 256 -c -
./llama-v -m models/tinygemma3-Q8_0.gguf --mmproj models/mmproj-tinygemma3.gguf \
  --image models/91_cat.png -c 400 -n 6 \
  -p $'<start_of_turn>user\n<__media__>What is in the picture?<end_of_turn>\n<start_of_turn>model\n'
```

TinyGemma3 is a CIFAR-10 test model used by the pinned llama.cpp project.
Each image occupies 256 decoder positions in this checkpoint.
[Pinned files and license](https://huggingface.co/ggml-org-dev/tinygemma3-GGUF/tree/c2b2bd4f9472312bc448f29abeeb3af76ec00df5)

</details>

<details>
<summary>Qwen3-VL-2B Instruct image prompts</summary>

```bash
revision=52d6c8ffea26cc873ac5ad116f8631268d7eb503
base="https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/$revision"
for file in Qwen3VL-2B-Instruct-Q4_K_M.gguf mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf; do
  curl -fL "$base/$file" -o "models/$file"
done
curl -fL 'https://huggingface.co/ggml-org-dev/tinygemma3-GGUF/resolve/c2b2bd4f9472312bc448f29abeeb3af76ec00df5/test/91_cat.png' \
  -o models/91_cat.png
printf '%s  %s\n' \
  089d75c52f4b7ffc56ba998ffc50aae89fcafc755f9e7208aacca281dca6c2ae models/Qwen3VL-2B-Instruct-Q4_K_M.gguf \
  f9a68fabba69c3b81e153367b2c7521030b0fa8bb0de400c9599c8e6725f9c82 models/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf \
  0114454ebe3620fd130e727997d9ad9b21a441d242b60e0f756f9623cbc54148 models/91_cat.png \
  | shasum -a 256 -c -
./llama-v -m models/Qwen3VL-2B-Instruct-Q4_K_M.gguf \
  --mmproj models/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf --image models/91_cat.png -c 256 -n 12 \
  -p $'<|im_start|>user\n<__media__>What animal is this?<|im_end|>\n<|im_start|>assistant\n'
```

Repeat `--image` and put a `<__media__>` marker at each insertion point. Use a matching GPU build with `--backend vulkan` or `--backend metal` to run the projections on a GPU.

</details>

<details>
<summary>Qwen3-ASR-0.6B WAV, FLAC, and MPEG audio transcription</summary>

```bash
revision=b98bf4381df3b400b929dcaff0dc83b6dafe221b
base="https://huggingface.co/ggml-org/Qwen3-ASR-0.6B-GGUF/resolve/$revision"
for file in Qwen3-ASR-0.6B-Q8_0.gguf mmproj-Qwen3-ASR-0.6B-Q8_0.gguf; do
  curl -fL "$base/$file" -o "models/$file"
done
curl -fL 'https://raw.githubusercontent.com/ggml-org/whisper.cpp/a0b889684771198755889351ee331c405b4b8a90/samples/jfk.wav' \
  -o models/jfk.wav
printf '%s  %s\n' \
  05c9e10cecb37f6fc0cac0e786195dba82f12c15021f0b8a09473dbf3b6f090d models/Qwen3-ASR-0.6B-Q8_0.gguf \
  3b5e371a03e7d14bc1b5a66f38ff3c5eec3a99b3f96deb72b3814da9adafb16d models/mmproj-Qwen3-ASR-0.6B-Q8_0.gguf \
  59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e models/jfk.wav \
  | shasum -a 256 -c -
./llama-v -m models/Qwen3-ASR-0.6B-Q8_0.gguf \
  --mmproj models/mmproj-Qwen3-ASR-0.6B-Q8_0.gguf --audio models/jfk.wav -c 256 -n 64
```

The output identifies the language and places the transcript after `<asr_text>`. Add `--backend vulkan`, `--backend metal`, or `--backend opencl` with a matching build to run matrix-vector projections on the GPU.

For a 48 kHz stereo input, create the comparison clip and pass
`models/jfk-48k.wav` or `models/jfk-48k.flac` to `--audio`.
The CLI converts the 24-bit input to mono 16 kHz.

```sh
python3 tests/reference/wav_fixtures.py models/jfk.wav models/jfk-48k.wav
flac --verify --no-padding --no-seektable -o models/jfk-48k.flac models/jfk-48k.wav
```

The WAV input also accepts Microsoft and IMA ADPCM. The comparison guide
shows how to encode either variant from `models/jfk.wav`. [ADPCM fixtures](../docs/engine-parity.md#wav-adpcm)

Pass `.mp1`, `.mp2`, or `.mp3` files directly to `--audio`.
[Layer I and II fixtures](../docs/engine-parity.md#mpeg-audio-layers-i-and-ii) · [MP3 fixtures](../docs/engine-parity.md#mp3)

</details>

<details>
<summary>Original Gemma 2B Instruct</summary>

```bash
revision=5edbf96ca7d2a2cd7b4b83fa8cb1d35ed02a94b8
file=gemma-2b-it-Q4_0.gguf
curl -fL "https://huggingface.co/second-state/Gemma-2b-it-GGUF/resolve/$revision/$file" \
  -o "models/$file" &&
printf '%s  %s\n' '4bd85c44737a479629143258eb4db6b69e9f514170fa005aae84ca23f258a94b' "models/$file" |
  shasum -a 256 -c - &&
./llama-v -m "models/$file" -c 64 -n 8 --temp 0 \
  -p $'<start_of_turn>user\nWhat is the capital of France? Answer in one word.<end_of_turn>\n<start_of_turn>model\n'
```

</details>

<details>
<summary>Gemma 2 2B Instruct</summary>

Use the Gemma turn markers and preserve the line breaks in the prompt.

```bash
revision=b7d6a1a55228d89cc129757c687384b96781f97e
file=gemma-2-2b-it-Q4_0.gguf
curl -fL "https://huggingface.co/second-state/gemma-2-2b-it-GGUF/resolve/$revision/$file" \
  -o "models/$file" &&
printf '%s  %s\n' '2c1a93b3dfaaff7345ef184956f3adc78e37e6a3a4fd7bddb25bff01607ef12c' "models/$file" |
  shasum -a 256 -c - &&
./llama-v -m "models/$file" -c 64 -n 8 --temp 0 \
  -p $'<start_of_turn>user\nWhat is the capital of France? Answer in one word.<end_of_turn>\n<start_of_turn>model\n'
```

</details>

<details>
<summary>Gemma 3 270M Instruct</summary>

```bash
revision=e7647be17ae1108f2f605ed061ca0608b171afff
file=gemma-3-270m-it-Q8_0.gguf
curl -fL "https://huggingface.co/ggml-org/gemma-3-270m-it-GGUF/resolve/$revision/$file" \
  -o "models/$file"
printf '%s  %s\n' 0ef57d2c838458a1952664260dcba38e5bdda37494f3af732f06e4add24068e3 "models/$file" \
  | shasum -a 256 -c -
./llama-v -m "models/$file" -c 128 -n auto \
  -p $'<start_of_turn>user\nWhat is 2 + 2? Answer with just the number.<end_of_turn>\n<start_of_turn>model\n'
```

</details>

<details>
<summary>Gemma 4 E2B Instruct text, image, audio and video prompts</summary>

```bash
revision=64ef033dc9f85a88f88e70cceb0a7457366bea64
file=gemma-4-E2B-it-Q4_0.gguf
curl -fL "https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/resolve/$revision/$file" \
  -o "models/$file" &&
printf '%s  %s\n' '8e30dff3ac4c8434c49a7036fa15564bdbb6044e42bf04550bf1a096ad7e6a52' "models/$file" |
  shasum -a 256 -c - &&
./llama-v -m "models/$file" -c 128 -n 32 --temp 0 \
  -p $'<|turn>user\nWhat is the capital of France? Answer in one word.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>'
```

[Reference comparison](../docs/engine-parity.md#gemma-4-e2b-instruct)

Use the projector from the same revision for image, audio, or video input.

```bash
projector=mmproj-gemma-4-E2B-it-Q8_0.gguf
curl -fL "https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/resolve/$revision/$projector" \
  -o "models/$projector" &&
printf '%s  %s\n' '9406f99c16d68cda4f1f0552192dcc99021ea1fc6d2fd50b1dc3ccf30d04b292' "models/$projector" |
  shasum -a 256 -c - &&
./llama-v -m "models/$file" --mmproj "models/$projector" \
  --image photo.png -c 512 -n 128 -p 'What animal is in this photo?'
```

Use `--audio speech.wav` for audio. Add `--audio-stream` to project the file in
batches. With FFmpeg and FFprobe installed, use `--video clip.mp4` to sample its
frames. Combine media flags in prompt order. Plain questions are wrapped in a
Gemma 4 user turn. Place one `<__media__>` marker per file to choose where it
appears, or supply a formatted Gemma 4 conversation with the markers already
in place. [Multimodal comparison](../docs/engine-parity.md#gemma-4-e2b-image-audio-and-video)

</details>

### Qwen3.5-35B-A3B

**Experimental text inference.** The [pinned Q4_K_M GGUF](https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF/tree/bc014a17be43adabd7066b7a86075ff935c6a4e2) is 22.02 GB. Both the [original model](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) and the GGUF list Apache-2.0. Allow disk space for the complete file and system RAM for its mapped pages, including inactive experts, and host work buffers.

```bash
revision=bc014a17be43adabd7066b7a86075ff935c6a4e2
file=Qwen3.5-35B-A3B-Q4_K_M.gguf
curl -fL "https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF/resolve/$revision/$file" \
  -o "models/$file" &&
printf '%s  %s\n' '3b46d1066bc91cc2d613e3bc22ce691dd77e6f0d33c9060690d24ce6de494375' "models/$file" |
  shasum -a 256 -c - &&
./llama-v -m "models/$file" --backend cuda --n-gpu-layers auto \
  --gpu-experts auto --gpu-attention --gpu-budget-mib 6144 \
  --model-budget-mib 22000 --cache-budget-mib 256 -c 2048 -n 32 --temp 0 \
  -p $'<|im_start|>user\n2+2=?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
```

This example caps weights at 6 GiB on an 8 GiB device. Available memory can reduce placement further. Of the eight experts selected per layer, the CPU runs those outside the GPU set. For Q4_K_M, we tested placement using the published tensor shapes. Full-weight generation on an RTX 5050 remains unverified. [Test coverage](../docs/engine-parity.md#expert-placement-and-device-attention)

To try adaptive placement, change `--gpu-experts auto` to `--gpu-experts dynamic` in the command above. Both start with the same GPU memory budget. Each layer can replace a resident expert with a more frequently selected one. The router still selects eight experts. Check the replacement count and MiB transferred on stderr. A layer with zero or all experts on the GPU needs no replacements.

With `--gpu-attention`, add `--gpu-kv-type f16` or `--gpu-kv-type q8_0` for longer contexts. At a capacity of 2,048 tokens, the ten full-attention layers need 80 MiB for F32 KV, 40 MiB for F16 or 21.25 MiB for Q8_0 on the GPU. Short CLI requests allocate fewer rows. The default host cache keeps F32 KV and recurrent state. Compact formats can change the answer.

For lower RAM usage, add `--host-kv-type q8_0` to the CUDA example or use the Metal example below. GPU attention inherits that format. With the default 128 MiB host cache budget, 2,048 positions fit with F16 or Q8_0. This budget excludes model weights and GPU memory. [Host cache sizing](../docs/engine-parity.md#host-kv-storage)

The **UD-Q2_K_XL** variant is a smaller download (12.16 GB). The Metal example below caps GPU weights at 2 GiB. With `--auto`, the engine caps the requested capacity at the host budget. On Apple M4 this example allocated 6,282 KV positions (127.99 MiB including recurrent state) and stopped after the short answer. This checks allocation and stopping behavior. Long-prompt quality remains untested.

```bash
revision=bc014a17be43adabd7066b7a86075ff935c6a4e2
file=Qwen3.5-35B-A3B-UD-Q2_K_XL.gguf
curl -fL "https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF/resolve/$revision/$file" \
  -o "models/$file" &&
printf '%s  %s\n' '855b8d11f4b52e7ea4b9eeea2fbe3555c4d96d5b7b74702b6144810db3e77270' "models/$file" |
  shasum -a 256 -c - &&
./llama-v -m "models/$file" --backend metal --n-gpu-layers auto \
  --gpu-experts dynamic --gpu-attention --host-kv-type q8_0 \
  --gpu-budget-mib 2048 -c 8192 --auto --temp 0 \
  -p $'<|im_start|>user\n2+2=?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
```

With the full UD-Q2_K_XL weights on Apple M4, CPU and all three Metal KV formats matched the [first eight greedy tokens](../docs/engine-parity.md#expert-placement-and-device-attention) from the pinned llama.cpp build. The 2 GiB cap applies to GPU weights. Allow memory for the complete mapped model and work buffers on this unified-memory device.

### Gemma 4 26B-A4B Instruct MoE

The IQ1_S text GGUF is an 8.29 GB download. This example uses greedy decoding.

```bash
revision=2758390afaf21eff610fa762736f72edab4c7df6
file=gemma-4-26B-A4B-it.i1-IQ1_S.gguf
curl -fL "https://huggingface.co/mradermacher/gemma-4-26B-A4B-it-i1-GGUF/resolve/$revision/$file" \
  -o "models/$file" &&
printf '%s  %s\n' '71c9fcc2921592423de219b095fb131e915016a06aece2a4766ca11543c05631' "models/$file" |
  shasum -a 256 -c - &&
./llama-v -m "models/$file" -c 64 -n 16 --temp 0 \
  -p $'<|turn>user\n2+2=? 答えだけ。<turn|>\n<|turn>model\n<|channel>thought\n<channel|>'
```

[Reference comparison](../docs/engine-parity.md#gemma-4-26b-a4b-instruct-moe)

For Vulkan, add `--gpu` to the command using a Vulkan-enabled build.
[GPU build and run](../README.md#run-on-gpu)

<details>
<summary>EmbeddingGemma 300M text embeddings</summary>

```bash
revision=0f741b5a6585bd53aeb15cd1372c56f2a0f65e12
file=embeddinggemma-300M-Q8_0.gguf
curl -fL "https://huggingface.co/ggml-org/embeddinggemma-300M-GGUF/resolve/$revision/$file" \
  -o "models/$file" &&
printf '%s  %s\n' 'b5ce9d77a3fc4b3b39ccb5643c36777911cc4eb46a66962eadfa3f5f60490d63' "models/$file" |
  shasum -a 256 -c - &&
./llama-v -m "models/$file" --embedding -p '東京の電車'
```

This returns one L2-normalized JSON vector with 768 components. For retrieval,
use the query and document prefixes appropriate for your task. [Model card](https://huggingface.co/google/embeddinggemma-300m)

</details>

<details>
<summary>EmbeddingGemma 2 text, image, audio and video embeddings</summary>

```bash
revision=6ea3e3a309d12a4779cfda98b8c19800d2d5da71
file=embeddinggemma-2-Q8_0.gguf
curl -fL "https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/resolve/$revision/$file" \
  -o "models/$file" &&
printf '%s  %s\n' '2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135' "models/$file" |
  shasum -a 256 -c - &&
./llama-v -m "models/$file" --embedding -p '東京の電車'
```

The same projector contains the image and audio weights.

```bash
projector=mmproj-embeddinggemma-2-Q8_0.gguf
curl -fL "https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/resolve/$revision/$projector" \
  -o "models/$projector" &&
printf '%s  %s\n' '0531309472a6bc6f4b146c3736eee7795ec9db1903c25490d3c937490cef6dd8' "models/$projector" |
  shasum -a 256 -c - &&
./llama-v -m "models/$file" --embedding --mmproj "models/$projector" \
  --image photo.png -c 1536 -p 'travel photo'
```

For audio, use a local WAV, FLAC, or MPEG audio file.

```bash
./llama-v -m "models/$file" --embedding --mmproj "models/$projector" \
  --audio speech.wav -c 1024 -p 'recorded speech'
```

Add `--audio-stream` to encode the file in successive batches. The CLI
prints the pooled JSON vector when the final batch and the rest of the
prompt have been processed. [Streaming comparison](../docs/engine-parity.md#embeddinggemma-2-audio-streaming)

To combine images, audio and text, supply one `<__media__>` marker per file.
The markers follow the command-line order of `--image` and `--audio`. If the
prompt has no markers, the files are placed before the text.

```bash
./llama-v -m "models/$file" --embedding --mmproj "models/$projector" \
  --image photo.png --audio speech.wav -c 2048 \
  -p 'A photo <__media__> with a recording <__media__>'
```

Video uses the same vision projector. Install FFmpeg and FFprobe on your
`PATH` or point `--video-ffmpeg-bin-dir` at their directory.

```bash
./llama-v -m "models/$file" --embedding --mmproj "models/$projector" \
  --video clip.mp4 --video-fps 2 -c 4096 -p 'A video <__media__>'
```

The default sample rate is four frames per second and the timestamp interval
is five seconds. Set `--video-timestamp-interval-ms 0` to omit timestamps.
Each `--video` and its sampled frames occupy one marker in the prompt. The
visual stream supplies the frames, and `--audio` can add a separate recording.

The CLI returns a single L2-normalized 768-dimensional vector by default. Use a larger `-c` when the input requires more positions. [Model card](https://huggingface.co/google/embeddinggemma-2)

</details>

<details>
<summary>DistilGPT2 text completion</summary>

```sh
revision=b41ee4e4e4949dba1b3bed4f89a87198b82f851b
file=distilgpt2.Q4_K_S.gguf
curl -fL "https://huggingface.co/QuantFactory/distilgpt2-GGUF/resolve/$revision/$file" \
  -o "models/$file"
printf '%s  %s\n' ee814e32dc211e5327e7294980a9f42893b03e06c50ee3e3d7c1f70590b183cb "models/$file" \
  | shasum -a 256 -c -
./llama-v -m "models/$file" -c 64 -n 16 -p 'The history of computing began'
```

The same revision publishes `distilgpt2.Q3_K_S.gguf` and `distilgpt2.Q2_K.gguf`.
Use their filenames in the download command and verify the corresponding SHA-256.

| Model | SHA-256 |
| --- | --- |
| Q3_K_S | `14b1f437231bac38adaf689f34b9a790befb3bfcef31945d7de4acaab9ce7350` |
| Q2_K | `2814697719664bb69a7e6081d2d23fe0caab81afe8b7982b4220a17532579cbb` |

The reference suite can use the Q4_K_S file above to generate a mixed-format GGUF for testing Q1_0, Q2_0, MXFP4, NVFP4, and F8_E4M3. [Reproduction commands](../docs/engine-parity.md#fp4-fp8-and-low-bit-weights)

The suite also verifies TQ1_0 and TQ2_0 GGUFs generated from the same file with the pinned `llama-quantize` tool. [Ternary quantization commands](../docs/engine-parity.md#ternary-weights)

</details>

### BitNet b1.58-large 700M

Download the pinned Q2_K model for text completion. Use the same file to
generate the TQ2_0 comparison model. [Quantization and verification](../docs/engine-parity.md#bitnet-b158-large)

```sh
revision=24e25d406a8cab0a9078c00fe13d459195b23915
file=bitnet_b1_58-large.Q2_K.gguf
curl -fL "https://huggingface.co/mradermacher/bitnet_b1_58-large-GGUF/resolve/$revision/$file" \
  -o "models/$file"
printf '%s  %s\n' a0bc8a80e894655b03d14684b029a39ebb7327e3c78be24001205abd3efc0fd3 "models/$file" \
  | shasum -a 256 -c -
./llama-v -m "models/$file" -c 64 -n 16 -p 'Once upon a time, there was a'
```

<details>
<summary>Qwen2.5-Coder-0.5B code infill</summary>

```sh
revision=01c1b8072277dfbfd0d051ec95b7a43bb23d2f6a
file=Qwen2.5-Coder-0.5B-Q4_0.gguf
curl -fL "https://huggingface.co/bartowski/Qwen2.5-Coder-0.5B-GGUF/resolve/$revision/$file" \
  -o "models/$file"
printf '%s  %s\n' 04ec983399a8d71f858d0fbe1f125aabacfe0b240dadd80bef5c11c5f3d79a42 "models/$file" \
  | shasum -a 256 -c -
./llama-v -m "models/$file" -c 128 -n 32 --top-k 8 --samplers 'top-k;infill;temperature' \
  -p $'<|fim_prefix|>def add(a, b):\n    <|fim_suffix|>\n\nprint(add(2, 3))\n<|fim_middle|>'
```

The completion after the middle marker is `return a + b`.

</details>

<details>
<summary>LFM2-350M</summary>

```bash
file=LFM2-350M-Q4_0.gguf
curl -fL "https://huggingface.co/LiquidAI/LFM2-350M-GGUF/resolve/8fdc9d526b7ed346b19257551b05816c7912ecc2/$file" \
  -o "models/$file"
./llama-v -m "models/$file" -c 128 -n 10 \
  -p $'<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n'
```

</details>

<details>
<summary>Llama 3.2 1B Instruct</summary>

```bash
file=Llama-3.2-1B-Instruct-Q4_0.gguf
curl -fL "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/067b946/$file" \
  -o "models/$file"
./llama-v -m "models/$file" -c 128 -n 24 \
  -p $'<|start_header_id|>user<|end_header_id|>\n\nWhat is the capital of France?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n'
```

</details>

<details>
<summary>Phi-3 Mini 4K Instruct</summary>

```bash
file=Phi-3-mini-4k-instruct-q4.gguf
revision=c80d904a71b99a3eaeb8d3dbf164166384c09dc3
curl -fL "https://huggingface.co/microsoft/Phi-3-mini-4k-instruct-gguf/resolve/$revision/$file" \
  -o "models/$file"
./llama-v -m "models/$file" -c 64 -n 16 \
  -p $'<|user|>\nWhat is the capital of France? Answer briefly.<|end|>\n<|assistant|>\n'
```

</details>

<details>
<summary>Phi-3 Mini 128K Instruct</summary>

The first command uses short LongRoPE factors. The second requests a context above the model's original 4,096 positions and allocates a larger KV cache for long factors.

```bash
file=Phi-3-mini-128k-instruct.Q4_K_M.gguf
revision=0cc851bb3014ecd709dbe418684c8d66baa35263
curl -fL "https://huggingface.co/QuantFactory/Phi-3-mini-128k-instruct-GGUF/resolve/$revision/$file" \
  -o "models/$file"
prompt=$'<|user|>\nWhat is the capital of France? Answer briefly.<|end|>\n<|assistant|>\n'
./llama-v -m "models/$file" -c 64 -n 16 -p "$prompt"
./llama-v -m "models/$file" -c 4097 --cache-budget-mib 3200 -n 16 -p "$prompt"
```

</details>

<details>
<summary>stories15M</summary>

For Q4_0 or F32, set `file` to the corresponding filename in the table.

```sh
revision=7ab42450e893fb3e3e2831676418ebf062aa5be6
file=stories15M-q8_0.gguf
curl -fL "https://huggingface.co/ggml-org-dev/stories15M/resolve/$revision/$file" \
  -o "models/$file"
./llama-v -m "models/$file" -p 'Once upon a time' -n 32
```

</details>

<details>
<summary>stories42M</summary>

```sh
curl -fL 'https://huggingface.co/mradermacher/llama2.c-stories42M-GGUF/resolve/2e358f492b302e20c9546c162a903d97801b9a2b/llama2.c-stories42M.Q8_0.gguf' \
  -o models/llama2.c-stories42M.Q8_0.gguf
./llama-v -m models/llama2.c-stories42M.Q8_0.gguf -p 'Once upon a time' -n 32
```

</details>

<details>
<summary>SmolLM2-135M (Base)</summary>

```sh
curl -fL 'https://huggingface.co/mradermacher/SmolLM2-135M-GGUF/resolve/bf92313aa80eb55329ae75ccce3743101784c802/SmolLM2-135M.Q8_0.gguf' \
  -o models/SmolLM2-135M.Q8_0.gguf
./llama-v -m models/SmolLM2-135M.Q8_0.gguf -p 'The capital of France is' -n 20
```

</details>

<details>
<summary>SmolLM2-135M-Instruct</summary>

Pass the conversation markers in the prompt. The Bash and Zsh `$'…'` syntax preserves the embedded newlines.

```sh
curl -fL 'https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q8_0.gguf' \
  -o models/SmolLM2-135M-Instruct-Q8_0.gguf
./llama-v -m models/SmolLM2-135M-Instruct-Q8_0.gguf -n 20 \
  -p $'<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n'
```

The same revision provides `SmolLM2-135M-Instruct-IQ4_XS.gguf`. Replace the filename in the example and verify the download against SHA-256 `d766661c2e39c3da78d8eddf15287af263dce1eedc1c9c8093ed8e54eb067dbc`. [Pinned IQ4_XS file](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/blob/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-IQ4_XS.gguf)

Choose an IQ1, IQ2, or IQ3 build and verify its SHA-256. The release labeled `IQ2_S` uses a mix of IQ2_XS and IQ3_S. [Pinned IQ1–IQ3 downloads](https://huggingface.co/mradermacher/SmolLM2-135M-Instruct-i1-GGUF/tree/dc91499c6f39cc4082b132cd734c46a1a9b9ab9f)

```sh
revision=dc91499c6f39cc4082b132cd734c46a1a9b9ab9f
kind=IQ3_S
case "$kind" in
  IQ1_S)   sha=937f3056e014e4ba022d4218c783ac88501b68542cde8145663eeb6c8dc96098 ;;
  IQ1_M)   sha=2a1aedf1a3dcc2e241bded6937782e9a2d899d5cda7ee9764992244b8c362e10 ;;
  IQ2_XXS) sha=20e0c2085bff32c813b6903f680af4775a3e4ac564c40c8ab8743d9e3987f95d ;;
  IQ2_XS)  sha=9fb765a5cdc7f757fb8a645a233c8697ddb1370f323fb83d72b99c93bf93bd84 ;;
  IQ2_S)   sha=1f1a359ec21cd0f81377a1daafda4fe4e9d79b6bf2a1923825b2215977d9f07e ;;
  IQ3_XXS) sha=8c0b4b48b196f57e99b61c418d900cab2858644e20311c96950809ef378ad92c ;;
  IQ3_S)   sha=938f46476f25b0652341a50e833b779d1f6ea5b50f238f76842384d1e9442142 ;;
  *) exit 2 ;;
esac
file="SmolLM2-135M-Instruct.i1-$kind.gguf"
curl -fL "https://huggingface.co/mradermacher/SmolLM2-135M-Instruct-i1-GGUF/resolve/$revision/$file" \
  -o "models/$file"
printf '%s  %s\n' "$sha" "models/$file" | shasum -a 256 -c -
./llama-v -m "models/$file" -c 64 -n 6 --temp 0 \
  -p 'The following is a sequence of increasing positive integers: 1, 2, 3, 4,'
```

</details>

<details>
<summary>Qwen2.5-0.5B-Instruct</summary>

Use a Vulkan build for `--gpu` and pass the ChatML prompt as shown. The Bash and Zsh `$'…'` syntax preserves the embedded newlines. [Vulkan build instructions](../README.md#run-on-gpu)

```sh
revision=6dd44a1fb35d11b5d1b28902876ce3cc9e882d0e
file=qwen2.5-0.5b-instruct-q4_0.gguf
curl -fL "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/$revision/$file" \
  -o "models/$file"
./llama-v --gpu -m "models/$file" -n 8 \
  -p $'<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat is 2 + 2? Answer with a single number.<|im_end|>\n<|im_start|>assistant\n'
```

The model generates `4` and stops. Omit `--gpu` to run on CPU.

</details>

<details>
<summary>Tiny-Moe</summary>

This Llama MoE model routes each token to both of its two experts. Add `--gpu` with a Vulkan build to run the projections on GPU. [Vulkan build instructions](../README.md#run-on-gpu)

```sh
revision=d6d8d9b4f317640c8a4ceafa3b14c1fede6045de
file=Tiny-Moe.Q8_0.gguf
curl -fL "https://huggingface.co/mradermacher/Tiny-Moe-GGUF/resolve/$revision/$file" \
  -o "models/$file"
./llama-v -m "models/$file" -p 'Once upon a time' -n 12
```

</details>

<details>
<summary>Loggenix MoE 0.12B-A0.08B v2</summary>

The published Qwen3 MoE checkpoint selects two of eight experts per token in each layer. Use a Vulkan build for `--gpu`. Omit `--gpu` to run on CPU. [Vulkan build instructions](../README.md#run-on-gpu)

```sh
revision=25e996f18dc6577e8740e48005de7a9407503a1c
source_file=loggenix-moe-0.12B-A0.08B-e5-lr5e4-b16-3060-v2-finetuned.Q8_0.gguf
file=loggenix-moe-0.12B-A0.08B-v2.Q8_0.gguf
curl -fL "https://huggingface.co/mradermacher/loggenix-moe-0.12B-A0.08B-e5-lr5e4-b16-3060-v2-finetuned-GGUF/resolve/$revision/$source_file" \
  -o "models/$file"
./llama-v --gpu -m "models/$file" -n 22 \
  -p $'<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
```

The reference suite uses this file to generate TQ1_0 and TQ2_0 versions with routed expert weights. [Reproduction commands](../docs/engine-parity.md#ternary-weights)

</details>

<details>
<summary>Qwen3.5 0.8B / 2B / 4B / 9B</summary>

Set `size` to `0.8B`, `2B`, `4B`, or `9B`. Use a Vulkan build for the example. Omit `--gpu` to run on CPU. [Vulkan build instructions](../README.md#run-on-gpu)

`--until-answer` wraps the question in ChatML and opens a `<think>` block. It gives the model up to 96 thinking tokens and reserves room for the answer. If the model is still thinking at that point, llama.v adds `</think>` and lets it generate the answer. The mode uses `-n auto` by default. Add `-n N` to cap all generated tokens, including thinking and the answer.

If the same short token sequence appears three times in a row in the answer, `--until-answer` stops after displaying one copy. Other generation modes follow the model's end token and the token limits.

Use `--thinking -n auto` to let the model close the block on its own. The 0.8B model can repeat its thinking until the context fills. When supplying ChatML manually, write `<think>` without a backslash. For a direct answer, end the assistant prompt with `<think>\n\n</think>\n\n`. [Qwen3.5 model card](https://huggingface.co/Qwen/Qwen3.5-0.8B#thinking-mode) · [Chat template](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/chat_template.jinja)

```sh
size=0.8B
case "$size" in
  0.8B) revision=6ab461498e2023f6e3c1baea90a8f0fe38ab64d0 ;;
  2B)   revision=f6d5376be1edb4d416d56da11e5397a961aca8ae ;;
  4B)   revision=e87f176479d0855a907a41277aca2f8ee7a09523 ;;
  9B)   revision=3885219b6810b007914f3a7950a8d1b469d598a5 ;;
esac
model="Qwen3.5-$size"
file="$model-Q4_0.gguf"
curl -fL "https://huggingface.co/unsloth/$model-GGUF/resolve/$revision/$file" -o "models/$file"
./llama-v --gpu -m "models/$file" -c 256 --until-answer \
  -p 'What is 2 + 2?'
```

</details>

<details>
<summary>Qwen3 0.6B</summary>

This example uses the small Qwen3 model with a prompt that skips the thinking block.

```sh
revision=23749fefcc72300e3a2ad315e1317431b06b590a
file=Qwen3-0.6B-Q8_0.gguf
curl -fL "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/$revision/$file" -o "models/$file"
./llama-v --gpu -m "models/$file" -c 256 -n 32 \
  -p $'<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
```

</details>

<details>
<summary>DeepSeek-R1-Distill-Qwen 1.5B</summary>

This DeepSeek-R1 distill uses a Qwen2.5 base. The prompt includes the marker that starts its reasoning block.

```sh
revision=9cc28b17e86fa2415fcb070f8ee5ec27c965aa61
file=DeepSeek-R1-Distill-Qwen-1.5B-Q4_0.gguf
curl -fL "https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF/resolve/$revision/$file" \
  -o "models/$file"
./llama-v --gpu -m "models/$file" -c 256 -n 64 --temp 0.6 --seed 42 \
  -p $'<｜User｜>What is 2 + 2?<｜Assistant｜><think>\n'
```

</details>

## Sources and licenses

- **BitNet b1.58-large 700M** uses the MIT License in the original model and mradermacher's GGUF listing. [Original model](https://huggingface.co/1bitLLM/bitnet_b1_58-large) · [GGUF](https://huggingface.co/mradermacher/bitnet_b1_58-large-GGUF/tree/24e25d406a8cab0a9078c00fe13d459195b23915)
- **DistilGPT2** and QuantFactory's GGUF conversion list Apache-2.0. [Original model](https://huggingface.co/distilbert/distilgpt2) · [Pinned GGUF](https://huggingface.co/QuantFactory/distilgpt2-GGUF/blob/b41ee4e4e4949dba1b3bed4f89a87198b82f851b/distilgpt2.Q4_K_S.gguf)

- **LFM2-350M** is distributed under Liquid AI's LFM 1.0 license. The verified SHA-256 is `8e3ebc1c608dc8683adf8c3b3e6a40e2f4eab22aa33b908bff2ac03a1c16d796`. [GGUF](https://huggingface.co/LiquidAI/LFM2-350M-GGUF/blob/8fdc9d526b7ed346b19257551b05816c7912ecc2/LFM2-350M-Q4_0.gguf) · [License](https://huggingface.co/LiquidAI/LFM2-350M/blob/main/LICENSE)
- **Original Gemma 2B Instruct** uses the Gemma Terms of Use. Download the pinned GGUF from its distributor for local use. [Original model](https://huggingface.co/google/gemma-2b-it) · [Pinned GGUF](https://huggingface.co/second-state/Gemma-2b-it-GGUF/tree/5edbf96ca7d2a2cd7b4b83fa8cb1d35ed02a94b8) · [Gemma Terms of Use](https://gemma.ai/resources/terms/)
- **Gemma 2 2B Instruct** lists the Gemma Terms of Use for the original model and GGUF conversion. Download the GGUF from its distributor for local use. [Original model](https://huggingface.co/google/gemma-2-2b-it) · [Pinned GGUF](https://huggingface.co/second-state/gemma-2-2b-it-GGUF/tree/b7d6a1a55228d89cc129757c687384b96781f97e) · [Gemma Terms of Use](https://gemma.ai/resources/terms/)
- **Gemma 3 270M Instruct** uses the Gemma Terms of Use. Download the GGUF from the publisher for local use. [Original model](https://huggingface.co/google/gemma-3-270m-it) · [Pinned GGUF](https://huggingface.co/ggml-org/gemma-3-270m-it-GGUF/blob/e7647be17ae1108f2f605ed061ca0608b171afff/gemma-3-270m-it-Q8_0.gguf) · [Gemma Terms of Use](https://gemma.ai/resources/terms/)
- **Gemma 4 E2B Instruct** and the pinned GGUF files are listed under Apache 2.0. Download the model and projector from the publisher for local use. [Original model](https://huggingface.co/google/gemma-4-E2B-it) · [Pinned GGUF files](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/tree/64ef033dc9f85a88f88e70cceb0a7457366bea64)
- **Gemma 4 26B-A4B Instruct** lists Apache-2.0 for both the original weights and the IQ1_S release. The randomly initialized BF16 reference fixture lists MIT. [Original model](https://huggingface.co/google/gemma-4-26B-A4B-it) · [Pinned IQ1_S GGUF](https://huggingface.co/mradermacher/gemma-4-26B-A4B-it-i1-GGUF/tree/2758390afaf21eff610fa762736f72edab4c7df6) · [BF16 test weights](https://huggingface.co/Bingsu/tiny-random-gemma-4-moe/tree/08a8b497de0040f095c9adda6058c21a201fc2b5)
- **EmbeddingGemma 300M** uses the Gemma Terms of Use. Download the pinned GGUF for local use. [Original model](https://huggingface.co/google/embeddinggemma-300m) · [Pinned GGUF](https://huggingface.co/ggml-org/embeddinggemma-300M-GGUF/tree/0f741b5a6585bd53aeb15cd1372c56f2a0f65e12) · [Gemma Terms of Use](https://gemma.ai/resources/terms/)
- **EmbeddingGemma 2** lists Apache-2.0 for the original model and the GGUF release containing the encoder and projector. [Original model](https://huggingface.co/google/embeddinggemma-2) · [Pinned GGUF](https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/tree/6ea3e3a309d12a4779cfda98b8c19800d2d5da71)
- **TinyGemma3** lists WTFPL for the model and its vision projector. [Model card](https://huggingface.co/ggml-org-dev/tinygemma3-GGUF)
- **Qwen3-VL-2B Instruct** and its vision projector are Apache-2.0. [Pinned GGUF release](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/tree/52d6c8ffea26cc873ac5ad116f8631268d7eb503)
- **Qwen3-ASR-0.6B** and its audio projector are Apache-2.0. The test WAV is an excerpt from John F. Kennedy's public-domain inaugural address. [Pinned GGUF release](https://huggingface.co/ggml-org/Qwen3-ASR-0.6B-GGUF/tree/b98bf4381df3b400b929dcaff0dc83b6dafe221b) · [Recording and rights](https://commons.wikimedia.org/wiki/File:JFK_inaugural_address.ogg)

- **Llama 3.2 1B Instruct** uses the Llama 3.2 Community License. The Q4_0 GGUF is available from its converter. The verified SHA-256 is `fa0390e7c043f89ae1847bd6682d748041a99d4ef3de0e0b27d33b6af97a8be8`. [GGUF](https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/blob/067b946/Llama-3.2-1B-Instruct-Q4_0.gguf) · [License](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct/blob/main/LICENSE.txt)
- **Phi-3 Mini 4K Instruct** is available from Microsoft as a Q4_K_M GGUF under the MIT License. SHA-256 `8a83c7fb9049a9b2e92266fa7ad04933bb53aa1e85136b7b30f1b8000ff2edef`. [Pinned GGUF](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct-gguf/blob/c80d904a71b99a3eaeb8d3dbf164166384c09dc3/Phi-3-mini-4k-instruct-q4.gguf) · [License](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct-gguf/blob/c80d904a71b99a3eaeb8d3dbf164166384c09dc3/LICENSE)
- **Phi-3 Mini 128K Instruct** and QuantFactory's Q4_K_M conversion list the MIT License. SHA-256 `3b27c1a245243b3eadf6db453ddefd419a31e388820824beeba1c60eee17d05e`. [Original model](https://huggingface.co/microsoft/Phi-3-mini-128k-instruct) · [Pinned GGUF](https://huggingface.co/QuantFactory/Phi-3-mini-128k-instruct-GGUF/blob/0cc851bb3014ecd709dbe418684c8d66baa35263/Phi-3-mini-128k-instruct.Q4_K_M.gguf)

- **stories260K** — The original model and its custom 512-token SentencePiece vocabulary are listed as MIT. The bundled little-endian conversion from ggml-org-dev matches the original `tok512.bin` vocabulary and scores. SHA-256 `270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`. [Original model](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K) · [Training and vocabulary](https://huggingface.co/karpathy/tinyllamas/blob/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K/readme.md) · [GGUF revision](https://huggingface.co/ggml-org-dev/stories260K/tree/4fb9893521c60d5a5aea336c7d60e1c09dd39d4c) · [MIT License](licenses/karpathy-MIT.txt)
- **stories15M and stories42M** — The original checkpoints are listed as MIT. The GGUF cards identify their sources and leave the file-wide license unspecified. The converted files include Meta's 32,000-token Llama 2 vocabulary. Section 1 of the Llama 2 Community License requires a license copy and attribution when redistributing it. Download the GGUF files from their distributors. [stories15M original](https://huggingface.co/karpathy/tinyllamas/blob/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories15M.bin) · [stories15M GGUF](https://huggingface.co/ggml-org-dev/stories15M) · [stories42M original](https://huggingface.co/karpathy/tinyllamas/blob/main/stories42M.bin) · [stories42M GGUF](https://huggingface.co/mradermacher/llama2.c-stories42M-GGUF) · [Tokenizer provenance](https://github.com/karpathy/llama2.c#custom-tokenizers) · [Meta download terms](https://github.com/meta-llama/llama#download) · [License](licenses/llama2-community.txt) · [Attribution notice](licenses/NOTICE.stories15M)
- **SmolLM2-135M and SmolLM2-135M-Instruct** — Both originals and the listed GGUF conversions are marked Apache-2.0. [Base original](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) · [Base GGUF](https://huggingface.co/mradermacher/SmolLM2-135M-GGUF) · [Instruct original](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) · [Instruct GGUF](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF) · [Instruct IQ1–IQ3 GGUF](https://huggingface.co/mradermacher/SmolLM2-135M-Instruct-i1-GGUF)
- **Qwen2.5-0.5B-Instruct** — Qwen publishes the original and the official GGUF under Apache-2.0. SHA-256 `7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed`. [Original model](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [Official GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF)
- **Qwen2.5-Coder-0.5B** — Qwen's original model and bartowski's GGUF list Apache-2.0. [Original model](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B) · [Pinned GGUF revision](https://huggingface.co/bartowski/Qwen2.5-Coder-0.5B-GGUF/tree/01c1b8072277dfbfd0d051ec95b7a43bb23d2f6a)
- **Tiny-Moe** — Corianas's original and mradermacher's GGUF are listed as CC BY-NC 4.0. SHA-256 `dd184a47f3fdfb9af47b84519852ca13c3edd74e96af9da361246f62225046d2`. [Original model](https://huggingface.co/Corianas/Tiny-Moe) · [GGUF](https://huggingface.co/mradermacher/Tiny-Moe-GGUF) · [License](https://creativecommons.org/licenses/by-nc/4.0/)
- **Loggenix MoE 0.12B-A0.08B v2** — The original and mradermacher's GGUF are listed as Apache-2.0. SHA-256 `3da69512d5b11ac8842a1393ef1db7e9172e2e5b6b8a0cb1eb5e977f9f44c1b4`. [Original model](https://huggingface.co/kshitijthakkar/loggenix-moe-0.12B-A0.08B-e5-lr5e4-b16-3060-v2-finetuned) · [GGUF](https://huggingface.co/mradermacher/loggenix-moe-0.12B-A0.08B-e5-lr5e4-b16-3060-v2-finetuned-GGUF)
- **Qwen3.5, Qwen3, and DeepSeek-R1 distill** — Qwen3.5 and Qwen3 are listed as Apache-2.0. DeepSeek lists the distill as MIT and identifies its Qwen2.5 base as Apache-2.0. [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-9B) · [Qwen3 GGUF](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF) · [DeepSeek licensing](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B#7-license) · [DeepSeek distill GGUF](https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF)
- **TinyStories training data** — The dataset used by the three `stories` models is published separately under CDLA-Sharing-1.0. [Dataset](https://huggingface.co/datasets/roneneldan/TinyStories) · [License](https://cdla.dev/sharing-1-0/)
