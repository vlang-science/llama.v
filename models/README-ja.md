# サンプルモデル

[English](README.md) · 日本語 · [プロジェクト README](../README-ja.md)

## モデルの選び方

```mermaid
flowchart LR
    accTitle: サンプルモデルの選び方
    choose{"何を試す？"}
    choose -->|"すぐ試す"| tiny["stories260K（同梱）"]
    choose -->|"物語の続きを生成"| stories["stories15M または stories42M"]
    choose -->|"文章の続きを生成"| base["SmolLM2-135M<br/>DistilGPT2"]
    choose -->|"BitNet を試す"| bitnet["BitNet b1.58-large 700M"]
    choose -->|"質問への回答を生成"| chat["初代 Gemma 2B / Gemma 2 2B / Gemma 3 270M / Gemma 4 E2B Instruct<br/>SmolLM2-135M-Instruct<br/>Qwen2.5-0.5B-Instruct<br/>Llama 3.2 1B Instruct<br/>Phi-3 Mini 4K / 128K Instruct"]
    choose -->|"文章の埋め込みを生成"| embedding["EmbeddingGemma 300M / EmbeddingGemma 2"]
    choose -->|"文章・画像・音声・動画を埋め込む"| media_embedding["EmbeddingGemma 2 + mmproj"]
    choose -->|"画像・音声・動画から文章を生成"| gemma4_media["Gemma 4 E2B Instruct + mmproj"]
    choose -->|"コードの穴を埋める"| coder["Qwen2.5-Coder-0.5B"]
    choose -->|"画像付き推論を試す"| vision["TinyGemma3 + mmproj<br/>Qwen3-VL-2B + mmproj"]
    choose -->|"音声を文字起こし"| asr["Qwen3-ASR-0.6B + mmproj"]
    choose -->|"小型の畳み込みモデル"| lfm["LFM2-350M"]
    choose -->|"MoE 推論を試す"| moe["Loggenix MoE（8個中2個）<br/>Tiny-Moe（2個中2個）<br/>Gemma 4 26B-A4B（128個中8個）"]
    choose -->|"新しい Qwen と DeepSeek 蒸留版"| modern["Qwen3.5 0.8B–9B<br/>Qwen3 0.6B<br/>DeepSeek-R1-Distill-Qwen 1.5B"]
```

| GGUF ファイル | 重み形式 | サイズ |
| --- | --- | ---: |
| `stories260K.gguf`（同梱） | F32 | 1.2 MB |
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

## 取得と実行

`llama-v` をビルドしてから、プロジェクトのルートで実行します。クイックスタートでは同梱の `stories260K` を使います。[ビルドとクイックスタート](../README-ja.md#cpu-で実行)

VRAM が限られる場合は、テキストの実行例に `--backend cuda --n-gpu-layers auto` を追加します。CUDA の部分はビルド済みの別の GPU バックエンドにも変更できます。Loggenix や Gemma 4 の MoE では、さらに `--cpu-moe` を指定するとルーティング対象の Expert をホスト側に置けます。未選択の Expert も含む GGUF 全体のマッピング、展開済みの重み、キャッシュを考慮してください。分割ファイルの合計が既定の 12 GiB を超える場合は、`--model-budget-mib` を合計サイズに合わせて指定します。 [層の配置方法](../README-ja.md#cpu-と-gpu-に射影を分散する)

ERNIE 4.5 0.3B Base PT Q8_0 と Pythia 14M Q3_K_M は、CPU で固定版の llama.cpp と比較しました。配布元の固定リビジョン、ライセンス、SHA-256 は比較結果から確認できます。 [テキスト推論の比較](../docs/engine-parity.md#text-decoder-comparisons)

<details>
<summary>TinyGemma3 で画像付き推論</summary>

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

TinyGemma3 は固定版の llama.cpp が使う、CIFAR-10 で学習したテスト用モデルです。
このチェックポイントでは画像1枚につき256位置を使います。
[固定リビジョンの配布ファイル](https://huggingface.co/ggml-org-dev/tinygemma3-GGUF/tree/c2b2bd4f9472312bc448f29abeeb3af76ec00df5)

</details>

<details>
<summary>Qwen3-VL-2B Instruct で画像付き推論</summary>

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

複数の画像を使う場合は `--image` を繰り返し、画像ごとに `<__media__>` を置きます。対応ビルドで `--backend vulkan` または `--backend metal` を指定すると、射影を GPU で実行します。

</details>

<details>
<summary>Qwen3-ASR-0.6B で WAV、FLAC、MPEG Audio を文字起こし</summary>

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

検出した言語が表示され、`<asr_text>` に文字起こしが続きます。対応ビルドで `--backend vulkan`、`--backend metal`、`--backend opencl` を指定すると、行列とベクトルの積を GPU で計算します。

48 kHz ステレオの比較用音声を作成すると、
`--audio` に `models/jfk-48k.wav` または `models/jfk-48k.flac` を渡せます。
CLI は 24 ビットの入力をモノラル 16 kHz に変換します。

```sh
python3 tests/reference/wav_fixtures.py models/jfk.wav models/jfk-48k.wav
flac --verify --no-padding --no-seektable -o models/jfk-48k.flac models/jfk-48k.wav
```

WAV は Microsoft ADPCM と IMA ADPCM にも対応します。`models/jfk.wav` から
各形式の比較用ファイルを作る手順を掲載しています。 [ADPCM の比較手順](../docs/engine-parity.md#wav-adpcm)

`.mp1`、`.mp2`、`.mp3` も `--audio` に直接渡せます。
[Layer I・II の比較手順](../docs/engine-parity.md#mpeg-audio-layers-i-and-ii) · [MP3 の比較手順](../docs/engine-parity.md#mp3)

</details>

<details>
<summary>初代 Gemma 2B Instruct</summary>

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

Gemma のターンマーカーを使い、例の改行を保ってください。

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
<summary>Gemma 4 E2B Instruct に文章・画像・音声・動画を入力</summary>

```bash
revision=64ef033dc9f85a88f88e70cceb0a7457366bea64
file=gemma-4-E2B-it-Q4_0.gguf
curl -fL "https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/resolve/$revision/$file" \
  -o "models/$file" &&
printf '%s  %s\n' '8e30dff3ac4c8434c49a7036fa15564bdbb6044e42bf04550bf1a096ad7e6a52' "models/$file" |
  shasum -a 256 -c - &&
./llama-v -m "models/$file" -c 128 -n 32 --temp 0 \
  -p $'<|turn>user\nフランスの首都を一語で答えてください。<turn|>\n<|turn>model\n<|channel>thought\n<channel|>'
```

[固定版との比較](../docs/engine-parity.md#gemma-4-e2b-instruct)

画像・音声・動画を入力する場合は、同じリビジョンの射影モデルを使います。

```bash
projector=mmproj-gemma-4-E2B-it-Q8_0.gguf
curl -fL "https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/resolve/$revision/$projector" \
  -o "models/$projector" &&
printf '%s  %s\n' '9406f99c16d68cda4f1f0552192dcc99021ea1fc6d2fd50b1dc3ccf30d04b292' "models/$projector" |
  shasum -a 256 -c - &&
./llama-v -m "models/$file" --mmproj "models/$projector" \
  --image photo.png -c 512 -n 128 -p 'この写真には何の動物が写っていますか？'
```

音声は `--audio speech.wav` で指定し、`--audio-stream` を加えると分割して射影します。
動画は FFmpeg と FFprobe をインストールし、`--video clip.mp4` でフレームを抽出します。
複数のファイルはプロンプトに入れる順に指定します。通常の質問には Gemma 4 の会話形式が付きます。
挿入位置を指定する場合や会話形式を直接渡す場合は、ファイルごとに `<__media__>` を置きます。
[マルチモーダル比較](../docs/engine-parity.md#gemma-4-e2b-image-audio-and-video)

</details>

### Qwen3.5-35B-A3B

**実験段階のテキスト推論です。** [配布元の Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF/tree/bc014a17be43adabd7066b7a86075ff935c6a4e2) は 22.02 GB です。[元モデル](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) と GGUF は Apache-2.0 表記です。全重みをマップするため、未選択の Expert も含むファイルとホスト側の作業領域を見込んでください。ディスクの空きとシステム RAM にも余裕が必要です。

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

8 GiB GPU 向けに、重みを最大 6 GiB に制限した例です。空き容量に応じて配置数が下がります。各層のルーターが選んだ 8 個のうち、GPU に配置しなかった Expert は CPU で実行します。Q4_K_M では公開版のテンソル形状で配置を検証しました。35B の全重みを使った RTX 5050 での生成は未検証です。[検証内容](../docs/engine-parity.md#expert-placement-and-device-attention)

動的配置を試すには上のコマンドの `--gpu-experts auto` を `--gpu-experts dynamic` に変更します。GPU の初期予算は同じです。各層で使用頻度に応じて常駐する Expert を入れ替えます。ルーターが選択する数は 8 個のままです。標準エラーに入れ替え回数と転送量（MiB）を表示します。GPU に配置した Expert が 0 個または全数の層では、入れ替えは発生しません。

長い入力には `--gpu-attention` と一緒に `--gpu-kv-type f16` または `--gpu-kv-type q8_0` を指定できます。2,048 トークン分を確保した場合、通常の Attention を行う 10 層の GPU KV 容量は F32 で 80 MiB、F16 で 40 MiB、Q8_0 で 21.25 MiB です。CLI で短い生成を指定すると、確保する行数も減ります。ホストの既定は KV と再帰状態の両方が F32 です。圧縮により回答が変わることがあります。

RAM も節約する場合、上の CUDA の例に `--host-kv-type q8_0` を追加するか、下の Metal の例を使います。GPU Attention も同じ形式を使います。F16 または Q8_0 なら、2,048 トークン分が既定のホストキャッシュ予算 128 MiB に収まります。モデルの重みと GPU メモリは別途必要です。[ホストキャッシュの見積もり](../docs/engine-parity.md#host-kv-storage)

**UD-Q2_K_XL** 版はダウンロード容量が 12.16 GB です。次の Metal の例では GPU の重みを最大 2 GiB に制限します。`--auto` を使うと、指定したコンテキスト長をホストの予算内に調整します。Apple M4 では 6,282 位置分（再帰状態込み 127.99 MiB）を確保し、短い回答を返して正常終了しました。長文での回答品質は未検証です。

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

Apple M4 で UD-Q2_K_XL の全重みを使い、CPU と Metal の 3 形式すべてで固定版 llama.cpp と [先頭 8 トークン](../docs/engine-parity.md#expert-placement-and-device-attention) が一致しました。2 GiB は GPU に配置する重みの上限です。M4 はメモリを共有するため、モデル全体のマッピングと作業領域にも余裕を持たせてください。

### Gemma 4 26B-A4B Instruct MoE

テキスト推論用の IQ1_S GGUF は 8.29 GB です。この例では温度を0にして実行します。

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

[固定版との比較](../docs/engine-parity.md#gemma-4-26b-a4b-instruct-moe)

Vulkan で実行する場合は、Vulkan 対応ビルドで同じコマンドに `--gpu` を追加します。
[GPU ビルドと実行手順](../README-ja.md#gpu-で実行)

<details>
<summary>EmbeddingGemma 300M で文章の埋め込みを生成</summary>

```bash
revision=0f741b5a6585bd53aeb15cd1372c56f2a0f65e12
file=embeddinggemma-300M-Q8_0.gguf
curl -fL "https://huggingface.co/ggml-org/embeddinggemma-300M-GGUF/resolve/$revision/$file" \
  -o "models/$file" &&
printf '%s  %s\n' 'b5ce9d77a3fc4b3b39ccb5643c36777911cc4eb46a66962eadfa3f5f60490d63' "models/$file" |
  shasum -a 256 -c - &&
./llama-v -m "models/$file" --embedding -p '東京の電車'
```

L2 正規化済みの768次元ベクトルが JSON で1本返ります。検索に使う場合は、検索の目的に合わせてクエリと文書の接頭辞を付けます。 [モデルカード](https://huggingface.co/google/embeddinggemma-300m)

</details>

<details>
<summary>EmbeddingGemma 2 で文章・画像・音声・動画の埋め込みを生成</summary>

```bash
revision=6ea3e3a309d12a4779cfda98b8c19800d2d5da71
file=embeddinggemma-2-Q8_0.gguf
curl -fL "https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/resolve/$revision/$file" \
  -o "models/$file" &&
printf '%s  %s\n' '2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135' "models/$file" |
  shasum -a 256 -c - &&
./llama-v -m "models/$file" --embedding -p '東京の電車'
```

画像と音声の重みは同じ射影モデルに含まれます。

```bash
projector=mmproj-embeddinggemma-2-Q8_0.gguf
curl -fL "https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/resolve/$revision/$projector" \
  -o "models/$projector" &&
printf '%s  %s\n' '0531309472a6bc6f4b146c3736eee7795ec9db1903c25490d3c937490cef6dd8' "models/$projector" |
  shasum -a 256 -c - &&
./llama-v -m "models/$file" --embedding --mmproj "models/$projector" \
  --image photo.png -c 1536 -p 'この写真'
```

音声は手元の WAV、FLAC、または MPEG Audio ファイルを指定します。

```bash
./llama-v -m "models/$file" --embedding --mmproj "models/$projector" \
  --audio speech.wav -c 1024 -p '録音したスピーチ'
```

`--audio-stream` を加えると、音声ファイルの射影を分割して行います。
最終バッチとプロンプト全体の処理が終わると、CLI が埋め込みベクトルを JSON で返します。
[固定版との比較](../docs/engine-parity.md#embeddinggemma-2-audio-streaming)

画像・音声・文章を混ぜるときは、ファイルごとに `<__media__>` を置きます。
マーカーはコマンドで `--image` と `--audio` を指定した順に対応します。
マーカーを省くと、指定順にファイルが文章の前に入ります。

```bash
./llama-v -m "models/$file" --embedding --mmproj "models/$projector" \
  --image photo.png --audio speech.wav -c 2048 \
  -p '写真 <__media__> と録音 <__media__>'
```

動画も同じ画像射影モデルを使います。FFmpeg と FFprobe を `PATH` に追加するか、
`--video-ffmpeg-bin-dir` に両方のコマンドがあるディレクトリを指定します。

```bash
./llama-v -m "models/$file" --embedding --mmproj "models/$projector" \
  --video clip.mp4 --video-fps 2 -c 4096 -p '動画 <__media__>'
```

既定では毎秒4フレームを抽出し、5秒間隔で時刻ラベルを入れます。
`--video-timestamp-interval-ms 0` で時刻ラベルを省略できます。
各 `--video` はフレームをまとめて1つのマーカーに対応します。
動画の映像を使い、別の音声を加える場合は `--audio` を指定します。

CLI は既定で L2 正規化済みの768次元ベクトルを JSON で1本返します。入力がコンテキストに収まらないときは `-c` を増やします。 [モデルカード](https://huggingface.co/google/embeddinggemma-2)

</details>

<details>
<summary>DistilGPT2 で文章の続きを生成</summary>

```sh
revision=b41ee4e4e4949dba1b3bed4f89a87198b82f851b
file=distilgpt2.Q4_K_S.gguf
curl -fL "https://huggingface.co/QuantFactory/distilgpt2-GGUF/resolve/$revision/$file" \
  -o "models/$file"
printf '%s  %s\n' ee814e32dc211e5327e7294980a9f42893b03e06c50ee3e3d7c1f70590b183cb "models/$file" \
  | shasum -a 256 -c -
./llama-v -m "models/$file" -c 64 -n 16 -p 'The history of computing began'
```

同じリビジョンの `distilgpt2.Q3_K_S.gguf` と `distilgpt2.Q2_K.gguf` も使えます。取得コマンドのファイル名と照合する SHA-256 を変更してください。

| モデル | SHA-256 |
| --- | --- |
| Q3_K_S | `14b1f437231bac38adaf689f34b9a790befb3bfcef31945d7de4acaab9ce7350` |
| Q2_K | `2814697719664bb69a7e6081d2d23fe0caab81afe8b7982b4220a17532579cbb` |

上記の Q4_K_S ファイルから、Q1_0、Q2_0、MXFP4、NVFP4、F8_E4M3 を比較するための混合形式の GGUF を生成できます。 [再現手順](../docs/engine-parity.md#fp4-fp8-and-low-bit-weights)

同じファイルを固定版の `llama-quantize` で変換した TQ1_0 と TQ2_0 の GGUF も比較できます。 [三値量子化モデルの再現手順](../docs/engine-parity.md#ternary-weights)

</details>

### BitNet b1.58-large 700M

固定リビジョンの Q2_K を取得して文章の続きを生成します。同じファイルから比較用の TQ2_0 版も作れます。 [量子化と検証の手順](../docs/engine-parity.md#bitnet-b158-large)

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
<summary>Qwen2.5-Coder-0.5B でコードの穴を埋める</summary>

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

末尾の区切りトークンに続いて `return a + b` が生成されます。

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

1 回目は LongRoPE の短い系列用の係数を使います。2 回目は元の 4,096 位置を超える容量を指定して KV キャッシュを拡張し、長い系列用の係数を使います。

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

Q4_0 または F32 を使う場合は、`file` を上の表のファイル名に変更します。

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
<summary>SmolLM2-135M（Base）</summary>

```sh
curl -fL 'https://huggingface.co/mradermacher/SmolLM2-135M-GGUF/resolve/bf92313aa80eb55329ae75ccce3743101784c802/SmolLM2-135M.Q8_0.gguf' \
  -o models/SmolLM2-135M.Q8_0.gguf
./llama-v -m models/SmolLM2-135M.Q8_0.gguf -p 'The capital of France is' -n 20
```

</details>

<details>
<summary>SmolLM2-135M-Instruct</summary>

会話用の特殊トークンを含むプロンプトを渡します。`$'…'` は Bash と Zsh で改行を含む文字列を作る記法です。

```sh
curl -fL 'https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q8_0.gguf' \
  -o models/SmolLM2-135M-Instruct-Q8_0.gguf
./llama-v -m models/SmolLM2-135M-Instruct-Q8_0.gguf -n 20 \
  -p $'<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n'
```

同じリビジョンの `SmolLM2-135M-Instruct-IQ4_XS.gguf` も使えます。例のファイル名を置き換え、SHA-256 `d766661c2e39c3da78d8eddf15287af263dce1eedc1c9c8093ed8e54eb067dbc` で照合してください。 [固定版 IQ4_XS](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/blob/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-IQ4_XS.gguf)

IQ1・IQ2・IQ3 の版を選び、対応する SHA-256 で照合します。配布名が `IQ2_S` の版には IQ2_XS と IQ3_S の重みが混在します。 [固定版 IQ1〜IQ3](https://huggingface.co/mradermacher/SmolLM2-135M-Instruct-i1-GGUF/tree/dc91499c6f39cc4082b132cd734c46a1a9b9ab9f)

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

Vulkan 対応のビルドで `--gpu` を指定し、ChatML 形式のプロンプトを渡します。Bash と Zsh の `$'…'` 構文でプロンプト内の改行を指定できます。 [Vulkan ビルド手順](../README-ja.md#gpu-で実行)

```sh
revision=6dd44a1fb35d11b5d1b28902876ce3cc9e882d0e
file=qwen2.5-0.5b-instruct-q4_0.gguf
curl -fL "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/$revision/$file" \
  -o "models/$file"
./llama-v --gpu -m "models/$file" -n 8 \
  -p $'<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat is 2 + 2? Answer with a single number.<|im_end|>\n<|im_start|>assistant\n'
```

`4` を生成して終了します。CPU で実行する場合は `--gpu` を外します。

</details>

<details>
<summary>Tiny-Moe</summary>

この Llama 系 MoE はトークンごとに2つのエキスパートを両方使います。Vulkan 対応のビルドでは `--gpu` を追加すると、行列とベクトルの積を GPU で計算できます。 [Vulkan ビルド手順](../README-ja.md#gpu-で実行)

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

この Qwen3 MoE の公開設定では、各層でトークンごとに8個中2個のエキスパートを選びます。Vulkan 対応ビルドで `--gpu` を指定します。CPU で実行する場合は `--gpu` を外します。 [Vulkan ビルド手順](../README-ja.md#gpu-で実行)

```sh
revision=25e996f18dc6577e8740e48005de7a9407503a1c
source_file=loggenix-moe-0.12B-A0.08B-e5-lr5e4-b16-3060-v2-finetuned.Q8_0.gguf
file=loggenix-moe-0.12B-A0.08B-v2.Q8_0.gguf
curl -fL "https://huggingface.co/mradermacher/loggenix-moe-0.12B-A0.08B-e5-lr5e4-b16-3060-v2-finetuned-GGUF/resolve/$revision/$source_file" \
  -o "models/$file"
./llama-v --gpu -m "models/$file" -n 22 \
  -p $'<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
```

上記のファイルから、ルーティング付きエキスパートの重みを TQ1_0 と TQ2_0 に変換して比較できます。 [再現手順](../docs/engine-parity.md#ternary-weights)

</details>

<details>
<summary>Qwen3.5 0.8B / 2B / 4B / 9B</summary>

`size` で `0.8B`、`2B`、`4B`、`9B` から選びます。GPU で実行するには Vulkan 対応ビルドを使います。CPU で実行する場合は `--gpu` を外します。 [Vulkan ビルド手順](../README-ja.md#gpu-で実行)

`--until-answer` は質問文から ChatML を組み立てて `<think>` を開きます。思考は最大96トークンとし、回答用の枠を残します。上限までにモデルが思考を終えない場合は、llama.v が `</think>` を補い、モデルに回答を生成させます。デフォルトは `-n auto` です。思考と回答を合わせた生成数に上限を設ける場合は `-n N` を追加します。

回答中に短いトークン列が3回連続で繰り返されると、`--until-answer` は最初の1回を表示して停止します。ほかの生成モードではモデルの終了トークンとトークン数の上限に従います。

モデル自身が思考を終えるまで生成するには `--thinking -n auto` を使います。0.8B では同じ思考を繰り返し、コンテキストの上限に達する場合があります。ChatML を手書きするときは `<think>` の前にバックスラッシュを付けません。すぐに回答を生成するには、アシスタントのプロンプトを `<think>\n\n</think>\n\n` で終えます。 [Qwen3.5 のモデルカード](https://huggingface.co/Qwen/Qwen3.5-0.8B#thinking-mode) · [チャットテンプレート](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/chat_template.jinja)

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
  -p '2+2を答えて下さい。'
```

</details>

<details>
<summary>Qwen3 0.6B</summary>

Qwen3 の小型モデルです。以下のプロンプトは思考トークンを省略する形式です。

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

Qwen2.5 をベースとする DeepSeek の蒸留モデルです。以下は思考を開始するマーカーを含んだプロンプトです。

```sh
revision=9cc28b17e86fa2415fcb070f8ee5ec27c965aa61
file=DeepSeek-R1-Distill-Qwen-1.5B-Q4_0.gguf
curl -fL "https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF/resolve/$revision/$file" \
  -o "models/$file"
./llama-v --gpu -m "models/$file" -c 256 -n 64 --temp 0.6 --seed 42 \
  -p $'<｜User｜>What is 2 + 2?<｜Assistant｜><think>\n'
```

</details>

## 出典とライセンス

- **BitNet b1.58-large 700M** は元モデルと mradermacher の GGUF の両方で MIT ライセンスと表記されています。 [元モデル](https://huggingface.co/1bitLLM/bitnet_b1_58-large) · [固定版 GGUF](https://huggingface.co/mradermacher/bitnet_b1_58-large-GGUF/tree/24e25d406a8cab0a9078c00fe13d459195b23915)
- **DistilGPT2** の元モデルと QuantFactory の GGUF は Apache-2.0 です。 [元モデル](https://huggingface.co/distilbert/distilgpt2) · [固定版 GGUF](https://huggingface.co/QuantFactory/distilgpt2-GGUF/blob/b41ee4e4e4949dba1b3bed4f89a87198b82f851b/distilgpt2.Q4_K_S.gguf)

- **LFM2-350M** は Liquid AI の LFM 1.0 ライセンスで配布されています。検証した SHA-256 は `8e3ebc1c608dc8683adf8c3b3e6a40e2f4eab22aa33b908bff2ac03a1c16d796` です。 [GGUF](https://huggingface.co/LiquidAI/LFM2-350M-GGUF/blob/8fdc9d526b7ed346b19257551b05816c7912ecc2/LFM2-350M-Q4_0.gguf) · [ライセンス](https://huggingface.co/LiquidAI/LFM2-350M/blob/main/LICENSE)
- **初代 Gemma 2B Instruct** には Gemma の利用規約が適用されます。配布元から固定版 GGUF を取得してローカルで実行します。 [原本](https://huggingface.co/google/gemma-2b-it) · [固定版 GGUF](https://huggingface.co/second-state/Gemma-2b-it-GGUF/tree/5edbf96ca7d2a2cd7b4b83fa8cb1d35ed02a94b8) · [利用規約](https://gemma.ai/resources/terms/)
- **Gemma 2 2B Instruct** の原本と GGUF は Gemma Terms of Use 表記です。配布元から GGUF を取得してローカルで実行します。 [原本](https://huggingface.co/google/gemma-2-2b-it) · [固定版 GGUF](https://huggingface.co/second-state/gemma-2-2b-it-GGUF/tree/b7d6a1a55228d89cc129757c687384b96781f97e) · [利用規約](https://gemma.ai/resources/terms/)
- **Gemma 3 270M Instruct** には Gemma の利用規約が適用されます。GGUF は配布元から取得してローカルで使います。 [原本](https://huggingface.co/google/gemma-3-270m-it) · [GGUF の固定リビジョン](https://huggingface.co/ggml-org/gemma-3-270m-it-GGUF/blob/e7647be17ae1108f2f605ed061ca0608b171afff/gemma-3-270m-it-Q8_0.gguf) · [Gemma の利用規約](https://gemma.ai/resources/terms/)
- **Gemma 4 E2B Instruct** の原本と固定版 GGUF は Apache 2.0 表記です。テキストモデルと射影モデルは配布元から取得してローカルで実行します。 [原本](https://huggingface.co/google/gemma-4-E2B-it) · [固定版 GGUF](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/tree/64ef033dc9f85a88f88e70cceb0a7457366bea64)
- **Gemma 4 26B-A4B Instruct** は Google の原本と IQ1_S の配布元で Apache-2.0 と表記されています。比較用のランダム初期化 BF16 GGUF は MIT 表記です。 [原本](https://huggingface.co/google/gemma-4-26B-A4B-it) · [固定版 IQ1_S](https://huggingface.co/mradermacher/gemma-4-26B-A4B-it-i1-GGUF/tree/2758390afaf21eff610fa762736f72edab4c7df6) · [検証用 BF16](https://huggingface.co/Bingsu/tiny-random-gemma-4-moe/tree/08a8b497de0040f095c9adda6058c21a201fc2b5)
- **EmbeddingGemma 300M** には Gemma の利用規約が適用されます。配布元から固定版 GGUF を取得してローカルで実行します。 [原本](https://huggingface.co/google/embeddinggemma-300m) · [固定版 GGUF](https://huggingface.co/ggml-org/embeddinggemma-300M-GGUF/tree/0f741b5a6585bd53aeb15cd1372c56f2a0f65e12) · [利用規約](https://gemma.ai/resources/terms/)
- **EmbeddingGemma 2** は、原本と、エンコーダー・射影モデルを含む GGUF の配布元で Apache-2.0 と表記されています。 [原本](https://huggingface.co/google/embeddinggemma-2) · [固定版 GGUF](https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/tree/6ea3e3a309d12a4779cfda98b8c19800d2d5da71)
- **TinyGemma3** のモデルと画像射影 GGUF は WTFPL 表記です。 [モデルカード](https://huggingface.co/ggml-org-dev/tinygemma3-GGUF)
- **Qwen3-VL-2B Instruct** と画像射影 GGUF は Apache-2.0 表記です。 [固定 GGUF リリース](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/tree/52d6c8ffea26cc873ac5ad116f8631268d7eb503)
- **Qwen3-ASR-0.6B** と音声射影 GGUF は Apache-2.0 表記です。テスト用 WAV はパブリックドメインのジョン・F・ケネディ大統領就任演説の抜粋です。 [固定 GGUF リリース](https://huggingface.co/ggml-org/Qwen3-ASR-0.6B-GGUF/tree/b98bf4381df3b400b929dcaff0dc83b6dafe221b) · [録音と権利表記](https://commons.wikimedia.org/wiki/File:JFK_inaugural_address.ogg)

- **Llama 3.2 1B Instruct** は Llama 3.2 Community License で配布されています。Q4_0 GGUF は変換版の配布ページから取得できます。検証した SHA-256 は `fa0390e7c043f89ae1847bd6682d748041a99d4ef3de0e0b27d33b6af97a8be8` です。 [GGUF](https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/blob/067b946/Llama-3.2-1B-Instruct-Q4_0.gguf) · [ライセンス](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct/blob/main/LICENSE.txt)
- **Phi-3 Mini 4K Instruct** の Q4_K_M GGUF は Microsoft が MIT ライセンスで公開しています。SHA-256 は `8a83c7fb9049a9b2e92266fa7ad04933bb53aa1e85136b7b30f1b8000ff2edef` です。 [固定 GGUF](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct-gguf/blob/c80d904a71b99a3eaeb8d3dbf164166384c09dc3/Phi-3-mini-4k-instruct-q4.gguf) · [ライセンス](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct-gguf/blob/c80d904a71b99a3eaeb8d3dbf164166384c09dc3/LICENSE)
- **Phi-3 Mini 128K Instruct** の原本と QuantFactory の Q4_K_M GGUF は MIT 表記です。SHA-256 は `3b27c1a245243b3eadf6db453ddefd419a31e388820824beeba1c60eee17d05e` です。 [原本](https://huggingface.co/microsoft/Phi-3-mini-128k-instruct) · [固定 GGUF](https://huggingface.co/QuantFactory/Phi-3-mini-128k-instruct-GGUF/blob/0cc851bb3014ecd709dbe418684c8d66baa35263/Phi-3-mini-128k-instruct.Q4_K_M.gguf)

- **stories260K** — 原本は独自の 512 トークンの SentencePiece 語彙を含めて MIT 表記です。ggml-org-dev が配布するリトルエンディアンの変換版を同梱し、語彙とスコアを原本の `tok512.bin` と照合しました。SHA-256 は `270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d` です。[原本](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K) · [学習と語彙](https://huggingface.co/karpathy/tinyllamas/blob/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K/readme.md) · [GGUF の固定リビジョン](https://huggingface.co/ggml-org-dev/stories260K/tree/4fb9893521c60d5a5aea336c7d60e1c09dd39d4c) · [MIT ライセンス](licenses/karpathy-MIT.txt)
- **stories15M と stories42M** — 原本は MIT 表記です。GGUF の配布ページには変換元が記載され、ファイル全体のライセンスは未指定です。変換版は Meta 由来の 32,000 トークンの語彙を含み、その再配布時は Llama 2 Community License の第 1 条に基づくライセンスの写しと帰属表示が必要です。GGUF は配布元から取得します。[stories15M 原本](https://huggingface.co/karpathy/tinyllamas/blob/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories15M.bin) · [stories15M GGUF](https://huggingface.co/ggml-org-dev/stories15M) · [stories42M 原本](https://huggingface.co/karpathy/tinyllamas/blob/main/stories42M.bin) · [stories42M GGUF](https://huggingface.co/mradermacher/llama2.c-stories42M-GGUF) · [語彙の出典](https://github.com/karpathy/llama2.c#custom-tokenizers) · [Meta の配布案内](https://github.com/meta-llama/llama#download) · [ライセンス](licenses/llama2-community.txt) · [帰属表示](licenses/NOTICE.stories15M)
- **SmolLM2-135M と SmolLM2-135M-Instruct** — 両モデルの原本と掲載の GGUF は Apache-2.0 表記です。 [Base 原本](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) · [Base GGUF](https://huggingface.co/mradermacher/SmolLM2-135M-GGUF) · [Instruct 原本](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) · [Instruct GGUF](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF) · [Instruct IQ1–IQ3 GGUF](https://huggingface.co/mradermacher/SmolLM2-135M-Instruct-i1-GGUF)
- **Qwen2.5-0.5B-Instruct** — Qwen が公開する原本と公式 GGUF は Apache-2.0 表記です。SHA-256 は `7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed` です。[原本](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [公式 GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF)
- **Qwen2.5-Coder-0.5B** — Qwen の原本と bartowski の GGUF は Apache-2.0 表記です。 [原本](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B) · [GGUF の固定リビジョン](https://huggingface.co/bartowski/Qwen2.5-Coder-0.5B-GGUF/tree/01c1b8072277dfbfd0d051ec95b7a43bb23d2f6a)
- **Tiny-Moe** — Corianas の原本と mradermacher の GGUF は CC BY-NC 4.0 表記です。SHA-256 は `dd184a47f3fdfb9af47b84519852ca13c3edd74e96af9da361246f62225046d2` です。 [原本](https://huggingface.co/Corianas/Tiny-Moe) · [GGUF](https://huggingface.co/mradermacher/Tiny-Moe-GGUF) · [ライセンス](https://creativecommons.org/licenses/by-nc/4.0/)
- **Loggenix MoE 0.12B-A0.08B v2** — 原本と mradermacher の GGUF は Apache-2.0 表記です。SHA-256 は `3da69512d5b11ac8842a1393ef1db7e9172e2e5b6b8a0cb1eb5e977f9f44c1b4` です。 [原本](https://huggingface.co/kshitijthakkar/loggenix-moe-0.12B-A0.08B-e5-lr5e4-b16-3060-v2-finetuned) · [GGUF](https://huggingface.co/mradermacher/loggenix-moe-0.12B-A0.08B-e5-lr5e4-b16-3060-v2-finetuned-GGUF)
- **Qwen3.5 / Qwen3 / DeepSeek-R1 蒸留版** — Qwen3.5 と Qwen3 は Apache-2.0 表記です。DeepSeek は蒸留版を MIT と表記し、ベースの Qwen2.5 が Apache-2.0 であることを記載しています。 [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-9B) · [Qwen3 GGUF](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF) · [DeepSeek のライセンス](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B#7-license) · [DeepSeek 蒸留版 GGUF](https://huggingface.co/bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF)
- **TinyStories の学習データ** — 3 つの `stories` モデルに使われたデータセットは、CDLA-Sharing-1.0 で別途配布されています。[データセット](https://huggingface.co/datasets/roneneldan/TinyStories) · [ライセンス](https://cdla.dev/sharing-1-0/)
