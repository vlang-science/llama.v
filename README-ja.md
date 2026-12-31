<div align="center">
  <p>
    <img
      width="160"
      height="160"
      src="assets/llama-v-logo.svg"
      alt="llama.v logo"
    >
  </p>
  <h1>llama.v</h1>

Created and led by [@james-yusuke](https://github.com/james-yusuke) (`Yuu`) · Part of [Vlang Science](https://github.com/vlang-science)

[English](README.md) · 日本語 ·
[Vlang Science](https://github.com/vlang-science) ·
[Portal](https://vlang-science.github.io/llama.v/) ·
[Project #9](https://github.com/orgs/vlang-science/projects/9) ·
[Maintainers](MAINTAINERS.md)

[![CI](https://github.com/vlang-science/llama.v/actions/workflows/ci.yml/badge.svg)](https://github.com/vlang-science/llama.v/actions/workflows/ci.yml)
[![Portal](https://img.shields.io/badge/Portal-llama.v-0F766E?logo=githubpages&logoColor=white)](https://vlang-science.github.io/llama.v/)
[![Project #9](https://img.shields.io/badge/Project-%239-2563EB?logo=github&logoColor=white)](https://github.com/orgs/vlang-science/projects/9)
[![V 0.5.3+](https://img.shields.io/badge/V-0.5.3%2B-5D87BF?logo=v&logoColor=white)](https://vlang.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

Llama、Qwen、Gemma、GPT-2、LFM2 などの小型 GGUF モデルで文章を生成する V 言語の CLI です。CPU、Vulkan、NVIDIA CUDA、Apple Metal、OpenCL で線形射影を実行できます。

## CPU で実行

V 0.5.3 のリビジョン `ed03b9e` で動作確認しています。`v install --locked` で VTL とその推移依存を固定バージョンで取得します。約 1.2 MB の `stories260K.gguf` を同梱しています。

```sh
v install --locked
v -prod -o llama-v .
./llama-v -m models/stories260K.gguf -p 'Once upon a time' -n 32
```

```text
Once upon a time, there was a little girl named Lily. She loved to play outside in the park. One day, she saw
```

`-n N` は最大生成トークン数です。`-n auto` または `--auto` を指定すると、モデルの終了トークンか、キャッシュ内で使えるコンテキストの上限まで生成します。`--temp 0.8 --seed 42` でシード付きのサンプリングを使えます。オプション一覧は `./llama-v --help` で表示します。

シード付き実行に `--top-k 40 --top-p 0.95 --min-p 0.05` を加えると候補を絞れます。`--samplers 'penalties;top-k;top-p;min-p;temperature'` で適用順を指定できます。温度の既定値は 0 です。V の `engine.new_sampler` でも同じ処理を使え、シードと受け入れたトークンの履歴をサンプラーごとに保持します。

`--mirostat 1` または `--mirostat 2` と正の `--temp` を組み合わせると、候補数を生成中に調整できます。`--mirostat-tau` で目標のサプライザル、`--mirostat-eta` で学習率を設定します。

`--dry-multiplier 1.5` を指定すると、直近のトークン列の繰り返しを延長する候補が選ばれにくくなります。`--dry-allowed-length` で許容する繰り返し長、`--dry-penalty-last-n` で調べる履歴の長さを指定できます。`--dry-sequence-breaker TEXT` を繰り返すと既定の境界を置き換えられ、`--dry-sequence-breaker none` で境界を空にできます。

`--samplers 'min-p;adaptive-p' --min-p 0.03 --adaptive-target 0.2` は目標確率に近いトークンを選びやすくします。`--adaptive-decay` で採用トークンの確率を目標へ反映する速さを調整できます。

穴埋め推論には `--samplers 'top-k;infill;temperature' --top-k 8` を使います。前後のテキストとモデル固有の区切りトークンを `--prompt` に渡します。V では `model.infill_vocabulary()` の戻り値を `SamplerOptions.infill_vocab` に設定し、`.infill` ステージを指定します。 [Qwen2.5-Coder の実行例](models/README-ja.md#取得と実行)

`--grammar` または `--grammar-file` を指定すると、生成部分に GBNF 文法を適用できます。開始ルールは既定で `root` です。`--grammar-root` で変更できます。V API からは `model.new_grammar` で利用できます。

```sh
./llama-v -m models/stories260K.gguf -n auto -p 'Output: ' \
  --grammar 'root ::= "{\"ok\":true}"'
```

`--grammar-trigger-word TEXT` または `--grammar-trigger-token ID` を加えると、指定した文字列やトークンが生成されるまで文法の適用を待ちます。トリガー自体も文法に含めます。V API では `GrammarOptions` で指定できます。

`--json-schema` または `--json-schema-file` は JSON Schema を GBNF に変換します。V では `model.new_json_schema_grammar` でサンプリングに制約を適用でき、`engine.json_schema_to_grammar` で GBNF のソースを取得できます。[対応している制約](docs/engine-parity.md#reproduce-the-reference)

```sh
./llama-v -m models/stories260K.gguf -n auto -p 'Output: ' \
  --json-schema '{"properties":{"ok":{"const":true}},"required":["ok"]}'
```

Qwen3 系で `--thinking` を指定すると、`-p` の質問文から思考用のプロンプトを組み立てます。`--until-answer` は思考を有効にし、回答用の枠を確保します。`--until-answer` のデフォルトの生成モードは `auto` です。 [Qwen3.5 の実行例](models/README-ja.md#取得と実行)

## 画像付き入力

TinyGemma3、Qwen3-VL-2B、EmbeddingGemma 2 では `--mmproj` と `--image` で画像を入力できます。
複数の画像は `--image` を繰り返し、プロンプトに画像ごとの `<__media__>` を置きます。
マーカーを省略すると画像が文章の前に入ります。画像から得られる位置もコンテキスト長に含まれます。
[モデルの取得と実行](models/README-ja.md#取得と実行)

V API では `model.open_image_projector` で射影モデルを開き、`RgbImage` を変換します。
`model.prepare_image_prompt` で文章と画像を組み合わせ、`context.decode_image_prompt` で推論します。
Qwen3-VL では、プロンプトの `token_count` が必要な KV キャッシュの行数、
`position_count` が次の RoPE 位置を返します。
CLI は V 標準の `stbi` モジュールで画像ファイルをデコードします。

## 音声の文字起こし

Qwen3-ASR-0.6B は `--mmproj` と `--audio` で WAV、ネイティブ FLAC、
MPEG Audio Layer I〜III（`.mp1`、`.mp2`、`.mp3`）を文字起こしします。
WAV はリトルエンディアンの PCM、IEEE 浮動小数点、G.711 の A-law と μ-law、
4 ビットの Microsoft ADPCM と IMA ADPCM に対応します。
音声はモノラル 16 kHz に変換します。
複数の音声を渡すには `--audio` を繰り返します。プロンプト内で音声の位置を
指定するには、音声ごとに `<__media__>` を置きます。コンテキストには音声の位置と
入力・生成トークンが収まる必要があります。 [モデルの取得と実行](models/README-ja.md#取得と実行)

V API では `engine.decode_audio` でモノラル 16 kHz のサンプルを得ます。
`model.open_audio_projector` で射影モデルを開き、`projector.encode` に渡します。
`model.prepare_audio_prompt` で音声とテキストを組み合わせ、
`context.decode_audio_prompt` で推論します。 [固定版との比較](docs/engine-parity.md#qwen3-asr-audio-comparison)

## 埋め込み

```sh
./llama-v -m models/stories260K.gguf --embedding --pooling mean -p 'Once upon a time'
```

`--embedding` は入力の埋め込みベクトルを JSON で出力します。`--pooling none` はトークンごとに1本、`mean`、`cls`、`last` は入力全体で1本返します。CLI は既定で L2 正規化を適用します。元の値を得るには `--embd-normalize -1` を指定します。V API では `model.embed` にトークン ID を渡せます。

EmbeddingGemma 300M と EmbeddingGemma 2 は、CLI の `--embedding` と V API の `Model.embed` でテキストの埋め込みを生成できます。どちらも双方向アテンションを使い、既定の平均プーリングで768次元のベクトルを返します。
EmbeddingGemma 2 は文章・画像・音声をまとめて埋め込みにできます。CLI では `--embedding` と `--mmproj` を指定し、`<__media__>` マーカーの順に `--image` と `--audio` を並べます。V API では `MediaInput` の配列を `Model.prepare_media_prompt` に渡し、得られたプロンプトを `Model.embed_media_prompt` で処理します。 [モデルの取得と実行例](models/README-ja.md#取得と実行)

`--audio-stream` を加えると、音声ファイルを分割して射影してから埋め込みを返します。V API で逐次入力する場合は `Model.open_audio_stream` で開き、モノラル 16 kHz の PCM を `push` して `step` で射影行を受け取ります。途中で区切る場合は `flush(false)`、入力を終える場合は `flush(true)` を呼び、その後 `step` を実行します。 [固定版との比較](docs/engine-parity.md#embeddinggemma-2-audio-streaming)

FFmpeg と FFprobe が使える環境では、`--video FILE` で動画のフレームも同じ入力に追加できます。V API では射影済みのフレームから `new_video_embedding` で `VideoEmbedding` を作成できます。 [動画の実行例](models/README-ja.md#取得と実行)

## 投機デコード

```sh
./llama-v -m models/SmolLM2-135M-Instruct-Q8_0.gguf \
  --model-draft models/SmolLM2-135M.Q8_0.gguf --spec-draft-n-max 4 \
  -p 'Once upon a time' -n 32
```

ドラフトとターゲットの GGUF には互換性のあるトークン ID が必要です。出力はターゲット側のサンプラーと文法で決まります。`--until-answer` では、回答用の予算を確保する既存の処理を保つため、思考が終わってからドラフトを使います。

`--spec-draft-sampling probabilistic` を指定すると、ドラフトを確率で選び、確率比で採否を決めます。棄却時はターゲットの残余確率からトークンを選びます。このモードは `--seed` を固定すると再現できます。

`--spec-type ngram-simple` はトークン履歴内の繰り返しから候補を作り、モデル1つで動きます。`--spec-ngram-simple-size-n` で照合する末尾の長さを、`--spec-ngram-simple-size-m` で候補列の上限を指定できます。ドラフトモデルと `--spec-type ngram-simple,draft-simple` を指定すると、履歴を先に検索します。

`ngram-map-k` はトークン履歴に索引を作り、キーごとに前回採用されたトークン数で次の候補長を調整します。`ngram-map-k4v` はキーごとに最大4つの続き方を記録し、出現頻度から候補を出すか判定します。各モードの `--spec-ngram-map-…-size-n` と `--spec-ngram-map-…-size-m` で照合長と候補長を設定でき、`--spec-ngram-map-k4v-min-hits` で候補を出すまでの最小照合回数を指定できます。

`ngram-mod` は固定サイズのハッシュテーブルから続きのトークンを順に探します。既定の照合長は24トークンです。`--spec-ngram-mod-n-match` で照合長を、`--spec-ngram-mod-n-min` と `--spec-ngram-mod-n-max` で候補長の範囲を指定します。V の `NgramMod.new_sequence()` で索引を共有し、採用数の履歴を系列ごとに持てます。

`--spec-type ngram-cache` は現在の履歴、保存した動的キャッシュ、静的コーパスの順に検索し、最大8トークンを提案します。`--lookup-cache-dynamic PATH` で実行間の出現回数を保存・更新し、`--lookup-cache-static PATH` で静的キャッシュを読み込みます。どちらも固定版 llama.cpp のファイル形式に対応し、モデルと同じトークナイザーのトークン ID を使います。

## LoRA アダプター

`--lora adapter.gguf` は倍率 1 で適用します。`--lora-scaled adapter.gguf:0.6` で倍率を指定でき、フラグを繰り返すと同じベースモデル用のアダプターを合成できます。

```sh
./llama-v -m base.gguf --lora-scaled adapter.gguf:0.6 -p 'Once upon a time'
```

V API では `model.load_lora` で読み込み、コンテキストや `model.embed` に `LoraSelection` を渡します。アダプターは読み込んだモデルに属します。コンテキストの状態を復元するときは同じアダプターと倍率を指定します。

aLoRA は、プロンプト内で最後に一致した起動トークン列の先頭から適用します。V API では `decode_prompt` で同じ処理を使えます。`set_loras` を使うと、すでに計算したキャッシュを保持したまま、次のデコードに適用するアダプターを切り替えられます。

## 制御ベクトル

`--control-vector vector.gguf` は倍率 1 で適用します。`--control-vector-scaled vector.gguf:0.75` で倍率を指定できます。複数ファイルを指定すると、対象ブロックごとに倍率を掛けたベクトルを加算します。`--control-vector-layer-range 2 4` はブロック 2 から 4 までを指定します。GGUF の `direction.N` にはモデルの埋め込み幅と同じ F32 ベクトルを格納します。ブロック 0 には適用しません。

V API では `model.load_control_vectors` で読み込みと合成を行い、コンテキスト作成時や `model.embed` に `control_vector` として渡します。`set_control_vector` は計算済みのキャッシュを保持したまま、次のデコードから適用するベクトルを切り替えます。状態の復元には同じ制御ベクトルが必要です。

## GPU で実行

バックエンドは `--backend vulkan`、`--backend cuda`、`--backend metal`、`--backend opencl` で指定できます。`--gpu` は Vulkan、CUDA、Metal、OpenCL の順で、ビルドに含まれる最初の GPU バックエンドを選びます。

```mermaid
flowchart TB
    accTitle: 文章生成時の CPU と GPU の役割
    input["プロンプトと GGUF モデル"] --> host["CPU で推論<br/>トークン化・正規化<br/>RoPE・再帰状態<br/>KV の控え"]
    host <-->|"--gpu-attention"| attn["GPU の因果 Attention<br/>KV キャッシュを保持"]
    host --> text["CPU<br/>トークンを選択・デコード"]
    host <-->|"射影と出力ロジット"| backend["行列とベクトルの積"]
    backend -->|"--backend cpu"| cpu["VTL と GGUF 量子化演算"]
    backend -->|"--backend vulkan"| vulkan["VTL テンソルと VSL のシェーダー実行"]
    backend -->|"--backend cuda"| cuda["NVIDIA ドライバーと組み込み PTX"]
    backend -->|"--backend metal"| metal["Metal フレームワークと組み込みシェーダー"]
    backend -->|"--backend opencl"| opencl["OpenCL ランタイムと組み込みカーネル"]
```

### CPU と GPU に射影を分散する

モデルが空き VRAM に収まらない場合は、GPU 対応ビルドで `--n-gpu-layers auto` を指定します。モデルの重みを GPU に転送する前に GGUF のテンソルサイズを調べ、末尾から収まる層数を決めます。たとえば全40層で24層を指定すると、0〜15層を CPU、16〜39層を GPU が担当します。

```sh
./llama-v --backend cuda --n-gpu-layers auto -m models/Qwen3.5-0.8B-Q4_0.gguf -c 256 -n 32 -p 'Hello'
./llama-v --backend vulkan --n-gpu-layers 2 -m models/stories260K.gguf -p 'Once upon a time' -n 8
```

| オプション | 動作 |
| --- | --- |
| `--n-gpu-layers 0` | `--gpu` が指定されていても CPU のみで実行します。 |
| `--n-gpu-layers N` | 末尾 N 層の射影を GPU に配置します。指定した層数が収まらない場合はプロンプト処理前にエラーを返します。 |
| `--n-gpu-layers auto` | GPU の作業領域と余裕分を見込み、確保に失敗すると配置を縮小して再試行します。0層になる場合もあります。 |
| `--gpu-experts auto` | GPU 担当の MoE 層ごとに、ID 0 から同じ個数の Expert を空き容量に合わせて配置します。 |
| `--gpu-experts dynamic` | `auto` と同じ予算で開始し、各層で最近よく選ばれる Expert に GPU の枠を入れ替えます。 |
| `--gpu-experts 0,3,7` | 各 GPU 担当層で指定 ID の Expert を GPU に置きます。ルーターの選択数や選択方法は変わりません。 |
| `--gpu-attention` | GPU 担当層の通常の因果 Attention を GPU で計算し、KV キャッシュを GPU に保持します。 |
| `--host-kv-type TYPE` | RAM に保持するキーと値の形式を `f32`（既定）、`f16`、`q8_0` から選びます。CPU 単独でも GPU 併用時でも使えます。 |
| `--gpu-kv-type TYPE` | `--gpu-attention` で使う GPU の KV 形式です。省略するとホストと同じ形式になります。 |
| `--cpu-moe` | 層数指定と併用すると、ルーターの射影は各層の配置に従い、選ばれた Expert は CPU で実行します。 |
| `--gpu-budget-mib N` | GPU に配置する重みの上限を MiB で指定します。別途、作業領域と余裕分も空きメモリに収めます。 |

正の層数または `auto` を指定してバックエンドを省略すると、ビルドに含まれる最初の GPU バックエンドを選びます。`--n-gpu-layers` を省略した場合は従来の動作です。V API では `engine.open_model` に `backend: .cuda, n_gpu_layers: -1` を渡すと自動配置になります。`cpu_moe: true` でルーティング対象の Expert を RAM に置けます。

GPU Attention と Expert 配置は `--n-gpu-layers` に正の数か `auto` を指定して使います。`--gpu-experts` と `--cpu-moe` は併用できません。V API では `gpu_experts: []int{}` で自動配置、`gpu_attention: true` で単一系列の GPU Attention を有効にします。複数系列のバッチでは `--gpu-attention` を省略して CPU の Attention を使います。

単一系列で RAM を節約するには `--host-kv-type q8_0` を指定します。`--gpu-attention` と併用すると、GPU にも圧縮した行をそのまま転送します。`--gpu-kv-type` は省略するか、ホストの圧縮形式に合わせてください。GPU 側だけを圧縮するには、ホストを既定のまま `--gpu-attention --gpu-kv-type q8_0` を使います。KV 容量は F16 で F32 の半分、Q8_0 ではヘッド幅が 32 の倍数なら約 27% になります。どちらも生成結果が変わることがあります。再帰状態は F32 のままです。

V API では `engine.open_model` に `host_kv_type: .fp16` または `.q8_0` を渡します。GPU 側を明示するには `gpu_attention: true` と `gpu_kv_type` を併用します。`model.max_cache_positions()` はホスト形式を考慮し、`context.cache_bytes()` はロールバック領域を含むホストキャッシュの確保量を返します。複数系列と共有キャッシュのバッチではホストに F32 が必要です。

V API で動的配置を使う場合は `dynamic_experts: true` を指定し、`gpu_experts` は省略します。CLI で `--gpu-experts` を指定すると、終了時に CPU と GPU で処理した Expert の延べ数、入れ替えの完了回数と転送量を標準エラーに表示します。`context.expert_stats()` でも取得できます。同じプロンプトと予算で `auto` と `dynamic` を比較してください。同じ Expert が繰り返し選ばれる場合に有効ですが、転送が増えると遅くなることもあります。

[8 GiB GPU で Qwen3.5-35B-A3B を試す](models/README-ja.md#qwen35-35b-a3b) · [配置の見積もりと検証範囲](docs/engine-parity.md#expert-placement-and-device-attention)

標準エラーに重みの配置量、CPU の KV キャッシュと再帰状態、GPU 作業領域の見積もり、出力射影の配置先を表示します。出力射影は全層と合わせて収まる場合に GPU を使います。トークンの参照、正規化、再帰状態の更新、サンプリング、LoRA、別ファイルのメディアエンコーダーは CPU で処理します。プロンプト処理と逐次生成の両方で、GPU の射影ごとに入出力ベクトルを受け渡します。GGUF 全体のマッピングと展開済みの密行列もホストに保持するため、RAM の見積もりには CPU 担当分以外も含めてください。 [メモリの計算方法と実機テスト](docs/engine-parity.md#layer-offloading)

### macOS の Metal

ネイティブ Metal バックエンドは、macOS 標準の Metal フレームワークと実行ファイルに組み込んだシェーダーを使います。Apple M4 で動作を確認しています。

```sh
v -prod -d metal -o llama-v .
./llama-v --backend metal -m models/stories260K.gguf -p 'Once upon a time' -n 32
LLAMA_V_TEST_METAL=1 v -prod -d metal test engine/projection_test.v engine/reference_test.v
```

### macOS の Vulkan

Apple M4 と MoltenVK 1.4.2 で動作確認しました。MoltenVK を直接リンクします。MoltenVK のログは既定で警告とエラーを表示します。詳しい初期化ログを表示する場合は `MVK_CONFIG_LOG_LEVEL=3` を指定します。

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

### Linux の Vulkan

Vulkan のヘッダーとローダー（Debian / Ubuntu では `libvulkan-dev`）、および GPU 用の Vulkan ドライバーを用意します。

```sh
v -prod -d vulkan -o llama-v .
```

ビルド後は次のコマンドで実行します。選ばれた GPU は標準エラー出力に表示されます。

```sh
./llama-v --gpu -m models/stories260K.gguf -p 'Once upon a time' -n 32
```

### Windows と Linux の NVIDIA CUDA

NVIDIA ドライバーと Pascal（Compute Capability 6.0）以降の GPU が必要です。射影カーネルの PTX は実行ファイルに組み込まれており、転送した重み行列は GPU 上でトークン間で再利用します。 [NVIDIA CUDA Driver API](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/driver-api.html)

Windows x86-64 でビルドする場合は Visual Studio 2022 の開発者シェルを使います。配布パッケージは展開し、対応する NVIDIA ドライバーと Visual C++ ランタイムのある環境で実行できます。

```powershell
v install --locked
v -prod -cc msvc -d use_bundled_libgc -d cuda_driver -o llama-v.exe .
.\llama-v.exe --backend cuda -m models/stories260K.gguf -p 'Once upon a time' -n 32
```

64ビット Linux では `v -prod -d cuda_driver -o llama-v .` でビルドし、同じ `--backend cuda` を指定します。実 GPU で射影をテストするには、環境変数 `LLAMA_V_TEST_CUDA=1` を設定して `v -prod -d cuda_driver test .` を実行します。C コンパイラの指定はビルド時と同じものを使います。

### Linux・macOS・Windows の OpenCL

OpenCL C 1.2 対応のデバイスコンパイラがある 64 ビット環境で、組み込みの射影カーネルを実行時にコンパイルします。Linux では OpenCL ICD ローダー（Ubuntu では `ocl-icd-libopencl1`）とデバイス用ドライバーを用意します。macOS は標準フレームワークを使います。Windows では Visual Studio 2022 の開発者シェルを使い、システムの OpenCL ローダーを含むデバイスドライバーを用意します。 [OpenCL ICD ローダー](https://github.com/KhronosGroup/OpenCL-ICD-Loader)

```sh
v -prod -d opencl -o llama-v .
./llama-v --backend opencl -m models/stories260K.gguf -p 'Once upon a time' -n 8
LLAMA_V_TEST_OPENCL=1 v -prod -d opencl test engine/projection_test.v engine/reference_test.v engine/offload_test.v
```

Linux で `-d opencl` とマルチスレッド対応の Boehm GC を使ってビルドすると、GC はワーカースレッドの再開に `SIGRTMIN+5` を使います。PoCL が読み込む LLVM の `SIGXCPU` ハンドラーとの競合を防ぐためです。エンジンを組み込むアプリでは、実行時に別のバックエンドを選んでも、このリアルタイムシグナルを空けておいてください。

Windows では `v -prod -cc msvc -d use_bundled_libgc -d opencl -o llama-v.exe .` でビルドします。`--backend opencl` は GPU、アクセラレーター、PoCL などの CPU デバイスの順で探します。`--gpu` で OpenCL が選ばれた場合は GPU が必要です。

### VSL を使っている箇所

VTL はテンソルの保持と Vulkan の密行列射影を担当します。CPU パスは密行列射影（`sgemv`）に `vsl.blas`、アテンション・softmax・活性化・残差加算のベクトル化演算に `vsl.float.float32` を直接インポートします。`vsl.vulkan` は Vulkan の量子化射影でバッファーの確保と GGUF 用シェーダーの実行に使います。VSL は固定している VTL の依存ライブラリでもあります。CUDA、Metal、OpenCL はホスト側で VTL のテンソルを使い、各プラットフォームの API を直接呼び出します。 [CPU バックエンド](engine/backend.v) · [Vulkan の量子化実装](engine/gpu_quantized_d_vulkan.v) · [依存関係のロックファイル](v.mod.lock)

## CI とリリース

GitHub Actions はプルリクエスト、`main` または `test/llama-cpp-v-port` への push、手動実行で動きます。Linux x86-64 の CPU 版・Vulkan 版・OpenCL 版、Apple Silicon Mac の CPU 版・Vulkan 版・Metal 版、Windows x86-64 の CUDA 版をビルドします。macOS の Metal 版と Windows の CUDA 版には OpenCL も含まれます。各パッケージは同梱の `stories260K.gguf` で検証し、Linux の OpenCL ジョブは PoCL の CPU デバイスで量子化射影も実行します。 [ワークフロー](.github/workflows/ci.yml)

`v0.1.0` などのバージョンタグを push すると、同じ検証を通過したアーカイブと `SHA256SUMS` が GitHub Releases に公開されます。macOS の Vulkan 版には MoltenVK が付属します。Linux の Vulkan 版には Vulkan ローダー（Ubuntu では `libvulkan1`）が必要で、`--gpu` で実行するには GPU 用ドライバーも必要です。 [GitHub Releases](https://github.com/vlang-science/llama.v/releases)

## 対応範囲

V エンジンの移植は llama.cpp v1.1.1 を基準に進めています。 [対応表と比較テスト](docs/engine-parity.md)

CLI は V の `engine` モジュールを経由します。`engine.open_model` でモデルを開き、`model.tokenize` でプロンプトをトークン化します。`context.decode` にトークンを渡すと末尾位置のロジットが返ります。独立した系列ごとに `model.new_context` を呼び、再利用するときは `context.reset` を使います。モデルを閉じる前に各コンテキストを閉じます。 [V API の使用例](engine_api_test.v)

`context.decode_batch` では入力トークンごとに `bool` を指定し、単一系列の必要な位置だけロジットを取得できます。結果にはコンテキスト内の絶対位置が含まれます。 [バッチ出力の使用例](engine_api_test.v)

`model.new_batch_context` は複数系列のトークンを混ぜた入力を受け付けます。射影バックエンドを共有し、KV キャッシュ、トークン位置、再帰状態は系列ごとに保持します。キャッシュ上限はバッチコンテキスト全体に適用します。 [複数系列の使用例](engine_api_test.v)

再帰状態を持たないモデルでは `model.new_shared_batch_context` で複数系列に共通の KV プールを割り当てられます。`BatchToken.shared_with` にほかの系列 ID を指定すると共通プレフィックスを一度だけ推論し、`share_sequence_range` で既存の範囲を別の系列に追加できます。 [共有キャッシュの挙動と比較テスト](docs/engine-parity.md#shared-batch-kv-cache)

単一軸の注意機構を使い、再帰状態を持たないテキストモデルでは、`remove_sequence_range` でキャッシュを範囲指定で削除し、`shift_sequence_positions` や `divide_sequence_positions` で位置を変更できます。次の入力は残っている最大位置の直後に追加されます。`keep_sequence` でほかの系列を消去でき、編集後の系列は `save_sequence` と `restore_sequence` で保存・復元できます。 [キャッシュ操作と比較結果](docs/engine-parity.md#batch-cache-edits)

Qwen3.5 と LFM2 では、コンテキスト作成時に `recurrent_rollback_slots` を指定すると、直近の対応するデコードの末尾を取り消せます。単一系列では `Context.rollback_recurrent`、バッチ内の系列では `BatchContext.remove_sequence_range` を使います。 [巻き戻しの条件と比較テスト](docs/engine-parity.md#recurrent-state-rollback)

`context.save_state` で KV キャッシュ、再帰状態、直近のロジットをバイト列として保存できます。同じ GGUF とホスト KV 形式を使い、保存済みトークン列が入るコンテキストに `context.restore_state` で復元します。直近のロジットは `context.logits` で取得できます。 [状態の保存と復元の使用例](engine_api_test.v)

- リトルエンディアンの GGUF v2 と v3 に対応します。対象は `llama`、`qwen2`、`qwen3`、`qwen3moe`、テキスト推論用の `qwen35` と `qwen35moe`、Qwen3-VL と Qwen3-ASR の `qwen3vl`、`gemma`、`gemma2`、`gemma3`、密モデルと MoE のテキスト推論用の `gemma4`、`gemma-embedding`、`gemma-embedding2`、`gpt2`、`phi3`、`bitnet`、および因果推論用の密モデル `lfm2` です。分割モデルは同じディレクトリに全ファイルを置き、先頭の `*-00001-of-*.gguf` を `-m` に指定します。Qwen3.5 はゲート付き全区間アテンションと Gated DeltaNet を組み合わせます。再帰状態は CPU で更新し、射影は選択したバックエンドで計算します。
- GGUF ローダーは固定版の全36テンソル型について保存形式を検証します。Q4_1 と Q5_1 の射影は Q8_1 に丸めた活性値を使います。 [テンソルと射影の検証結果](docs/engine-parity.md#auxiliary-gguf-tensors-and-q8_1-projections)
- 重み形式は F32、F16、BF16、F8_E4M3、Q1_0、Q2_0、Q4_0、Q4_1、Q5_0、Q5_1、Q8_0、Q2_K、Q3_K、Q4_K、Q5_K、Q6_K、IQ1_S、IQ1_M、IQ2_XXS、IQ2_XS、IQ2_S、IQ3_XXS、IQ3_S、IQ4_NL、IQ4_XS、TQ1_0、TQ2_0、MXFP4、NVFP4 です。F16、BF16、F8_E4M3 の重みは F32 に展開します。CPU は圧縮した行列をメモリマップした GGUF から読み取ります。Vulkan、CUDA、Metal、OpenCL は圧縮したブロックを転送し、行列とベクトルの積を計算しながら展開します。 [重み形式の検証結果](docs/engine-parity.md#k-quants-and-iq4)
- 既定の上限は、GGUF 全体で 12 GiB、ホストで展開する重みで 768 MiB、GPU 重みで 12 GiB、コンテキストごとの KV キャッシュと再帰状態で 128 MiB です。CLI の `--model-budget-mib`、`--host-weight-budget-mib`、`--gpu-budget-mib`、`--cache-budget-mib` で MiB 単位、V の `engine.ModelOptions` でバイト単位の上限を指定できます。メモリマップを使わず RAM に直接読み込む `--no-mmap` と、モデルページを RAM に固定する `--mlock`（ベストエフォート）も指定できます。Qwen3.5 を短いプロンプトで試す場合は `-c 256` を指定できます。
- Qwen3.5 の 0.8B、2B、4B、9B、Qwen3 0.6B、DeepSeek-R1-Distill-Qwen 1.5B は、CPU と Apple M4 の Vulkan で動作確認済みです。 [モデル一覧](models/README-ja.md)
- `stories260K`、`stories15M` の 4 形式、`stories42M`・`SmolLM2-135M`・`SmolLM2-135M-Instruct` の Q8_0 で、CPU と Apple M4 GPU の生成出力を llama.cpp と照合しました。
- Llama 3.2 1B Instruct Q4_0 は CPU と Apple M4 の Vulkan で動作確認済みです。 [モデルの取得と実行例](models/README-ja.md#取得と実行)
- Phi-3 Mini 4K と 128K Instruct は、結合した QKV 射影と SwiGLU の gate・up 射影を使います。128K 版は、パディング後の系列容量に応じて LongRoPE の周波数係数を選びます。掲載の Q4_K_M はどちらも MIT 表記です。 [モデルの取得と実行例](models/README-ja.md#取得と実行)
- BitNet b1.58-large 700M は公開 Q2_K 版と変換した TQ2_0 版の両方で、Apple M4 の CPU、Vulkan、Metal、OpenCL が基準版と同じトークンを選びました。 [モデルの取得と実行例](models/README-ja.md#bitnet-b158-large-700m)
- LFM2-350M Q4_0 は短い因果畳み込みとアテンションを組み合わせます。CPU と Apple M4 の Vulkan で動作を確認し、GPU モードでは射影を Vulkan で実行します。 [モデルの取得と実行例](models/README-ja.md#取得と実行)
- 初代 Gemma 2B Instruct Q4_0 は全区間の因果アテンションを使い、入力と出力の重みを共有します。 [モデルの取得と実行例](models/README-ja.md#取得と実行)
- Gemma 2 2B Instruct Q4_0 は局所と全区間のアテンションを交互に使い、アテンションと出力のロジットにソフトキャップを適用します。 [モデルの取得と実行例](models/README-ja.md#取得と実行)
- Gemma 3 270M Instruct Q8_0 は局所アテンションと全区間アテンションで別々の RoPE 設定を使います。Apple M4 の CPU・Vulkan・Metal でトークン比較が通りました。会話用の区切りトークンはプロンプトに含めます。 [モデルの取得と実行例](models/README-ja.md#取得と実行)
- Gemma 4 E2B Instruct Q4_0 はテキスト・画像・音声・動画から文章を生成します。`--mmproj` とともに `--image`、`--audio`、`--video` で入力を指定します。 [モデルの取得と実行例](models/README-ja.md#取得と実行)
- Gemma 4 26B-A4B Instruct IQ1_S はテキスト生成に対応します。各 MoE 層では共有 FFN を実行し、トークンごとに128個のエキスパートから8個を選びます。 [取得と実行例](models/README-ja.md#gemma-4-26b-a4b-instruct-moe)
- GPT-NeoX、OLMo、SmolLM3、GLM4、ERNIE 4.5、BLOOM、StarCoder などのテキスト生成に対応します。動作確認した GGUF の構成は対応表から確認できます。 [モデル構造の対応表](docs/pinned-inference-inventory.md#gguf-model-architectures)
- `Qwen2.5-0.5B-Instruct` 公式 Q4_0 と `Tiny-Moe` の Q8_0 は、CPU と Apple M4 の Vulkan で動作確認済みです。 [モデルの取得と実行例](models/README-ja.md)
- `Loggenix MoE 0.12B-A0.08B` v2 の Q8_0 は、CPU と Apple M4 の Vulkan で動作確認済みです。公開設定でトークンごとに8個中2個のエキスパートを選びます。 [Loggenix の取得と実行例](models/README-ja.md#取得と実行)

## ライセンス

llama.v のソースコードは MIT です。[llama.v の LICENSE](LICENSE) · [モデルの出典とライセンス](models/README-ja.md#出典とライセンス)

依存する VTL と VSL は MIT、macOS の Vulkan 実行手順で使う MoltenVK は Apache-2.0 です。[VTL](https://github.com/vlang-science/vtl/blob/v0.2.0-beta.6/LICENSE)、[VSL](https://github.com/vlang-science/vsl/blob/v0.2.0-beta.6/LICENSE)、[MoltenVK](https://github.com/KhronosGroup/MoltenVK/blob/v1.4.2/LICENSE)

モデルファイルの形式は [GGUF 仕様](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) を参照してください。
