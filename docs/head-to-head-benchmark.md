# Head-to-head benchmark: llama-v vs llama.cpp (pinned)

Measured 2026-12-12 for issue #9. llama-v is the released
`llama-v-linux-x86_64-cpu` binary from the v0.1.0 release. llama.cpp
is built from the commit this repository pins in
[pinned-inference-inventory.md](pinned-inference-inventory.md)
(`1579b02545274244eb159d204218d8dfab37baf0`, "v1.1.1"), CPU build
with `GGML_NATIVE=ON`.

## Protocol

Identical for both engines: prompt `Once upon a time`, greedy
decoding (`--temp 0`), `-n 512`, vendor defaults otherwise (no
thread flags, no speculative decoding). Repetitions are interleaved
(engines alternate) and the reported value is the median wall clock
of full process runs. The generation rate is derived as
`511 / (wall(n=512) − wall(n=1))`, subtracting process start, model
load, and prompt processing measured with the same command at
`-n 1`. Output length was checked to confirm all 512 tokens are
generated (about 1222 characters for stories260K, 2444 for the 1B
model; greedy decoding of these prompts does not stop early).

Hardware: AMD Ryzen 9 5900X (12 cores / 24 threads), 15 GiB RAM,
Linux. This is a shared workstation, not a benchmark lab — see the
caveats before quoting anything.

## Results: stories260K (in-repo model)

7 repetitions; the distribution was tight for both engines.

| Engine | Load + prompt (n=1 wall) | Generation (derived) |
| --- | --- | --- |
| llama-v v0.1.0 | 0.020 s | 3771 tok/s |
| llama.cpp `1579b025` | 0.229 s | 6370 tok/s |

On the tiny model llama.cpp generates about 1.7× faster; llama-v
starts and loads about 11× faster.

### CPU SIMD + zero-allocation forward-pass update (2026-12-28)

Measured on the same AMD Ryzen 9 5900X host with the same protocol
(`stories260K.gguf`, prompt `Once upon a time`, greedy `--temp 0`,
`-n 512` vs `-n 1`, 7 interleaved repetitions, direct process timing
inside a single cgroup scope so `systemd-run` spawn latency is not
counted in `n=1`). Both binaries were built with
`v -no-parallel -cc gcc -prod -no-prod-options -cflags -O3 -cflags -march=native -cflags -fno-lto`
using V 0.5.3 (`65b0966`) and verified to emit byte-identical 512-token
output (1222 characters).

| Engine | Load + prompt (n=1 median) | n=512 median | Generation (derived) |
| --- | --- | --- | --- |
| llama-v `main` (`2fc39de`) | 0.00725 s | 0.19957 s | 2657 tok/s |
| llama-v (CPU SIMD + zero-alloc) | 0.00606 s | 0.04790 s | 12215 tok/s |

That is a 4.6x generation speedup over `main` (`2fc39de`) on the same
machine and places llama-v roughly 1.9x ahead of the pinned llama.cpp
stories260K baseline (`6370 tok/s`) while keeping load + prompt around
0.006 s (under the 0.020 s `systemd-run`-wrapped v0.1.0 baseline).
Because llama.cpp was not re-interleaved in this second pass, treat the
direct `main` vs optimized comparison (4.6x) as the strict apples-to-apples
measurement on current workstation load.

### Wave-3 engine optimizations (2026-12-28)

Measured on the same AMD Ryzen 9 5900X host (12 cores / 24 threads, 15 GiB RAM,
Linux) comparing baseline `main` (`4bb27a4`, post-PR #27) vs Wave-3
(`perf/llamacpp-wave3-engine`), both built with:

```bash
v -no-parallel -cc gcc -prod -no-prod-options -cflags -O3 -cflags -march=native -cflags -fno-lto
```

using V 0.5.3 (`65b0966`), executed inside the same `systemd-run --user --scope`
cgroup (`MemoryMax=1500M`, `MemorySwapMax=256M`, `CPUQuota=150%`) to enforce
identical resource bounds on this shared workstation.

#### 1. `llama-bench` on `models/stories260K.gguf` (default threads, `-r 7`)

Command: `./llama-v bench -m models/stories260K.gguf -p 32,64,128,256 -n 64,128 -r 7`

| Test | Baseline `4bb27a4` (t/s) | Wave-3 (t/s) | Speedup |
| --- | ---: | ---: | ---: |
| `pp32` | 4785.32 +/- 855.53 | 60425.10 +/- 3776.91 | 12.63x |
| `pp64` | 4697.62 +/- 513.25 | 45945.40 +/- 8533.32 | 9.78x |
| `pp128` | 3988.95 +/- 473.99 | 29309.12 +/- 798.11 | 7.35x |
| `pp256` | 3739.86 +/- 467.26 | 25392.01 +/- 2978.82 | 6.79x |
| `tg64` | 4064.40 +/- 798.08 | 4590.50 +/- 532.02 | 1.13x |
| `tg128` | 3672.00 +/- 534.44 | 3910.33 +/- 355.57 | 1.06x |

#### 2. Interleaved `stories260K.gguf` head-to-head (`n=1` vs `n=512`, 7 reps)

Prompt `Once upon a time`, greedy `--temp 0`, 7 interleaved repetitions. Both
binaries produced byte-identical 512-token output (1222 chars,
`sha256=291a8ffcf7786f3229688a868a88fb9670c547bfdf0081467db31d07db612ae2`).

| Engine | Load + prompt (`n=1` median) | `n=512` median | Generation (derived) |
| --- | ---: | ---: | ---: |
| Baseline `4bb27a4` | 8.414 ms | 153.269 ms | 3527.7 tok/s |
| Wave-3 | 7.910 ms | 140.817 ms | 3844.8 tok/s (+9.0%) |

#### 3. Multi-turn prefix KV cache TTFT (`llama-server`, 237 cached prefix tokens)

Measured across 5 cold/warm turn pairs on `models/stories260K.gguf`
(`-c 512 -np 1`, `n_predict=1`, `temperature=0.0`) via `POST /completion`:

| Engine | Cold prompt TTFT (median) | Warm prefix-hit TTFT (median) | Cached tokens |
| --- | ---: | ---: | ---: |
| Baseline `4bb27a4` | 53.416 ms | 4.222 ms | 237 |
| Wave-3 | 9.227 ms (5.79x faster) | 1.121 ms (3.77x faster) | 237 |

#### 4. Quantized kernel microbenchmarks (`1024x1024`, 1 thread, `-O3 -march=native`)

Measured across 20 repetitions comparing the legacy activation-expansion /
single-token path against Wave-3 direct `Q8_K` integer SIMD kernels (`Q4_K`,
`Q5_K`, `Q6_K`), 65536-entry `f16` lookup table, and 4-token batched quantized
GEMM (`batch=16`):

| Format | Mode | Legacy (ms) | Wave-3 (ms) | Speedup | Max abs error |
| --- | --- | ---: | ---: | ---: | ---: |
| `Q4_0` | `batch=16` (1T) | 2.863 | 1.898 | 1.51x | 0.00e+00 |
| `Q8_0` | `batch=16` (1T) | 1.396 | 1.229 | 1.14x | 0.00e+00 |
| `Q4_K` | `matvec` (1T) | 0.239 | 0.149 | 1.60x | 9.77e-04 |
| `Q4_K` | `batch=16` (1T) | 3.819 | 1.061 | 3.60x | < 1e-3 |
| `Q5_K` | `matvec` (1T) | 0.774 | 0.311 | 2.49x | 4.88e-03 |
| `Q5_K` | `batch=16` (1T) | 12.387 | 1.665 | 7.44x | < 1e-3 |
| `Q6_K` | `matvec` (1T) | 0.272 | 0.243 | 1.12x | 3.91e-03 |
| `Q6_K` | `batch=16` (1T) | 4.352 | 1.425 | 3.05x | < 1e-3 |

## Results: Llama-3.2-1B-Instruct Q4_0 — not quotable yet

The 1B model (GGUF, 773 MB) was measured with the same protocol,
and the result is **unstable on this machine**, so no winner is
claimed. A first run was discarded after finding a runaway
`llama-cli` process from an earlier harness consuming ~8 cores and
5.5 GB RAM. In the clean interleaved re-run (5 reps), llama-v
derived 5.8 tok/s vs llama.cpp 21.4 tok/s; yet isolated warm-cache
llama-v runs of the same command finished `-n 512` in ~2.4 s
(≈266 tok/s derived), and a cold-cache run under memory pressure
took ~120 s. llama.cpp's own `llama-bench` reports tg128 =
12.36 ± 1.08 t/s (12 threads) for this model here.

Interpretation: with load average 7–14 and a full swap from
unrelated sessions, llama-v's mmap weight streaming collapses when
the page cache is thrashed. The 1B comparison needs an idle machine
or a CI runner; the harness below is ready for that.

## Harness

```python
import subprocess, time, statistics, json

MODEL = 'stories260K.gguf'  # or the 1B GGUF path
LV = './llama-v'             # released v0.1.0 binary
LC = './llama-cli'           # llama.cpp at the pinned commit

def run(cmd):
    t = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-300:]
    return time.perf_counter() - t, r.stdout

def lv(n):
    return ['systemd-run', '--user', '--scope', '-p', 'MemoryMax=3G',
            '-p', 'MemorySwapMax=0', LV, '-m', MODEL, '-p',
            'Once upon a time', '-n', str(n)]

def lc(n):
    return ['systemd-run', '--user', '--scope', '-p', 'MemoryMax=6G',
            '-p', 'MemorySwapMax=0', LC, '-m', MODEL, '-p',
            'Once upon a time', '-n', str(n), '--temp', '0',
            '--no-display-prompt', '--single-turn']

data = {'llama-v': {1: [], 512: []}, 'llama.cpp': {1: [], 512: []}}
for rep in range(7):
    for name, fn in [('llama-v', lv), ('llama.cpp', lc)]:
        for n in [512, 1]:
            dt, out = run(fn(n))
            data[name][n].append(dt)

res = {}
for name in data:
    m1 = statistics.median(data[name][1])
    m512 = statistics.median(data[name][512])
    res[name] = {'wall_n1': data[name][1], 'wall_n512': data[name][512],
                 'median_n1': m1, 'median_n512': m512,
                 'gen_tok_s': 511 / (m512 - m1)}
    print(name, res[name])
json.dump(res, open('results.json', 'w'), indent=1)
```

## Caveats

- One shared machine, one model per size class, greedy decoding,
  one short prompt, both engines at their own defaults. Do not
  generalise beyond that.
- Absolute tok/s move with system load and page-cache state;
  interleaving is what makes the comparison meaningful.
- The stories260K numbers were stable across all 7 reps; the 1B
  numbers were not, and are reported as an instability finding,
  not as a result.
