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
