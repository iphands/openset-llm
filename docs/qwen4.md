# Qwen4-35B-A3B

`--model qwen4-35b-a3b` runs Qwen4-35B-A3B in unsloth's 4-bit GGUF build (`UD-Q4_K_XL`). It is different
from every other model on [models.md](models.md):

- It is **not a ternary model**, so none of the ternary kernels are used. The engine is mainline llama.cpp
  `v1.1.1` with this fork's own kernels for CPUs with AVX and no AVX2 (`mainline/`), built next to the ternary
  models' engine (`bin-mainline/`). The pinned PrismML fork cannot load this model: it has no `qwen4exp`
  architecture.
- It was added for one machine, a Xeon E5-2690 v2 (AVX and F16C, no AVX2). What is planned for that CPU,
  and what exists today, is in [FORK_GOALS.md](../FORK_GOALS.md).
- It has been measured on that machine only: [Speed on noir](#speed-on-noir). The numbers on the other
  pages do not apply to it.

## Install and run

```sh
./install.sh --check --model qwen4-35b-a3b   # which of llama.cpp's kernels this CPU gets, and the RAM check
./install.sh --model qwen4-35b-a3b           # builds llama.cpp v1.1.1 and downloads 36.2 GB (two files)
./serve --model qwen4-35b-a3b                # chat at http://127.0.0.1:8080, API at /v1
```

With the two files already on disk, skip the download:

```sh
./install.sh --model qwen4-35b-a3b --engine-only
./serve --model qwen4-35b-a3b --model-file /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
```

The second file (`...-00002-of-00002.gguf`, the model's n-gram embedding table) has to be in the same folder
under its original name: llama.cpp finds it from the first file's name.

| File | Size | SHA-256 |
|---|---|---|
| `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | 24.7 GB | `df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6` |
| `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` | 11.5 GB | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |

From `unsloth/Qwen4-35B-A3B-GGUF` at revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad`; `install.sh`
checks both. The weights are Apache 2.0 and are not redistributed here.

## What `serve` does for this model

| | Default | Change it with |
|---|---|---|
| Threads | one per physical core | `--threads N` |
| Context | 65,536 tokens: thinking at xhigh and the code after it outgrow 16k. The attention cache is small (about 9 GB more memory at 64k than the mapped model on cosmo); reading a long prompt is slow on noir (about 23 tok/s), later turns reuse llama.cpp's prompt cache | `--ctx N` |
| Thinking | on, reasoning effort **xhigh** ("for complex tasks where quality matters most"; the template's levels: xhigh, high, low, off), with the Qwen4 card's thinking-mode sampling: temperature 1.0, top-p 0.95, top-k 20, min-p 0, presence penalty 0. The card ([Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)) has no separate coding profile | `--effort high` or `low`; `--no-think`: no thinking, the Qwen4 card's non-thinking settings (temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5) |
| Speculative decoding with the model's own MTP head | on: drafts 3 tokens ahead over the 65,536 most frequent tokens and stops at draft probability 0.5. On noir faster than plain decoding on all 14 prompts tried, by 8 to 69 % ([This fork's kernels on noir](#this-forks-kernels-on-noir)). Off with `--multi` | `--no-spec`; `--spec-depth N`; `--spec` keeps it on with `--multi` |
| Several requests at once | one | `--multi N`: llama-server's own slots, `--ctx` each |

A request that sets its own sampling values wins over these defaults. `--kv8`, `--kv6`, `--kv5`,
`--fl128`, `--spec-adapt` and `--no-x1` belong to the ternary models' engine and are refused. Agent-loop
resume is not in this engine; llama.cpp's own prompt cache is.

The memory floor `install.sh` enforces, 32 GB, comes from the file sizes. Measured on noir, the server holds
25.0 GB after its first reply (24.2 GB of it the first file's pages, 0.8 GB its own memory, 16k context). The
11.5 GB second file is not held at all: llama.cpp reads the rows a token needs from it on demand
(`--lazy-mode`, on by default for tensors over 4 GiB).

## Speed on noir

noir: one Xeon E5-2690 v2 (Ivy Bridge-EP, 10 cores / 20 threads, AVX and F16C, no AVX2 or FMA), 188 GB of DDR3
in 12 modules on 4 channels, Debian 13, CPU governor `ondemand`, transparent huge pages `always`. The image
`iphands/openset-llm:qwen4-e91e8ad` (llama.cpp `v1.1.1` as released, the `ivybridge` CPU variant), run by an
unprivileged user in rootless podman, the model files in the page cache, nothing else of ours running.
Measured on 2026-12-14 with `bench/quick.sh` (6 prompts x 128 tokens, greedy) unless a table says otherwise.
Decode tokens per second, median [min–max over the prompts].

noir runs other services (a radio recorder, a time-series database, a VM), about half a core between them and
varying. Five runs of the same default setting during the session gave medians from 8.10 to 8.55, so two
settings closer than about 5 % are not told apart here.

**Threads.** One per core is the best; two per core loses about 20 %:

| `--threads` | decode | prompt tok/s |
|---|---|---|
| 5 | 6.79 [6.47–7.07] | 14.0 |
| 8 | 8.30 [7.97–8.69] | 24.6 |
| **10 (default: one per core)** | **8.23** (8.10 to 8.55 in five runs) | 23–27 |
| 12 | 8.33 [8.06–8.55] | 22.3 |
| 16 | 8.23 [7.99–8.49] | 25.6 |
| 20 (two per core) | 6.64 [5.49–7.12] | 25.2 |

Five cores reach about 80 % of ten. The flat top from 8 to 16 threads is the memory system's limit: noir reads 38 GB/s
with all cores (`bench/ivb/q8_0-panel-bench.c`, a plain read), and a token reads about 3.1 GB of weights.

**Speculative decoding** with the model's own draft head (`--spec`), against plain decoding in the same run:

| | decode | drafts accepted |
|---|---|---|
| plain | 8.23 [7.90–8.49] | – |
| `--spec --spec-depth 1` | 9.89 [9.27–10.02] | 87 % |
| `--spec --spec-depth 2` (`--spec` alone) | 9.71 [7.97–10.67] | 78 % |
| `--spec --spec-depth 3` | 10.49 [7.78–11.66] | 72 % |

18 to 27 % faster at the median. At depths 2 and 3 the slowest prompt is slower than plain decoding; at depth 1
none is. Depth 2 is slower than its acceptance predicts, because llama.cpp reads the Q8_0 weights twice for a
batch of 3 tokens (below). On cosmo with noir's CPU variant, speculation (depth 2 or 3) gave the same greedy
reply as plain decoding for 13 of 24 prompts: it changes replies more often in this engine than in the
ternary models' (17–19 of 24, [models.md](models.md)).

**What a step costs by its number of tokens** (`llama-bench -t 10 -p 1,2,3,4,5,6,8 -n 0 -r 5`): a speculative
verify step at depth N is a batch of N + 1 tokens.

| tokens in the batch | 1 | 2 | 3 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|---|---|
| tok/s | 7.83 | 13.07 | 14.58 | 17.91 | 18.33 | 18.06 | 19.58 |
| ms per step | 128 | 153 | 206 | 223 | 273 | 332 | 409 |

**Settings that make no difference** (each within the run-to-run spread above): no memory mapping
(`-- --load-mode none`: 8.17), threads pinned one per core (`OMP_PLACES=cores OMP_PROC_BIND=close`: 8.15),
waiting threads spinning (`OMP_WAIT_POLICY=active`: 8.39), both (8.59).

**Where a token's time goes** (`bench/profile.sh`, decoding, 10 threads; 17 % of the samples are reading the
prompts and are left out of the reading below):

| | share of samples | weight bytes per token | reads at |
|---|---|---|---|
| `ggml_vec_dot_q8_0_q8_0` | 35.2 % | 1.86 GB | about memory speed |
| threads waiting between operations | 14.2 % | | |
| `ggml_vec_dot_q6_K_q8_K` | 12.0 % | 0.58 GB | about memory speed |
| `ggml_vec_dot_q5_K_q8_K` | 7.5 % | 0.28 GB | about 75 % of it |
| `ggml_vec_dot_q4_K_q8_K` | 6.8 % | 0.23 GB | about 70 % of it |
| everything else | 16 % | | |

So plain decoding is close to what the memory system allows: about 117 ms a token against about 82 ms to read
3.1 GB at 38 GB/s. No faster dot product for a single token can win much (FORK_GOALS.md, "Kernels tried"). What
can is reading the weights once for several tokens: speculation.

## This fork's kernels on noir

**Q8_0 against 2 to 4 tokens in one pass** (`mainline/kernels/ivb-q8_0-cols.h`, `mainline/patches/0001`): the
matmuls of a speculative verify step. Stock llama.cpp gives them to llamafile, which for 3 tokens reads the Q8_0
weights twice. The kernel is used only by the `sandybridge` and `ivybridge` CPU variants; `GGML_IVB=0` in the
environment turns it off. One image, the kernel off and on, two rounds in opposite orders (`quick.sh --spec-depth
1,2,3`, the image built from `35fc1be` plus the patch, 2026-12-14), decode tok/s, median:

| | kernel off (two runs) | kernel on (two runs) | change of the means |
|---|---|---|---|
| plain decoding | 8.23, 8.15 | 8.55, 8.26 | none: the path is not touched |
| `--spec-depth 1` | 10.13, 9.95 | 10.09, 10.06 | 0 % |
| `--spec-depth 2` (`--spec`) | 9.81, 9.67 | 10.58, 10.97 | **+11 %** |
| `--spec-depth 3` | 10.19, 10.79 | 11.74, 10.86 | **+8 %** |

With the kernel, depth 3 is 1.37x plain decoding (mean of the two runs). Every column it computes has the same bits
as llama.cpp's single-token routine, so plain decoding gives the same replies as before; with speculation, 13 of 24
replies equal plain decoding's whether the kernel is on or off (cosmo, `ivybridge` variant).

The rest was measured with `bench/ab.sh`: one image, two settings, arms in the order A B B A, the same 4 short
prompts x 96 tokens in each, compared per prompt (about 3 minutes an A/B; noir's own services make single long runs
noisier than paired short ones). The image is `qwen4-b011e73-dirty`: the three patches below on top of `b011e73`.

| Change | A -> B, tok/s (median of the arms) | B / A per prompt | Replies |
|---|---|---|---|
| Q6_K against 2 to 4 tokens in one pass (`patches/0002`), depth 3 | 10.82 -> 11.06 | 1.009 to 1.019 | 24 of 24 identical |
| the same, depth 2 | 11.11 -> 11.31 | 1.005 to 1.049 | |
| the draft head over the 65,536 most frequent tokens (`patches/0003`), depth 3, 4 rounds | 10.40 -> 10.84 | 1.053 to 1.075 | 24 of 24 identical |
| stop a draft below probability 0.5 (`--spec-draft-p-min 0.5`), depth 3 | 11.30 -> 11.59 | 1.012 to 1.060 | |
| 0.7 instead of 0.5 | 11.10 -> 11.09 | 0.953 to 1.075 | |
| depth 4 instead of 3 (all of the above) | 11.33 -> 10.19 | 0.861 to 0.920 | |
| depth 2 instead of 3 (all of the above) | 11.83 -> 11.36 | 0.897 to 1.023 | |

**All of it together, against plain decoding** (`serve`'s default now: `--spec` at depth 3 with the token-list draft
head and draft probability 0.5, both kernels):

| Prompts | plain | speculation | per prompt |
|---|---|---|---|
| the 8 shortest, 96 tokens, A B B A | 8.33 | **11.41** | +27 to +54 %, median **+38 %** |
| `quick.sh`'s 6 (long ones among them), 64 tokens, one round | 8.14 | **10.68** | +8 to +69 %, median **+31 %** |

No prompt was slower with speculation, so it is on by default (`--no-spec` turns it off).

The image of commit `426727a` as built for publishing, `serve` with no settings changed against `--no-spec`
(`bench/ab.sh`, the 6 shortest prompts x 96 tokens, A B B A, 2026-12-14): **8.06 -> 12.35 tok/s**, every prompt
+40 to +65 %, median +55 %, 77 % of drafts accepted. Gains on other runs of the session were +31 to +38 %: the
prompts and the machine's load differ; read it as about +30 to +55 % depending on the text.

Those runs decode greedily. With thinking at xhigh and temperature 0.6 (a setting `serve` used briefly; `bench/ab.sh
SAMPLING=server`, the image of `8c7020a`, the 4 shortest prompts x 128 tokens, A B B A, seed 42): `--no-spec` 9.00,
speculation **12.61 tok/s**, every prompt +29 to +64 %, median +41 %, 78 % of drafts accepted.
With `serve`'s defaults since `5d796a9` (thinking at xhigh, the card's temperature 1.0; same method, the image of
`5d796a9`): `--no-spec` 8.81, speculation **12.46 tok/s**, every prompt +28 to +69 %, median +40 %, 75 % of drafts
accepted. The GGUF revision `install.sh` pins (`3260a77`, 2026-12-09) has unsloth's "Official Qwen4 MTP update" of
2026-12-07, the draft-module update the card announces.

## Container image

`myscripts/build` makes an image with the engine for every x86-64 CPU variant (the build happens inside
the image build), `myscripts/run` starts it here, and `myscripts/publish` pushes it as
`iphands/openset-llm:qwen4-<commit>` and `:qwen4`. Each script prints its options with `--help`. The model
is mounted, not copied in:

```sh
docker run --rm -p 127.0.0.1:8080:8080 -v /path/to/the/two/files:/models:ro iphands/openset-llm:qwen4
```

The server has no authentication: publish the port on an address you choose.
