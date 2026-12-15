# Fork goals: Qwen4-35B-A3B on noir's CPU

This fork (`github.com/iphands/openset-llm`, branch `ivb-qwen4`) exists to run one model on one machine
as fast as it will go:

- **Model**: Qwen4-35B-A3B, unsloth's 4-bit GGUF (`UD-Q4_K_XL`). It is the only model this fork cares about.
- **Machine**: noir.lan, an Intel Xeon E5-2690 v2 (Ivy Bridge-EP).

Upstream openset-llm cannot do this, for three reasons that were each checked against the sources:

1. Its engine is PrismML's llama.cpp fork pinned at `e3de715`, whose architecture list ends at `qwen35moe`.
   Qwen4's GGUF architecture is `qwen4exp`.
2. Every kernel in `kernels/` reads ternary `PTQ1_0` weights and needs AVX2 + FMA
   (`kernels/ptq1-avx2.inc`: `#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)`).
3. noir's CPU has AVX, F16C and SSE4.2, and no AVX2, FMA or BMI2. `install.sh --check` says of it:
   "no AVX2: the generic kernel. It will run, slowly".

So this fork does not speed Qwen4 up with openset-llm's kernels. With 4-bit weights none of them apply. It
reuses openset-llm's harness (`install.sh`, `serve`, `bench/quick.sh`, the test style) and its methods
(row panels, one shared activation quantization, prefetch, an environment switch for same-box A/B, an
exactness test per kernel) on a second engine base, mainline llama.cpp, and writes new kernels there.

## The target

| | |
|---|---|
| CPU | Xeon E5-2690 v2 @ 3.0 GHz (3.6 turbo), 1 socket, 10 cores / 20 threads, 1 NUMA node |
| SIMD | `sse4_1 sse4_2 ssse3 popcnt avx f16c aes pclmulqdq`. **No** `avx2`, `fma`, `bmi1`, `bmi2`, `avx512*` |
| What that means | 256-bit float operations only; every integer SIMD operation is 128-bit (`pmaddubsw`, `pmaddwd`, `pshufb`); multiply and add are separate (no FMA); 16 xmm/ymm registers |
| Caches | L1d 32 KiB and L2 256 KiB per core, L3 25 MiB shared |
| RAM | 188 GB, about 170 GB of it free or page cache (2026-12-14). Both model files were fully in the page cache then |
| Settings | transparent huge pages `always`, CPU governor `ondemand`, Debian 13, kernel 6.12. Changing either needs root |
| Profiling | no `perf` installed and `kernel.perf_event_paranoid=3`: only root can use `perf` (see G1.5) |
| Model files | `/main/scratch/ai/llm/models/gguf/Qwen4-35B-A3B-UD-Q4_K_XL-0000{1,2}-of-00002.gguf` on noir, mounted on cosmo at `/mnt/noir/scratch/ai/llm/models/gguf/` |

The model, from its card: 35B parameters of which about 3B are used per token (mixture of experts), plus a
20B-parameter n-gram embedding ("engram") table and a 2B multi-token-prediction (MTP) head.

| File | Bytes | SHA-256 |
|---|---|---|
| `...-00001-of-00002.gguf` (weights, MTP head built in) | 24,719,106,144 | `df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6` |
| `...-00002-of-00002.gguf` (engram table, IQ4_NL) | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |

`unsloth/Qwen4-35B-A3B-GGUF`, revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad`. The copies on noir were
checked against these on 2026-12-14 and match.

## Decisions already made (owner, 2026-12-14)

- A standard 4-bit GGUF, not a ternary build. Third-party ternary builds of this model exist
  (`MonkeyPuzzle/MonkeyPuzzle-Qwen4-35B-PTQ1.0-Ternary`, `TernaryNet/T-Qwen4-35B-A3B-GGUF`); they were
  looked at and not chosen.
- The engine is only ever compiled inside a container image, the same way it reaches noir. Never on a host.
- Images go to Docker Hub as `iphands/openset-llm:qwen4-<commit>` and `:qwen4`. The owner publishes;
  an agent never runs `myscripts/publish` for real, and never pushes git commits.
- The container definition for noir lives in the private `containers` repository and builds `FROM` the
  published image. This repository holds no noir deployment files.

## What is on the branch now

| | |
|---|---|
| `install.sh` | model id `qwen4-35b-a3b`; a second engine base, mainline llama.cpp `v1.1.1` (`1579b02`), built into `bin-mainline/`; `--engine-only`; a CPU check that names llama.cpp's kernels for this model |
| `mainline/apply.sh` | applies `mainline/kernels/*` and `mainline/patches/0*.patch` to the llama.cpp checkout |
| `mainline/patches/0001` + `kernels/ivb-q8_0-cols.h` | Q8_0 matmuls of 2 to 4 tokens (a speculative verify step) in one pass over each weight row, on CPUs with AVX and no AVX2; `GGML_IVB=0` turns it off (G3) |
| `serve` | `--model qwen4-35b-a3b`: one thread per physical core, 16k context, the model card's sampling, speculation only with `--spec`; `--model-file` / `OPENSET_LLM_MODEL_FILE` for a copy you downloaded yourself; the ternary models' switches are refused |
| `bench/quick.sh` | the new model, `--model-file`, `--thread-sweep 5,8,10,20`, `--spec-depth 1,2,3` (one `--spec` row per draft depth), `-- <llama-server flags>` for every row; the report names the load average, governor and huge-page setting |
| `bench/profile.sh` | time per function for one phase (`--phase decode` or `prefill`), sampled inside the server process (gperftools): no root, no `perf`. `myscripts/Dockerfile.profile` puts it and the profiler on top of the published image |
| `bench/ivb/` | kernel experiments with their benchmarks, built with the engine's flags: `q8_0-panel*` (tried, not used: G2), `q8_0-cols-bench.cpp` and `q6_K-cols-bench.cpp` (G3). Each measures a plain read of memory, llama.cpp's own routine and the kernel, and checks the kernel bit for bit |
| `myscripts/` | `Dockerfile`, `build`, `run`, `publish` (below) |
| `tests/test_qwen4_model.py` | 22 tests for all of the above, without a network or a compiler |

Kept on purpose: the ternary models install, check and start exactly as upstream (their tests pass
unchanged), so upstream can still be merged. Their engine is in `bin/`, this model's in `bin-mainline/`.

### Checked so far

- Tests: `python3 -m unittest discover -s tests -p 'test_*.py'` gives 138 run, 1 failure. The failure
  (`test_adaptive_depth_bounds`) is upstream's and fails on an untouched checkout on cosmo as well: it
  links `-lubsan`, which that machine does not have. `bench/`: 113 run, all pass.
- `./myscripts/build` on cosmo: the image builds (184 MB), the engine reports
  `version: 1.1.1-dev (build 1, commit 1579b02)`, and all 14 x86-64 CPU variants are in it, `ivybridge` among them.
- `AS_NOIR=1 ./myscripts/run` on cosmo (Ryzen 9 5950X) with the real model: with only the `x64`, `sse42`,
  `sandybridge` and `ivybridge` variants left in the container, the model loads, `scripts/smoke-test.sh`
  passes, and one 85-token reply decoded at 11.7 tok/s (prompt 49.9 tok/s), 16 threads.
  **That is not a number for noir**: a different CPU, memory and thread count. It shows that the AVX-only
  path loads and answers. llama.cpp does not log which variant it picked; it takes the best one the CPU
  supports, which among those four is `ivybridge`.
- `AS_NOIR=1 ./myscripts/run bench --prompts 2 --tokens 48 --spec`, same machine: `bench/quick.sh` runs
  inside the image, and `--spec` starts and drafts (11.6 tok/s plain, 16.7 with `--spec`, 77 % of drafts
  accepted). Two prompts of 48 tokens on the wrong CPU: enough to say it works, not how much it gains.

### The weights, by type (read from the GGUF headers, 2026-12-14)

No run is needed for this: the tensor table is in the file. Share of the 23 GiB in the first file:
Q5_K 38 %, Q4_K 29 %, Q6_K 23 %, Q8_0 7.5 %, the rest (IQ4_NL token embedding, F32, BF16) 2 %.
The second file is one tensor, `per_layer_token_embd.weight` (128 x 160,003,584, IQ4_NL): the engram table.

The file has 41 blocks. Blocks 0 to 39 are the model; block 40 belongs to the MTP head (`nextn`), is Q5_K
throughout, and is loaded only with `--spec` (without it the server logs "model has unused tensor blk.40...").

The routed experts (256 per block, 8 used per token):

| Blocks | gate, up (2048 x 512 each) | down (512 x 2048) |
|---|---|---|
| 0 to 15 | Q4_K | Q5_K |
| 16 to 23 | Q4_K | Q6_K |
| 24 to 39 | Q5_K | Q6_K |

Everything else that is multiplied in blocks 0 to 39 is Q8_0, and `output.weight` is Q6_K.

**Weights read per token in plain decoding, an estimate from the shapes**: every 2-D weight matrix of blocks
0 to 39 and the output counted once per token, 8 of 256 experts, without the embedding lookups and the
engram layer. It comes to 3.29B, which agrees with the "A3B" in the name. It counts weights, not time, and
assumes the graph multiplies each matrix in full once per token; `src/models/qwen4exp.cpp` was not read for it.

| By type | Share | | By tensor | Share |
|---|---|---|---|---|
| Q8_0 | 53.3 % | | `attn_qkv_gate` (2048 x 12288, 30 blocks, Q8_0) | 23.0 % |
| Q6_K | 21.6 % | | `output.weight` (2048 x 248320, Q6_K) | 15.5 % |
| Q4_K | 12.2 % | | routed experts: gate, up, down | 30.6 % (Q4_K 12.2, Q5_K 12.2, Q6_K 6.1) |
| Q5_K | 12.2 % | | the four `hc_*` matrices (Q8_0) | 10.3 % |
| F32 | 0.6 % | | `attn_q`, `attn_output`, `attn_k`, `attn_v` (10 blocks, Q8_0) | 8.3 % |
| | | | `ssm_out` (30 blocks, Q8_0) | 7.7 % |
| | | | shared expert (Q8_0) | 3.8 % |

So by weight count the routed experts are under a third of a token, Q4_K is an eighth, and more than half
is Q8_0. The profile (G1.5) has to say what that is in time: a Q8_0 dot product costs less per weight than
a K-quant one.

### Measured on noir (2026-12-14)

The image `qwen4-e91e8ad` is on Docker Hub and the owner runs it on noir. G1 is done: the numbers are in
[docs/qwen4.md, Speed on noir](docs/qwen4.md#speed-on-noir). In short:

- Plain decoding: 8.23 tok/s at 10 threads (8.10 to 8.55 over five runs; noir's other services make about 5 %
  the smallest difference these runs can show). Prompt reading: 23 to 27 tok/s.
- That is close to the memory system's limit. noir reads 38 GB/s with all cores (12 DDR3 modules on 4
  channels); a token reads about 3.1 GB of weights, so about 82 ms against the 117 to 122 ms a token takes.
- `--spec`: 18 to 27 % faster at the median (depths 1 to 3) with stock llama.cpp, with some prompts slower than
  plain decoding. With this fork's kernels, draft head and settings (G3) it is on by default: 8.06 -> 12.35 tok/s
  for the image of `426727a`, every prompt faster (docs/qwen4.md).
- The experiments ran as the unprivileged user `helper` in rootless podman (no root, no `perf`).

### Not done, not measured

- `README.md` is still upstream's and does not mention this model.

## Goals, in order

Each step is kept only if it is faster **on noir**, on the same prompts, than the step before. Speed on
cosmo decides nothing. Correctness can be checked on cosmo (below).

### G1. Baseline and profile on noir: done

Done on 2026-12-14; the tables are in [docs/qwen4.md](docs/qwen4.md#speed-on-noir), the raw logs were not kept in
the repository. What each item found:

1. Threads: 10 (one per core, `serve`'s default) is the best. 8, 12 and 16 are within the noise; 20 (two per
   core) is about 20 % slower, not the 28x collapse issue #198 saw on a Zen 2. 5 threads give about 80 % of 10.
2. Speculation: depth 1 9.89, depth 2 9.71, depth 3 10.49 against 8.23 plain. Depth 2 is held back by a
   llama.cpp quirk (G3).
3. Memory mapping: none. `--load-mode none` (this llama.cpp's spelling of `--no-mmap`) gives 8.17 against 8.18.
   Huge pages were left `always`; with no difference here there is no reason to ask for root to turn them off.
4. Tensor types: "The weights, by type" above.
5. Where the time goes (`bench/profile.sh --phase decode`, 10 threads): `ggml_vec_dot_q8_0_q8_0` 35 %, threads
   waiting between operations 14 %, `q6_K` 12 %, `q5_K` 7.5 %, `q4_K` 6.8 %, the rest about 16 % (17 % of the
   samples were the prompts being read). Against the bytes each reads, the Q8_0 and Q6_K dot products already run
   at about memory speed; Q5_K and Q4_K at about 70 to 75 % of it.

Also measured: pinning threads one per core (`OMP_PLACES=cores OMP_PROC_BIND=close`) and spinning waiters
(`OMP_WAIT_POLICY=active`) change nothing measurable. The waiting is not the scheduler's doing.

### G2. Kernels for Ivy Bridge (plain decoding)

What G1 found decides this: **plain decoding is within about a third of the memory system's limit, and the
largest dot products already read at that limit.** A faster single-token dot product cannot win much. On noir
with 10 threads, llama.cpp's own Q8_0 routine reads 36.4 GB/s from memory against 38.3 GB/s for a plain read
of the same bytes (`bench/ivb/q8_0-panel-bench.c bench 10 1024`).

Kernels tried:

| Kernel | On noir | Kept |
|---|---|---|
| Q8_0 row panel, 1 to 8 rows per pass over one activation column (`bench/ivb/q8_0-panel.h`), bit-identical to llama.cpp's routine | one core, weights in cache: up to +24 %. 10 threads from memory: 10 to 25 % **slower** than llama.cpp's routine (a panel reads several streams in one 4 KiB page and the hardware prefetcher follows one; software prefetch wins part of it back) | no: kept in `bench/ivb/` as the measurement |

What is left for plain decoding, by size, none of it a kernel of the kind planned here:

1. Threads waiting between operations, 14 % of the samples. Not scheduling (pinning and spinning change
   nothing). A token runs several hundred small operations, each ending in a barrier; fewer, larger
   operations is graph-level work in llama.cpp (`src/models/qwen4exp.cpp`), not a dot product.
2. The Q4_K and Q5_K expert dot products, at 70 to 75 % of memory speed: at most about 4 % of a token.
3. The rest (`hc_post`, `memcpy`, the F32 router, BF16 matrices, sampling): about 16 %, in many pieces.

So the speed is in G3: reading the weights once for several tokens.

Rules for every kernel:

- It lives in `mainline/kernels/`, is wired in by one small patch in `mainline/patches/` (pattern:
  `patches/0001-ptq1-fast-path-and-rowsplit.patch`, an early-out at the top of the op), and has an
  environment switch that returns to stock llama.cpp (say `GGML_IVB=0`), so both run from one image.
- It has a scalar reference and an exactness test (pattern: `tests/kernel_avx2.c` and
  `tests/test_kernel_avx2.py`). State what "exact" means for it: bit-identical to the scalar reference of
  the same summation order is the bar upstream set for its own kernels.
- It is compiled for every CPU variant llama.cpp builds, so guard it by feature macros
  (`__AVX__`, `__F16C__`, and `!defined(__AVX2__)` where it is not meant to replace the AVX2 code).
- Greedy replies with the switch on and off are compared on the benchmark prompts and the count of
  identical ones is reported, as upstream does.

### G3. Speculation on a CPU

`--spec` is the one setting that beats the memory limit, because a verify step reads the weights once for several
tokens: on noir, stock llama.cpp, plain 8.23 tok/s, depth 1 9.89, depth 2 9.71, depth 3 10.49 (G1.2). What a step
costs by its number of tokens (`llama-bench -p 1,2,3,4,5,6,8 -n 0`, stock): 128, 153, **206**, 223, 273, 332 and
409 ms. A step of 3 tokens costs much more than 2 and almost as much as 4: for 3 columns, llamafile's Q8_0 tile
(`tinyBLAS_Q0_AVX`, 16 vector registers, no AVX2) reads the weights twice, a 4x2 tile for two columns and a 4x1 tile
for the third. Q8_0 is 60 % of the bytes a token reads.

Kernels for the verify step (each bit-identical per column to llama.cpp's single-token routine):

| Kernel | On noir | Kept |
|---|---|---|
| Q8_0 columns: one weight row against 2 to 4 columns per pass (`mainline/kernels/ivb-q8_0-cols.h`, `patches/0001`) | from memory, 10 threads: 2/3/4 columns take 1.35/1.84/2.37x one column, llamafile's tile 2.03/3.54/3.49x (`bench/ivb/q8_0-cols-bench.cpp`). In the engine, same image, off then on, twice in opposite orders: depth 2 9.81/9.67 -> 10.58/10.97 tok/s (**+11 %**), depth 3 10.19/10.79 -> 11.74/10.86 (**+8 %**), depth 1 and plain decoding unchanged | yes |
| Q6_K columns (`kernels/ivb-q6_K-cols.h`, `patches/0002`): the 6-bit unpacking and scales once per weight row instead of once per column, for the output head and the experts' Q6_K down projections | one cosmo core: 2/3/4 columns 1.33/2.28/2.56x one column against 1.90/2.75/3.59x. In the engine (`bench/ab.sh`): +1.5 % at depth 2 and at depth 3, every prompt faster | yes |

Other changes to speculation, measured the same way (docs/qwen4.md, "This fork's kernels on noir"):

| Change | On noir | Kept |
|---|---|---|
| The draft head over the 65,536 most frequent tokens (`patches/0003`, the ternary engine's X1 list): a draft no longer reads the 0.42 GB output head | +5.6 % at depth 3, every prompt; same replies | yes, `serve` sets it |
| Stop a draft below probability 0.5 (`--spec-draft-p-min`, llama.cpp's own) | +3.8 % at depth 3; 0.7 no better | yes, `serve` sets it |
| Depth 3 against 2 and 4 | 3 beats 2 by about 3 % and 4 by 9 % (5 tokens are past the column kernels) | depth 3 |
| Speculation on by default | faster than plain decoding on all 14 prompts tried, +8 to +69 %, median +31 to +38 % | yes |

Also seen: llamafile's tile gives different bits from the single-token routine (73 % of results in the benchmark), so
with stock llama.cpp a verify step does not compute these matmuls as plain decoding does. Greedy replies with
speculation equal plain decoding's on 13 of 24 prompts (cosmo, noir's CPU variant), with the Q8_0 kernel on or off.

Where a speculative step's time goes now (`bench/profile.sh -- --spec --spec-depth 3`, noir, the Q8_0 kernel on,
before the draft-head and Q6_K changes): the Q8_0 column kernel 21 %, Q6_K 19 %, threads waiting 14 %, Q5_K 13 %,
Q4_K 7 %. Next:

1. Profile again with everything on: the draft head and Q6_K change that picture.
2. ~~Columns for 5 to 8 tokens.~~ Tried (2026-12-14): letting the dense hook take up to 8 columns, in groups of 4
   with the row in cache, makes depth 4 0.97x depth 3 instead of 0.91x (`bench/ab.sh`, per prompt 0.91 to 1.06),
   but not faster than depth 3: fewer drafts are accepted (67 against 74 %). Depth 3 stays, so the change was not
   kept. Worth trying again only with a better draft head.
3. Q4_K and Q5_K expert columns are worth little: in a verify step of 4 tokens, 32 expert choices over 256
   experts per layer, so most experts see one token. A faster single-token Q4_K / Q5_K routine is not worth it
   either: llama.cpp's own read at 94 to 96 % of a plain read with 10 threads (89 to 93 % at the down
   projections' 512 values; `bench/ivb/kquant-stock-bench.cpp`, noir, 2026-12-14), so at most about 1 % overall.
   Their share of a step (21 % with everything on) is the experts a verify step touches: up to 4x a token's.

### G4. Agent loops (optional)

openset-llm's resume and tool-turn patches (`patches/0006`, `0007`, `0010`) are server-level and were
written against the PrismML fork. First check what llama.cpp `v1.1.1` already does with its own prompt cache
and context checkpoints (`serve` passes neither `--cache-ram` nor `--ctx-checkpoints` for this model, so
llama.cpp's defaults apply). Port only what is still missing.

### G5. Housekeeping

- `README.md`: a short section on this model that links `docs/qwen4.md`. CI checks that every file the
  README links to exists.
- The memory floor in `install.sh` (`MIN_RAM_KB=30000000`, "32 GB") comes from the file sizes. Replace it
  with a measured one.
- Moving the llama.cpp pin: change `MAINLINE_TAG` and `MAINLINE_SHA` in `install.sh` and
  `MAINLINE_SHA` in `tests/test_qwen4_model.py`, re-fit every patch in `mainline/patches/`, rebuild.

## Working here

```sh
./myscripts/build                 # the image for this checkout; with uncommitted changes the tag ends in -dirty
./myscripts/run                   # serve on http://127.0.0.1:8090 with the model from /mnt/noir/... (or /main/...)
AS_NOIR=1 ./myscripts/run         # the same with only the CPU variants noir can load
./myscripts/run bench --plain     # bench/quick.sh in the container
DRY_RUN=1 ./myscripts/publish     # what would be pushed. The real run is the owner's
```

- **Correctness on cosmo, speed on noir.** Code built for AVX without AVX2 runs on any newer x86-64 CPU, so
  `AS_NOIR=1` exercises noir's code path on cosmo. It cannot tell you how fast noir is.
- `publish` refuses a dirty tree, an image whose revision label is not `HEAD`, and a commit that is on no
  remote branch. Order: commit, owner pushes, `build`, owner runs `publish`, then the `containers`
  repository moves its `FROM` tag. `publish --dirty` (owner's choice, 2026-12-14) pushes the build of
  uncommitted work as `qwen4-<commit>-dirty` and moves `:qwen4` to it, warning instead of refusing; the next
  dirty build of the same commit replaces that tag.
- `install.sh`: upstream's test `tests/test_install_cached_engine_preflight.py` evaluates the **first**
  line that starts with `stamp=`. Keep the PrismML stamp line first, or that test hangs on `cat` with no
  arguments.
- `kernels/` and `patches/` identify upstream's prebuilt engine (`install.sh --engine-id` hashes
  `kernels/*`). Do not put this fork's files there; that is why `mainline/` exists.
- `serve` gives the ternary models one thread per logical CPU, as upstream does, and this model one per
  physical core. Changing the ternary default is upstream's call (issue #198).

## Open questions

1. ~~Does two threads per core collapse on Ivy Bridge as it did on Zen 2 (G1.1)?~~ No: 20 threads are about
   20 % slower than 10, not 28x.
2. ~~Which tensor types hold the weights the expert path reads (G1.4)?~~ Q4_K, Q5_K and Q6_K in about equal
   parts by block ("The weights, by type"); together 26 % of decode samples (G1.5).
3. ~~Is the engram lookup a measurable share of a token?~~ No function of it shows in the decode profile.
   llama.cpp `v1.1.1` reads its rows from the file on demand (`--lazy-mode auto`: tensors over 4 GiB) instead
   of keeping the 11.5 GB table in memory; on noir the file is in the page cache.
4. ~~Is memory bandwidth or compute the limit at 10 threads?~~ Memory, for the largest part: Q8_0 and Q6_K
   read at about memory speed (G1.5, G2). Five threads give about 80 % of ten.
5. ~~`--presence-penalty 1.5` may hurt code generation.~~ Decided (owner, 2026-12-14): `serve` is set up for
   coding, thinking on at reasoning effort xhigh with the Qwen4 card's thinking-mode sampling (temperature 1.0,
   top-p 0.95, top-k 20, presence penalty 0; the card, Qwen/Qwen4-35B-A3B-FP8, has no coding profile);
   `--no-think` gives the non-thinking settings with 1.5.
