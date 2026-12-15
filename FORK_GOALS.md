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
| `mainline/apply.sh` | applies `mainline/kernels/*` and `mainline/patches/0*.patch` to the llama.cpp checkout. **Both are empty today**: the engine is llama.cpp exactly as released |
| `serve` | `--model qwen4-35b-a3b`: one thread per physical core, 16k context, the model card's sampling, speculation only with `--spec`; `--model-file` / `OPENSET_LLM_MODEL_FILE` for a copy you downloaded yourself; the ternary models' switches are refused |
| `bench/quick.sh` | the new model, `--model-file`, `--thread-sweep 5,8,10,20`, `--spec-depth 1,2,3` (one `--spec` row per draft depth), `-- <llama-server flags>` for every row; the report names the load average, governor and huge-page setting |
| `bench/profile.sh` | time per function for a decode run, sampled inside the server process (gperftools): no root, no `perf`. `myscripts/Dockerfile.profile` puts it and the profiler on top of the published image |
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

### Not done, not measured

- Nothing has run on noir. No speed for this model on a CPU without AVX2 exists, here or published.
- No kernel has been written. `mainline/kernels/` and `mainline/patches/` do not exist yet.
- Speculation (`--spec`) has had two tiny checks and no measurement (see above; the second, with
  `--spec-depth 1` on cosmo, gave 11.3 tok/s plain and 15.3 with it, 86 % of drafts accepted).
- The image is not on Docker Hub and the service is not started on noir (2026-12-14).
- `docs/qwen4.md` is a short how-to; `README.md` is still upstream's and does not mention this model.

## Goals, in order

Each step is kept only if it is faster **on noir**, on the same prompts, than the step before. Speed on
cosmo decides nothing. Correctness can be checked on cosmo (below).

### G1. Baseline and profile on noir

Needs the image published and the container in the `containers` repository running. Then, on noir:

```sh
podman run --rm -v /main/scratch/ai/llm/models/gguf:/models:ro \
  --entrypoint /opt/openset-llm/app/bench/quick.sh docker.io/iphands/openset-llm:qwen4 \
  --plain --spec --thread-sweep 5,8,10,20
```

Stop the serving container first, or the two share the cores. If it stays up, nothing may be using it: the
report's "At the start" line gives the load average. These runs need no root: an unprivileged account with
rootless podman does. Record:

1. Decode and prompt tok/s at 5, 8, 10 and 20 threads. `serve` picks 10 because openset-llm issue #198
   measured a 28x collapse at two threads per core on a Zen 2; whether Ivy Bridge behaves the same is unknown.
2. `--spec` against plain, and draft depths 1, 2, 3: `quick.sh --spec-depth 1,2,3` at the best thread count.
3. Memory mapping: the default `mmap` against `quick.sh ... -- --no-mmap`. About 3B parameters are read per
   token from 24.7 GB of weights, so TLB misses may matter. With huge pages `always`, as noir is set,
   `--no-mmap` is "anonymous memory in huge pages" against "4 KiB pages of the file". Huge pages off needs
   root and is worth asking for only if this shows a difference.
4. ~~The tensor types in the file.~~ Done from the headers: "The weights, by type" above.
5. A breakdown of one decode run by function: the Q8_0, Q6_K, Q5_K and Q4_K dot products, the expert matmul
   (`GGML_OP_MUL_MAT_ID`) against the plain one, the engram lookup, sampling. This sets the order for G2.
   The image's libraries keep their symbol tables. `perf` needs root on noir, so `bench/profile.sh` samples
   from inside the process instead (gperftools, `LD_PRELOAD`), which needs nothing from the kernel:

   ```sh
   podman build -f myscripts/Dockerfile.profile --build-arg BASE=docker.io/iphands/openset-llm:qwen4-<commit> \
          -t openset-llm-profile bench
   podman run --rm -v /main/scratch/ai/llm/models/gguf:/models:ro -v "$PWD/out:/out" openset-llm-profile --out /out
   ```

   Tried on cosmo with only noir's CPU variants in the container (2026-12-14, 2 prompts x 64 tokens,
   16 threads, 11.4 tok/s, 13,498 samples). **Not noir, and a short run**; it shows the method works and
   what the names look like: llamafile's Q8_0 matmul (`tinyBLAS_Q0_AVX::gemm`) 23 %, `ggml_vec_dot_q8_0_q8_0`
   18 %, threads waiting in libgomp 14 %, the tiled expert path (`tiled_run_microtile`) 12 %,
   `ggml_vec_dot_q6_K_q8_K` 7 %, `q5_K` 4 %, `q4_K` 3 %, `ggml_vec_dot_bf16` 2.5 %.

Write the numbers into `docs/qwen4.md` with date, commit and command, in the style of `docs/models.md`.

### G2. Kernels for Ivy Bridge

Where the work goes, in llama.cpp `v1.1.1`:

| File | What is there |
|---|---|
| `ggml/src/ggml-cpu/arch/x86/quants.c:2120` | `ggml_vec_dot_q4_K_q8_K`. Its `#elif defined __AVX__` branch (line 2204) is what noir runs today: one row against one quantized activation per call |
| same file, `:2298`, `:2508`, `:1390` | the Q5_K, Q6_K and Q8_0 dot products, for whichever types G1.4 finds |
| `ggml/src/ggml-cpu/ggml-cpu.c:1693` | `ggml_compute_forward_mul_mat_id`, the mixture-of-experts matmul, with a `_tiled` path at `:1830` |
| `ggml/src/ggml-cpu/ggml-cpu.c:1341` | `ggml_compute_forward_mul_mat` |
| `src/models/qwen4exp.cpp` | the model graph (1514 lines): experts, shared expert, SSM, engram, MTP |

**The order below was written before the weights were counted and is open until G1.5.** By weight count
Q8_0 is 53 % of a token and Q4_K 12 % ("The weights, by type"), so "a Q4_K kernel first" is unlikely to be
right: the Q8_0 path through `ggml_compute_forward_mul_mat` (`attn_qkv_gate`, `ssm_out`) and the Q6_K
`output.weight` are each larger than all Q4_K weights together.

Planned, to be confirmed or dropped by G1's profile:

1. A Q4_K row-panel kernel in 128-bit VEX code: several rows per pass against one quantized activation
   column, `pmaddubsw` + `pmaddwd` into exact int32 block sums, a float flush with separate multiply and
   add. Same idea as `kernels/ptq1-avx2.inc`'s panels, for a different weight format and half the width.
2. The expert path: quantize a token's activation once and share it across the routed experts and all
   threads; hand out (expert, row panel) chunks to the threads; prefetch the next expert's rows.
3. The same for the next weight type by share of time, if one shows up in the profile.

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

The file has its MTP head built in, and llama.cpp drives it with `--spec-type draft-mtp`. unsloth measured
1.5x on a GPU with 3 draft tokens (acceptance 0.85 / 0.68 / 0.54 for draft 1 / 2 / 3). On a CPU a verify
batch costs more, and routed experts differ per token, so a batch shares less work than in a dense model.
If G1.2 shows a gain, add kernel tiles for 2 to 4 tokens per pass and make it the default; if not, leave it
opt-in and say so.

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
  repository moves its `FROM` tag.
- `install.sh`: upstream's test `tests/test_install_cached_engine_preflight.py` evaluates the **first**
  line that starts with `stamp=`. Keep the PrismML stamp line first, or that test hangs on `cat` with no
  arguments.
- `kernels/` and `patches/` identify upstream's prebuilt engine (`install.sh --engine-id` hashes
  `kernels/*`). Do not put this fork's files there; that is why `mainline/` exists.
- `serve` gives the ternary models one thread per logical CPU, as upstream does, and this model one per
  physical core. Changing the ternary default is upstream's call (issue #198).

## Open questions

1. Does two threads per core collapse on Ivy Bridge as it did on Zen 2 (G1.1)?
2. ~~Which tensor types hold the weights the expert path reads (G1.4)?~~ Answered: Q4_K, Q5_K and Q6_K in
   about equal parts by block ("The weights, by type"). What is still open is their share of the time.
3. Is the engram lookup a measurable share of a token? The table is 11.5 GB and read by hashed lookup; on
   noir it sits on btrfs with `compress=zstd:3`, and the first read of each page comes from disk. By count
   it is 24 rows of 128 values per token (3 n-gram sizes, 8 heads), so probably not once the pages are in memory.
4. Is memory bandwidth or compute the limit at 10 threads? The 12 to 6 thread result in issue #198
   (a 4 % loss) says bandwidth on that machine; noir has four DDR3 channels.
5. `--presence-penalty 1.5` is the model card's non-thinking default and `serve` sets it. It may hurt
   code generation; a request can override it. Decide after using it.
