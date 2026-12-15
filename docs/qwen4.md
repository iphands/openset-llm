# Qwen4-35B-A3B

`--model qwen4-35b-a3b` runs Qwen4-35B-A3B in unsloth's 4-bit GGUF build (`UD-Q4_K_XL`). It is different
from every other model on [models.md](models.md):

- It is **not a ternary model**, so none of this repository's kernels are used. The engine is mainline
  llama.cpp `v1.1.1` exactly as released, built next to the ternary models' engine (`bin-mainline/`).
  The pinned PrismML fork cannot load this model: it has no `qwen4exp` architecture.
- It was added for one machine, a Xeon E5-2690 v2 (AVX and F16C, no AVX2). What is planned for that CPU,
  and what exists today, is in [FORK_GOALS.md](../FORK_GOALS.md).
- **No speed has been measured yet**, on any CPU. The numbers on the other pages do not apply to it.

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
| Context | 16,384 tokens | `--ctx N` |
| Thinking | off, with the model card's sampling for it (temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5) | `--think` (temperature 1.0, top-p 0.95, top-k 20) |
| Speculative decoding with the model's own MTP head | off: not measured on a CPU yet | `--spec` (drafts 2 tokens ahead; `--spec-depth N`) |
| Several requests at once | one | `--multi N`: llama-server's own slots, `--ctx` each |

A request that sets its own sampling values wins over these defaults. `--kv8`, `--kv6`, `--kv5`,
`--fl128`, `--spec-adapt` and `--no-x1` belong to the ternary models' engine and are refused. Agent-loop
resume is not in this engine; llama.cpp's own prompt cache is.

The memory floor `install.sh` enforces, 32 GB, comes from the file sizes and has not been measured.

## Container image

`myscripts/build` makes an image with the engine for every x86-64 CPU variant (the build happens inside
the image build), `myscripts/run` starts it here, and `myscripts/publish` pushes it as
`iphands/openset-llm:qwen4-<commit>` and `:qwen4`. Each script prints its options with `--help`. The model
is mounted, not copied in:

```sh
docker run --rm -p 127.0.0.1:8080:8080 -v /path/to/the/two/files:/models:ro iphands/openset-llm:qwen4
```

The server has no authentication: publish the port on an address you choose.
