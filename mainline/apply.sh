#!/bin/sh
# Apply this repository's changes for the second engine base to a mainline llama.cpp checkout at the commit install.sh
# pins (MAINLINE_SHA). Idempotent: the patched files are reset first.
#   sh mainline/apply.sh <llama.cpp checkout>
#
# This base runs the models the pinned PrismML fork cannot load (qwen4-35b-a3b: docs/qwen4.md). It is kept apart from
# patches/ and kernels/, which belong to the fork and identify its prebuilt engine (install.sh --engine-id).
#
# 1. mainline/kernels/*          -> ggml/src/ggml-cpu/
# 2. mainline/patches/0*.patch   in order
#
# What is there (FORK_GOALS.md has the measurements):
#   kernels/ivb-q8_0-cols.h          Q8_0 weights against 2 to 4 token columns in one pass (a speculative verify step),
#   patches/0001-ivb-q8_0-cols.patch for CPUs with AVX and no AVX2; GGML_IVB=0 turns it off at run time
#   kernels/ivb-q6_K-cols.h          the same for Q6_K (the output head, some experts), dense and expert matmuls;
#   patches/0002-ivb-q6_K-cols.patch GGML_IVB=q8_0 or GGML_IVB=q6_k picks one kernel
#   patches/0003-draft-head-token-list.patch   the draft head over a list of frequent tokens instead of all 248,320
#                                    (GGML_IVB_DRAFT_VOCAB=N, GGML_IVB_DRAFT_IDS=data/x1-draft-ids.txt)
# install.sh builds the result for the CPU it runs on or, with --portable, for every x86-64 variant, of which a CPU with
# AVX and F16C but no AVX2 gets "ivybridge".
set -eu
here=$(cd "$(dirname "$0")" && pwd)
src=${1:?usage: apply.sh <llama.cpp checkout>}
git -C "$src" checkout -q -- .
for k in "$here"/kernels/*; do
  [ -f "$k" ] || continue
  cp "$k" "$src/ggml/src/ggml-cpu/"
done
for p in "$here"/patches/0*.patch; do
  [ -f "$p" ] || continue
  git -C "$src" apply "$p"
  echo "applied: $(basename "$p")"
done
