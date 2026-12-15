#!/usr/bin/env bash
# install.sh: build (or fetch) the engine and download the model. Then run ./serve.
#
#   ./install.sh                 # CPU check, build for this machine, download + prepare the model
#   ./install.sh --portable      # build one binary set for every x86-64 CPU (picks the best kernel at run time:
#                                #   AVX-512 where the CPU has it, the 256-bit AVX2 / AVX-VNNI kernels where it does not)
#   ./install.sh --prebuilt      # fetch the engine built for the latest release instead of building (no compiler
#                                #   needed; checksum verified; must match this checkout's engine sources)
#   ./install.sh --bin-url URL   # fetch a prebuilt tarball (made by scripts/package.sh) instead of building
#   ./install.sh --no-mtp        # skip the speculative-decoding head (saves 1.4 GB of download; 1.4-1.9x slower)
#   ./install.sh --check         # only print what this machine will get, then exit
#   ./install.sh --model-only    # keep the engine already in $OPENSET_LLM_HOME/bin, just fetch + prepare the model
#   ./install.sh --model ID      # which model to prepare (also OPENSET_LLM_MODEL=ID); ./serve then starts it by default:
#                                #   27b      Ternary Bonsai 2 27B   (the default; 8 GB of RAM, 7.3 GB of download)
#                                #   27b-2.5  Ternary Bonsai 2.5 27B (8 GB of RAM, 6.2 GB of download)
#                                #   9b       Ternary Bonsai 2 9B    (4 GB of RAM, 4.7 GB of download, 2.3 GB kept)
#                                #   4b       Ternary Bonsai 2 4B    (4 GB of RAM, 2.2 GB of download, 1.1 GB kept)
#                                #   2b       Ternary Bonsai 2 2B    (2 GB of RAM, 0.4 GB of download; plain decoding)
#                                #   qwen4-35b-a3b  Qwen4-35B-A3B, 4-bit (32 GB of RAM, 36.2 GB of download). Not a ternary
#                                #            model: it runs on mainline llama.cpp with llama.cpp's own kernels (docs/qwen4.md)
#                                # Each model has its own folder, so installing one never removes another.
#   ./install.sh --engine-only   # build the chosen model's engine and stop: no model, no RAM check (for image builds)
#
# Everything goes to $OPENSET_LLM_HOME (default ~/.openset-llm). Model weights come from Hugging Face; nothing is redistributed.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PREFIX=${OPENSET_LLM_HOME:-$HOME/.openset-llm}
FORK_URL=https://github.com/PrismML-Eng/llama.cpp
FORK_SHA=e3de715222b2667c54a267441159a5729f11155e
# The second engine base, for models the pinned fork cannot load: mainline llama.cpp at a release tag. Its changes live
# in mainline/ (mainline/apply.sh), apart from patches/ and kernels/, which belong to the fork above.
MAINLINE_URL=https://github.com/ggml-org/llama.cpp
MAINLINE_TAG=v1.1.1
MAINLINE_SHA=1579b02545274244eb159d204218d8dfab37baf0
HF=${HF_ENDPOINT:-https://huggingface.co}
MODEL=${OPENSET_LLM_MODEL:-}
ENGINE_DISK_GB=2        # what the engine needs on its own: the free-disk floor below

PORTABLE=0; BIN_URL=${OPENSET_LLM_BIN_URL:-}; MTP=1; CHECK_ONLY=0; MODEL_ONLY=0; PREBUILT=0; ENGINE_ID_ONLY=0; ENGINE_ONLY=0
MODEL_IDS="27b, 27b-2.5, 9b, 4b, 2b or qwen4-35b-a3b"
RELEASE_URL=${OPENSET_LLM_RELEASE_URL:-https://github.com/opensetlabs/openset-llm/releases/latest/download}
RELEASE_TARBALL=openset-llm-linux-x86_64.tar.gz
while [ $# -gt 0 ]; do
  case $1 in
    --portable) PORTABLE=1 ;;
    --prebuilt) PREBUILT=1 ;;
    --engine-id) ENGINE_ID_ONLY=1 ;;   # for scripts/package.sh: print what identifies the engine sources, then exit
    --bin-url) [ $# -ge 2 ] || { echo "--bin-url needs a URL" >&2; exit 2; }; BIN_URL=$2; shift ;;
    --no-mtp) MTP=0 ;;
    --check) CHECK_ONLY=1 ;;
    --model-only) MODEL_ONLY=1 ;;
    --engine-only) ENGINE_ONLY=1 ;;
    --model) [ $# -ge 2 ] || { echo "--model needs a model id ($MODEL_IDS)" >&2; exit 2; }; MODEL=$2; shift ;;
    --model=*) MODEL=${1#--model=} ;;
    -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

say() { printf '\033[1m==> %s\033[0m\n' "$*"; }
die() { printf '\033[31merror:\033[0m %s\n' "$*" >&2; exit 1; }

# What the engine is built from: the pinned fork commit, the patches and the kernels. Not this script, not the docs.
engine_id() { echo "$FORK_SHA $(cat "$HERE/patches/apply.sh" "$HERE"/patches/*.patch "$HERE"/kernels/* | cksum | cut -d' ' -f1)"; }
if [ "$ENGINE_ID_ONLY" = 1 ]; then engine_id; exit 0; fi
if [ "$PREBUILT" = 1 ]; then
  [ -z "$BIN_URL" ] || die "--prebuilt and --bin-url cannot be used together"
  [ "$PORTABLE" = 0 ] || die "--prebuilt and --portable cannot be used together"
  case $(uname -m) in x86_64|amd64) ;; *) die "prebuilt engines exist for x86-64 Linux only; run plain ./install.sh to build here" ;; esac
  BIN_URL=$RELEASE_URL/$RELEASE_TARBALL
fi

# ---------------------------------------------------------------- model choice
# Without --model: the model installed last with --model (recorded in models/default), else 27b. The 27B stays where it
# always was (models/model.gguf); any other model lives in models/<id>/, so installing or switching never touches a
# model that already works, and models/default only changes once the new one is complete.
# *_REV pins a Hugging Face revision and *_SHA256 is checked after the download (the 27B: "main", unchecked, as before).
SET_DEFAULT=1; [ -n "$MODEL" ] || { SET_DEFAULT=0; MODEL=$(cat "$PREFIX/models/default" 2>/dev/null || echo 27b); }
# HEAD: where the multi-token-prediction head for speculative decoding comes from. graft: the MTP layer of a second
# file is attached to the model (scripts/graft_mtp.py); infile: the model file already has it; none: no head is
# published for this model, so it runs with plain decoding.
MODEL_WHY="The model alone is ~6 GB resident and the server needs close to 8 GB at its peak; below 8 GB it will be OOM-killed."
BASE_REV=main; BASE_SHA256=; MTP_REPO=; MTP_FILE=; MTP_REV=main; MTP_SHA256=; HEAD=graft; MDIR=$PREFIX/models/$MODEL
# ENGINE: prism = the pinned PrismML fork with this repository's patches and ternary kernels; mainline = llama.cpp at
# $MAINLINE_TAG. MODEL_FILE: the file whose presence means the model is complete, and the one ./serve loads.
# SHARD_*: a second file that llama.cpp loads together with the first (a split GGUF); it keeps the split naming.
ENGINE=prism; MODEL_FILE=model.gguf; SHARD_FILE=; SHARD_DEST=; SHARD_SHA256=
case $MODEL in
  27b)
    BASE_REPO=prism-ml/Ternary-Bonsai-2-27B-gguf;  BASE_FILE=Ternary-Bonsai-2-27B-PTQ1_0.gguf
    MTP_REPO=unsloth/Qwen3.8-27B-GGUF;             MTP_FILE=MTP/mtp-Qwen3.8-27B-Q4_0.gguf
    MDIR=$PREFIX/models
    MIN_RAM_KB=7600000      # an "8 GB" machine reports ~7.6-8.1 GB; the server's resident set is ~7.0 GB
    MODEL_PEAK_GB=13        # base 6.0 + MTP sidecar 1.4 + grafted model 6.2 at peak (13.6, rounded down)
    MODEL_RAM="8 GB" ;;
  27b-2.5)
    BASE_REPO=prism-ml/Ternary-Bonsai-2.5-27B-GGUF; BASE_FILE=Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf; HEAD=infile
    BASE_REV=28a7093cc25bc151cc2b284c5570f12ce343fdcf; BASE_SHA256=e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431
    MIN_RAM_KB=7600000; MODEL_PEAK_GB=7; MODEL_RAM="8 GB" ;;
  9b)
    # the multi-token-prediction head comes from PrismML's own PQ2_0-MTP file in the same repository: graft_mtp.py
    # takes that file's MTP layer exactly as it takes unsloth's sidecar for the 27B
    BASE_REPO=prism-ml/Ternary-Bonsai-2-9B-gguf;   BASE_FILE=Ternary-Bonsai-2-9B-PTQ1_0.gguf
    BASE_REV=82265ccc78ddaac4700286a35e9badcc32376dd9; BASE_SHA256=3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b
    MTP_REPO=$BASE_REPO;                           MTP_FILE=Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf
    MTP_REV=$BASE_REV;      MTP_SHA256=c79fcdfaf6b7bf47089b50dadcfd11f9ce7d3e96adf3bbefde7912e5ef69e22b
    MIN_RAM_KB=3500000      # a "4 GB" machine reports ~3.6-3.9 GB; the server holds ~2.5 GB and ran inside a 3 GB limit
    MODEL_PEAK_GB=7         # base 2.0 + the file that carries the head 2.7 + grafted model 2.3 at peak
    MODEL_RAM="4 GB"; MODEL_WHY="The server holds about 2.5 GB with this model; it was not tested in less than a 3 GB memory limit." ;;
  4b)
    BASE_REPO=prism-ml/Ternary-Bonsai-2-4B-gguf;   BASE_FILE=Ternary-Bonsai-2-4B-PTQ1_0.gguf
    BASE_REV=50ebba61be85e5be07e8083db468ace0fc1bac43; BASE_SHA256=56711263ec9a9ffeaa74a3a0e58dece8127cf9268404746c721113ca76994d60
    MTP_REPO=$BASE_REPO;                           MTP_FILE=Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf
    MTP_REV=$BASE_REV;      MTP_SHA256=0acf517de1dc3d85c403a60df6b8b07a4878ac174f368d4390be98406a4d6c0d
    MIN_RAM_KB=3500000; MODEL_PEAK_GB=4; MODEL_RAM="4 GB"; MODEL_WHY="The server holds about 1.7 GB with this model; inside a 2 GB memory limit it ran, but slower." ;;
  2b)
    BASE_REPO=prism-ml/Ternary-Bonsai-2-2B-gguf;   BASE_FILE=Ternary-Bonsai-2-2B-PTQ1_0.gguf; HEAD=none
    BASE_REV=a6032a5089ac27e96be3a80c7b42d1ad0bd89887; BASE_SHA256=36061ad406df8a4903a6db005be350c50fabfaf717f9ef0acf4b76adcd9929fa
    MIN_RAM_KB=1800000      # a "2 GB" machine; the server ran inside a 2 GB memory limit with 1.1 GB in use at its peak
    MODEL_PEAK_GB=1; MODEL_RAM="2 GB"; MODEL_WHY="The server holds about 0.6 GB with this model; it was not tested in less than a 2 GB memory limit." ;;
  qwen4-35b-a3b)
    # Qwen4-35B-A3B (a mixture-of-experts model: 35B parameters, about 3B used per token) in unsloth's 4-bit build.
    # The pinned fork has no qwen4exp architecture and this repository's kernels read ternary PTQ1_0 weights only, so
    # this model runs on mainline llama.cpp with llama.cpp's own kernels. Two files: the weights, with the
    # multi-token-prediction head already in them, and the n-gram embedding ("engram") table.
    ENGINE=mainline; HEAD=infile; MODEL_FILE=model-00001-of-00002.gguf; SHARD_DEST=model-00002-of-00002.gguf
    BASE_REPO=unsloth/Qwen4-35B-A3B-GGUF; BASE_REV=3260a77d6f04ad2a5b227b1915b6a1d148140fad
    BASE_FILE=UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
    BASE_SHA256=df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6
    SHARD_FILE=UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
    SHARD_SHA256=419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
    MIN_RAM_KB=30000000     # a "32 GB" machine. A floor from the file sizes, not from a measurement (docs/qwen4.md)
    MODEL_PEAK_GB=37        # 24.7 GB of weights + the 11.5 GB table; nothing is rewritten after the download
    MODEL_RAM="32 GB"; MODEL_WHY="Its weights are 24.7 GB and every token reads part of them; the 11.5 GB table on top is read by lookup. Not measured in less." ;;
  *) die "unknown model: $MODEL (choose $MODEL_IDS)" ;;
esac
case $ENGINE in
  mainline) BIN_DIR=$PREFIX/bin-mainline; SRC=$PREFIX/llama.cpp-mainline ;;
  *)        BIN_DIR=$PREFIX/bin;          SRC=$PREFIX/llama.cpp ;;
esac
if [ "$ENGINE" = mainline ] && [ -n "$BIN_URL" ]; then
  die "no prebuilt engine exists for the $MODEL model: run ./install.sh --model $MODEL to build it here"
fi
[ "$ENGINE_ONLY" = 0 ] || [ "$MODEL_ONLY" = 0 ] || die "--engine-only and --model-only cannot be used together"
MIN_DISK_GB=$((MODEL_PEAK_GB + ENGINE_DISK_GB))   # a fresh install's model peak plus the engine (27b: 15, 9b: 9)

# ---------------------------------------------------------------- CPU check
cpu_path() {
  local arch flags; arch=$(uname -m)
  case $arch in
    x86_64|amd64)
      flags=" $(grep -m1 '^flags' /proc/cpuinfo 2>/dev/null | cut -d: -f2) "
      has() { case $flags in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
      if [ "$ENGINE" = mainline ]; then
        # this model does not use the ternary kernels: what counts is which of llama.cpp's own kernels the CPU gets
        if has avx2 && has fma && has f16c; then
          echo "stock|AVX2 or newer: llama.cpp's own kernels"
        elif has avx; then
          echo "avx|AVX, no AVX2 (Sandy Bridge / Ivy Bridge class): llama.cpp's 128-bit kernels; not measured yet"
        else
          echo "fallback|no AVX: llama.cpp's generic kernels. It will run, slowly"
        fi
      elif has avx512f && has avx512bw && has avx512_vnni && has avx512vbmi; then
        echo "fast|AVX-512 VNNI + VBMI: full fast path"
      elif has avx512f && has avx512bw && has avx512_vnni; then
        echo "partial|AVX-512 VNNI without VBMI: partial fast path (slower than the full one)"
      elif has avx512f && has avx2 && has fma && has f16c; then
        echo "avx2|AVX-512 without VNNI: the 256-bit kernels (not measured on this CPU class)"
      elif has avx2 && has fma && has f16c && has avx_vnni; then
        echo "avx2|AVX2 + AVX-VNNI, no AVX-512: the 256-bit kernels (checked under an emulated CPU of this kind; not measured on one yet)"
      elif has avx2 && has fma && has f16c; then
        echo "avx2|AVX2, no AVX-512: the 256-bit kernels (0.7x of the AVX-512 path's plain decoding speed on an Ice Lake server with AVX-512 disabled)"
      elif has avx2; then
        echo "fallback|AVX2 without FMA: the fork's own ternary kernel. It will run, slowly"
      else
        echo "fallback|no AVX2: the generic kernel. It will run, slowly"
      fi ;;
    aarch64|arm64)
      if [ "$ENGINE" = mainline ]; then echo "stock|ARM: llama.cpp's own kernels; not measured"
      else echo "fallback|ARM: builds and runs on the fork's own kernel; not yet tuned or measured"; fi ;;
    *) echo "unsupported|$arch is not supported" ;;
  esac
}
[ "$(uname -s)" = Linux ] || die "Linux only for now (on a Mac, PrismML's Metal build is the faster choice)."
CPU=$(cpu_path); CPU_KIND=${CPU%%|*}
say "CPU: $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2 | sed 's/^ //' || uname -m)"
say "Path: ${CPU#*|}"
[ "$CPU_KIND" = unsupported ] && die "${CPU#*|}"

# ---------------------------------------------------------------- RAM / disk check
mem_kb=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)
if [ -r /sys/fs/cgroup/memory.max ]; then           # containers: the cgroup limit is what counts
  lim=$(cat /sys/fs/cgroup/memory.max)
  [ "$lim" != max ] && [ $((lim / 1024)) -lt "$mem_kb" ] && mem_kb=$((lim / 1024))
fi
say "RAM: $((mem_kb / 1024)) MiB"
say "Model: $MODEL"
if [ "$ENGINE_ONLY" = 0 ] && [ "$mem_kb" -lt "$MIN_RAM_KB" ]; then
  hint=; small=
  if [ "$MIN_RAM_KB" -gt 3500000 ] && [ "$mem_kb" -ge 3500000 ]; then small=9b
  elif [ "$MIN_RAM_KB" -gt 1800000 ] && [ "$mem_kb" -ge 1800000 ]; then small=2b; fi
  [ -z "$small" ] || hint="
       A smaller model runs on this machine: ./install.sh --model $small"
  die "the $MODEL model needs a machine with at least $MODEL_RAM of RAM (found $((mem_kb / 1024)) MiB).
       $MODEL_WHY$hint"
fi
[ "$CHECK_ONLY" = 1 ] && exit 0
mkdir -p "$BIN_DIR" "$PREFIX/models"
free_gb=$(df -Pk "$PREFIX/models/" | awk 'NR==2 {print int($4/1048576)}')
have_gb=0   # already-downloaded parts of this model count; another installed model does not
for part in "$MDIR"/base.gguf "$MDIR"/base.gguf.part "$MDIR"/mtp-sidecar.gguf "$MDIR"/mtp-sidecar.gguf.part \
            ${SHARD_DEST:+"$MDIR/$SHARD_DEST" "$MDIR/$SHARD_DEST.part"}; do
  [ -e "$part" ] && have_gb=$((have_gb + $(du -skL "$part" | awk '{print int($1/1048576)}')))
done
# A model file at model.gguf means the download and graft below are skipped (the model phase
# tests the same path); this check does not look inside it, so an existing file that is not a model
# still fails later, as it did before.
if [ -f "$MDIR/$MODEL_FILE" ] || [ "$ENGINE_ONLY" = 1 ]; then
  need=$ENGINE_DISK_GB   # no download, no graft left: only the engine
else
  need=$((MIN_DISK_GB - have_gb))
fi
[ "$need" -lt "$ENGINE_DISK_GB" ] && need=$ENGINE_DISK_GB
[ "$free_gb" -ge "$need" ] || die "need ~${need} GB free disk under $PREFIX (found ${free_gb} GB). Set OPENSET_LLM_HOME to put it elsewhere."
[ "$ENGINE_ONLY" = 1 ] || mkdir -p "$MDIR"   # only now: a run that stops at a check above leaves no empty model folder behind

# ---------------------------------------------------------------- tools
SUDO=; [ "$(id -u)" = 0 ] || { command -v sudo >/dev/null && sudo -n true 2>/dev/null && SUDO=sudo; }
apt_install() { [ -n "$SUDO" ] || [ "$(id -u)" = 0 ] || return 1; command -v apt-get >/dev/null || return 1
  $SUDO apt-get update -qq && DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y -qq "$@" >/dev/null; }
need_tools=()
command -v curl >/dev/null || need_tools+=(curl)
command -v python3 >/dev/null || need_tools+=(python3)
BUILD=1; { [ -n "$BIN_URL" ] || [ "$MODEL_ONLY" = 1 ]; } && BUILD=0
# An engine already built from these sources leaves this run no engine work, so decide the cache here,
# before the tool checks: a cached install must not be asked for a compiler it will not use.
if [ "$BUILD" = 1 ]; then
  if [ "$ENGINE" != mainline ]; then
    stamp="$FORK_SHA portable=$PORTABLE $(cat "$HERE/install.sh" "$HERE/patches/apply.sh" "$HERE"/patches/*.patch "$HERE"/kernels/* | cksum | cut -d' ' -f1)"
  else   # the other engine base is identified by its own commit and its own sources; patches/ and kernels/ need not exist
    mainline_sources=("$HERE/install.sh" "$HERE/mainline/apply.sh")
    for f in "$HERE"/mainline/patches/*.patch "$HERE"/mainline/kernels/*; do [ -f "$f" ] && mainline_sources+=("$f"); done
    stamp="$MAINLINE_SHA portable=$PORTABLE $(cat "${mainline_sources[@]}" | cksum | cut -d' ' -f1)"
  fi
  if [ -x "$BIN_DIR/llama-server" ] && [ "$(cat "$BIN_DIR/.stamp" 2>/dev/null)" = "$stamp" ]; then
    say "Engine already built for this source; skipping the build"
    BUILD=0
  fi
fi
NEED_GIT=$BUILD
# Will this run graft a head onto the model it was asked for? Decided from that model's own folder, so installing a
# second model next to a finished one still gets git and the Python modules the graft needs.
GRAFT=0; [ "$MTP" = 1 ] && [ "$HEAD" = graft ] && [ "$ENGINE_ONLY" = 0 ] && [ ! -f "$MDIR/$MODEL_FILE" ] && GRAFT=1
if [ "$GRAFT" = 1 ] && [ ! -d "$PREFIX/llama.cpp/gguf-py" ]; then NEED_GIT=1; fi
if [ "$NEED_GIT" = 1 ]; then command -v git >/dev/null || need_tools+=(git); fi
if [ "$BUILD" = 1 ]; then
  command -v cmake >/dev/null || need_tools+=(cmake)
  command -v c++ >/dev/null || need_tools+=(build-essential)
  command -v ninja >/dev/null || need_tools+=(ninja-build)
fi
if [ ${#need_tools[@]} -gt 0 ]; then
  say "Installing: ${need_tools[*]}"
  apt_install "${need_tools[@]}" || true
fi
PY=python3
# the MTP graft reads GGUF (gguf-py: numpy, pyyaml). It runs as python3 -I below, which sees neither the user's
# site-packages (pip install --user) nor PYTHONPATH, so look for the modules the same way
if [ "$GRAFT" = 1 ] && ! python3 -I -c 'import numpy, yaml' 2>/dev/null; then
  say "Setting up a Python venv with numpy + pyyaml (to attach the multi-token-prediction head)"
  if python3 -m venv "$PREFIX/venv" >/dev/null 2>&1 || { apt_install python3-venv && python3 -m venv "$PREFIX/venv"; }; then
    "$PREFIX/venv/bin/pip" install -q numpy pyyaml && PY=$PREFIX/venv/bin/python
  else
    apt_install python3-numpy python3-yaml || die "need numpy + pyyaml for the MTP graft: install python3-numpy python3-yaml, or rerun with --no-mtp"
  fi
fi
if [ "$BUILD" = 1 ] && ! command -v cmake >/dev/null; then   # no apt/sudo: cmake + ninja from PyPI
  [ "$PY" = python3 ] && { python3 -m venv "$PREFIX/venv" && PY=$PREFIX/venv/bin/python; }
  "$PREFIX/venv/bin/pip" install -q cmake ninja && export PATH="$PREFIX/venv/bin:$PATH"
fi
for t in curl python3; do command -v $t >/dev/null || die "missing $t"; done
if [ "$NEED_GIT" = 1 ]; then command -v git >/dev/null || die "missing git; install git to build the engine or fetch the MTP reader"; fi
if [ "$BUILD" = 1 ]; then for t in cmake c++; do command -v $t >/dev/null || die "missing $t. On Ubuntu or Debian: sudo apt install -y build-essential cmake git (or use --bin-url)"; done; fi

# ---------------------------------------------------------------- engine
begin_bin_update() {
  BIN_STAGE=$(mktemp -d "$PREFIX/.bin.XXXXXX")
  BIN_PREVIOUS=$BIN_STAGE.previous
  cleanup_bin_update() {
    local update_status=$?
    trap - EXIT
    trap '' INT TERM
    if [ -d "$BIN_PREVIOUS" ] && [ ! -e "$BIN_DIR" ]; then
      if ! mv "$BIN_PREVIOUS" "$BIN_DIR"; then
        echo "could not restore the previous engine; binaries remain in $BIN_PREVIOUS" >&2
        [ "$update_status" != 0 ] || update_status=1
      fi
    fi
    if ! rm -rf "$BIN_STAGE"; then
      echo "could not remove the staging directory $BIN_STAGE" >&2
      [ "$update_status" != 0 ] || update_status=1
    fi
    exit "$update_status"
  }
  trap cleanup_bin_update EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
}

publish_bin_update() {
  mv "$BIN_DIR" "$BIN_PREVIOUS"
  if mv "$BIN_STAGE" "$BIN_DIR"; then
    :
  else
    update_status=$?
    echo "could not publish the engine; restoring the previous binaries" >&2
    exit "$update_status"
  fi
  rm -rf "$BIN_PREVIOUS"
  trap - EXIT INT TERM
}

if [ "$MODEL_ONLY" = 1 ]; then
  :
elif [ -n "$BIN_URL" ]; then
  say "Fetching prebuilt binaries: $BIN_URL"
  begin_bin_update
  if [ "$PREBUILT" = 1 ]; then
    # download to a file first: the checksum is checked before anything is unpacked or run
    curl -fSL --retry 3 -o "$BIN_STAGE/.download" "$BIN_URL" \
      || die "could not download $BIN_URL
       Releases before 0.3.3 carry no prebuilt engine. Run plain ./install.sh to build the engine here instead."
    sums=$(curl -fsSL --retry 3 "$RELEASE_URL/SHA256SUMS") || die "could not download $RELEASE_URL/SHA256SUMS"
    want=$(printf '%s\n' "$sums" | awk -v f="$RELEASE_TARBALL" '$2 == f || $2 == "*" f {print $1; exit}')
    got=$(sha256sum "$BIN_STAGE/.download" | cut -d' ' -f1)
    [ -n "$want" ] && [ "$want" = "$got" ] || die "checksum mismatch for $RELEASE_TARBALL (expected ${want:-no entry in SHA256SUMS}, got $got); nothing was installed"
    tar -xzf "$BIN_STAGE/.download" -C "$BIN_STAGE" --strip-components=1 || die "could not unpack $BIN_URL"
    rm -f "$BIN_STAGE/.download"
    if [ "$(cat "$BIN_STAGE/.engine-id" 2>/dev/null)" != "$(engine_id)" ]; then
      die "the latest release's engine was built from different engine sources than this checkout (patches or kernels differ).
       Check out the latest release tag, or run plain ./install.sh to build the engine here."
    fi
  else
    curl -fSL --retry 3 "$BIN_URL" | tar -xz -C "$BIN_STAGE" --strip-components=1 \
      || die "could not download or unpack $BIN_URL"
  fi
  # a prebuilt engine only runs on the distribution it was built on or a newer one: find out now, before the download
  engine_starts() { ver=$(LD_LIBRARY_PATH="$BIN_STAGE" "$BIN_STAGE/llama-server" --version 2>&1); }
  if ! engine_starts && case $ver in *libgomp.so.1*) true ;; *) false ;; esac; then
    say "Installing: libgomp1"; apt_install libgomp1 || true   # the one runtime library a bare system often lacks
  fi
  if ! engine_starts; then
    printf '%s\n' "$ver" | head -6 >&2
    die "the prebuilt engine cannot start on this system (the loader's reason is above).
       A missing library or a 'version ... not found' line means it was built on a newer distribution than this one.
       Run plain ./install.sh to build the engine here instead."
  fi
  publish_bin_update
fi
if [ "$BUILD" = 1 ] && [ "$ENGINE" = mainline ]; then
  # one commit, not the history: the pinned commit is fetched by its id
  if ! git -C "$SRC" cat-file -e "$MAINLINE_SHA^{commit}" 2>/dev/null; then
    say "Fetching llama.cpp $MAINLINE_TAG @ ${MAINLINE_SHA:0:7}"
    for try in 1 2 3; do   # GitHub drops a connection now and then
      rm -rf "$SRC"; git init -q "$SRC" && git -C "$SRC" fetch -q --depth 1 "$MAINLINE_URL" "$MAINLINE_SHA" && break
      [ "$try" = 3 ] && die "could not fetch $MAINLINE_URL after 3 tries; check the network and run this again"
      sleep 5
    done
  fi
  git -C "$SRC" checkout -q -f "$MAINLINE_SHA"
  sh "$HERE/mainline/apply.sh" "$SRC"
  common=(-DCMAKE_BUILD_TYPE=Release -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF)
elif [ "$BUILD" = 1 ]; then
  if [ ! -d "$SRC/.git" ]; then
    say "Cloning PrismML llama.cpp @ ${FORK_SHA:0:7}"
    for try in 1 2 3; do   # GitHub drops a connection now and then
      rm -rf "$SRC"; git clone -q "$FORK_URL" "$SRC" && break
      [ "$try" = 3 ] && die "could not clone $FORK_URL after 3 tries; check the network and run this again"
      sleep 5
    done
  fi
  git -C "$SRC" checkout -q "$FORK_SHA"
  sh "$HERE/patches/apply.sh" "$SRC"
  common=(-DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF)
fi
if [ "$BUILD" = 1 ]; then
  gen=(); command -v ninja >/dev/null && gen=(-G Ninja)
  if [ "$PORTABLE" = 1 ]; then
    say "Building (portable: every x86-64 kernel variant, chosen at run time)"
    flags=(-DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON
           -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON "-DCMAKE_INSTALL_RPATH=\$ORIGIN")
  else
    say "Building for this CPU (-march=native)"
    flags=(-DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF)
  fi
  rm -rf "$SRC/build"
  cmake -S "$SRC" -B "$SRC/build" "${gen[@]}" "${common[@]}" "${flags[@]}" >"$PREFIX/build.log" 2>&1 \
    || { tail -20 "$PREFIX/build.log"; die "cmake configure failed (log: $PREFIX/build.log)"; }
  # containers: nproc can be the host's thread count (seen: 64 under an 8-CPU, 16 GB limit), and 64 compilers OOM
  # the box. Cap the jobs by the cgroup CPU quota and by ~1 GiB of free memory per job.
  jobs=$(nproc)
  if [ -r /sys/fs/cgroup/cpu.max ]; then
    read -r q p < /sys/fs/cgroup/cpu.max
    [ "$q" != max ] && [ $(( (q + p - 1) / p )) -lt "$jobs" ] && jobs=$(( (q + p - 1) / p ))
  fi
  free_kb=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
  if [ -r /sys/fs/cgroup/memory.max ] && [ "$(cat /sys/fs/cgroup/memory.max)" != max ]; then
    cg_kb=$(( ($(cat /sys/fs/cgroup/memory.max) - $(cat /sys/fs/cgroup/memory.current 2>/dev/null || echo 0)) / 1024 ))
    [ "$cg_kb" -lt "$free_kb" ] && free_kb=$cg_kb
  fi
  [ $((free_kb / 1048576)) -lt "$jobs" ] && jobs=$((free_kb / 1048576))
  [ "$jobs" -lt 1 ] && jobs=1
  cmake --build "$SRC/build" -j "$jobs" >>"$PREFIX/build.log" 2>&1 \
    || { tail -30 "$PREFIX/build.log"; die "build failed (log: $PREFIX/build.log)"; }
  begin_bin_update
  cp -a "$SRC/build/bin/llama-server" "$BIN_STAGE/"
  for artifact in "$SRC/build/bin/llama-bench" "$SRC/build/bin/llama-cli" "$SRC"/build/bin/*.so*; do
    [ -e "$artifact" ] || continue
    cp -a "$artifact" "$BIN_STAGE/"
  done
  echo "$stamp" > "$BIN_STAGE/.stamp"
  if ! LD_LIBRARY_PATH="$BIN_STAGE" "$BIN_STAGE/llama-server" --version >>"$PREFIX/build.log" 2>&1; then
    die "the built engine cannot start (log: $PREFIX/build.log); keeping the previous engine"
  fi
  publish_bin_update
fi
[ -x "$BIN_DIR/llama-server" ] || die "no llama-server in $BIN_DIR"
if [ "$ENGINE_ONLY" = 1 ]; then say "Done. The engine for the $MODEL model is in $BIN_DIR (no model was fetched)"; exit 0; fi

# ---------------------------------------------------------------- model
M=$MDIR
# A model starts like one: a GGUF file begins with the magic (the format version follows it). curl's exit status
# and byte count say nothing about the body; a proxy or a mirror that answers with a sign-in or error page looks
# like a finished download, and the file it wrote would be published as the model.
gguf_ok() {   # file
  [ "$(head -c 4 "$1" 2>/dev/null)" = GGUF ]
}
get() {   # repo file dest [revision [sha256]]
  [ -f "$3" ] && return 0
  say "Downloading $1/$2"
  local auth=(); [ -n "${HF_TOKEN:-}" ] && auth=(-H "Authorization: Bearer $HF_TOKEN")
  local url=$HF/$1/resolve/${4:-main}/$2
  if curl -fL --retry 5 -C - "${auth[@]}" -o "$3.part" "$url"; then
    :
  else
    download_status=$?
    if [ "$download_status" = 33 ]; then
      say "The server does not support resuming $2; restarting the download"
      curl -fL --retry 5 "${auth[@]}" -o "$3.part" "$url" \
        || die "the download of $2 failed; run ./install.sh again to resume it"
    else
      die "the download of $2 failed; run ./install.sh again to resume it"
    fi
  fi
  if ! gguf_ok "$3.part"; then
    rm -f "$3.part"
    die "$2 is not a GGUF model file: the download from $url did not start with a model header.
       A proxy, a mirror or a captive network can send a web page instead of the file.
       The partial download was removed; run ./install.sh again to fetch it, or try another network."
  fi
  if [ -n "${5:-}" ]; then
    local got; got=$(sha256sum "$3.part" | cut -d' ' -f1)
    if [ "$got" != "$5" ]; then
      rm -f "$3.part"
      die "$2 does not match its published checksum (expected $5, got $got).
       The download was removed; run ./install.sh again to fetch it."
    fi
  fi
  mv "$3.part" "$3"
}
if [ ! -f "$M/$MODEL_FILE" ]; then
  get "$BASE_REPO" "$BASE_FILE" "$M/base.gguf" "$BASE_REV" "$BASE_SHA256"
  # the second file of a split model first: the model counts as complete once $MODEL_FILE is there
  [ -z "$SHARD_FILE" ] || get "$BASE_REPO" "$SHARD_FILE" "$M/$SHARD_DEST" "$BASE_REV" "$SHARD_SHA256"
  if [ "$MTP" = 1 ] && [ "$HEAD" = infile ]; then
    mv "$M/base.gguf" "$M/$MODEL_FILE"
    rm -f "$M/no-mtp"
  elif [ "$MTP" = 1 ] && [ "$HEAD" = graft ]; then
    get "$MTP_REPO" "$MTP_FILE" "$M/mtp-sidecar.gguf" "$MTP_REV" "$MTP_SHA256"
    if [ ! -d "$SRC/gguf-py" ]; then   # --bin-url: fetch just the pinned fork's gguf-py (it knows the PTQ1_0 type)
      git init -q "$PREFIX/gguf-src" && git -C "$PREFIX/gguf-src" fetch -q --depth 1 "$FORK_URL" "$FORK_SHA" \
        && git -C "$PREFIX/gguf-src" checkout -q FETCH_HEAD || die "could not fetch gguf-py (needs git)"
      SRC=$PREFIX/gguf-src
    fi
    say "Attaching the multi-token-prediction (MTP) head to the model (for speculative decoding)"
    "$PY" -I "$HERE/scripts/graft_mtp.py" --gguf-py "$SRC/gguf-py" "$M/base.gguf" "$M/mtp-sidecar.gguf" "$M/model.gguf.part"
    mv "$M/model.gguf.part" "$M/model.gguf"
    rm -f "$M/base.gguf" "$M/mtp-sidecar.gguf" "$M/no-mtp"
    rm -rf "$PREFIX/gguf-src"
  else
    mv "$M/base.gguf" "$M/$MODEL_FILE"
    touch "$M/no-mtp"
  fi
fi

# Last, once the model is complete: record it as the one ./serve starts. A run that stopped earlier changed nothing here.
if [ "$SET_DEFAULT" = 1 ]; then echo "$MODEL" > "$PREFIX/models/default.part" && mv "$PREFIX/models/default.part" "$PREFIX/models/default"; fi
say "Done. $(du -sh "$M/$MODEL_FILE" | cut -f1) model ($MODEL) in $M"
echo "Start it:           $HERE/serve"
echo "Then chat:          open http://127.0.0.1:8080 in a browser   (API for code: http://127.0.0.1:8080/v1)"
