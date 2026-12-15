# The Qwen4-35B-A3B image: mainline llama.cpp (the commit install.sh pins) plus this repository's launcher.
# Built by myscripts/build with the repository root as its context, published by myscripts/publish as
# iphands/openset-llm:qwen4-<commit> and :qwen4. docs/qwen4.md says what is and is not in it.
#
# The engine is compiled HERE, in the build stage, never on the host: a portable build with every x86-64 kernel
# variant, of which the best one for the CPU is picked when the server starts. So an image built on any machine runs
# on a CPU with AVX and F16C but no AVX2 (Ivy Bridge: the "ivybridge" variant) as well as on a new one.
#
# The model is not in the image. Mount the folder that holds the two files read-only at /models:
#   Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf  and  ...-00002-of-00002.gguf
FROM ubuntu:24.04 AS build
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      build-essential cmake ninja-build git ca-certificates curl python3 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
# only what the engine is built from, so that a change to serve or the docs does not rebuild it
COPY install.sh ./
COPY mainline/ mainline/
RUN OPENSET_LLM_HOME=/opt/openset-llm ./install.sh --model qwen4-35b-a3b --engine-only --portable \
 || { echo "---- build.log (tail)"; tail -60 /opt/openset-llm/build.log 2>/dev/null; exit 1; }
# the variant this image exists for must be there
RUN ls /opt/openset-llm/bin-mainline/ && test -f /opt/openset-llm/bin-mainline/libggml-cpu-ivybridge.so

FROM ubuntu:24.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      ca-certificates curl libgomp1 python3 && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/openset-llm/bin-mainline /opt/openset-llm/bin-mainline
COPY install.sh serve /opt/openset-llm/app/
COPY scripts/smoke-test.sh /opt/openset-llm/app/scripts/
COPY bench/quick.sh bench/prompts24.jsonl /opt/openset-llm/app/bench/
# the token list of the draft head (mainline/patches/0003: GGML_IVB_DRAFT_IDS), the ternary engine's X1 list: the same
# token ids in Qwen4's vocabulary
COPY data/x1-draft-ids.txt /opt/openset-llm/app/data/
ARG FORK_REF=unknown
LABEL org.opencontainers.image.source="https://github.com/iphands/openset-llm" \
      org.opencontainers.image.revision="$FORK_REF" \
      org.opencontainers.image.description="Qwen4-35B-A3B (4-bit GGUF) on mainline llama.cpp, every x86-64 CPU variant"
ENV OPENSET_LLM_COMMIT="$FORK_REF" \
    OPENSET_LLM_HOME=/opt/openset-llm \
    OPENSET_LLM_MODEL=qwen4-35b-a3b \
    OPENSET_LLM_MODEL_FILE=/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
EXPOSE 8080
# loading 36 GB from a cold disk takes minutes: the start period is generous on purpose
HEALTHCHECK --interval=30s --timeout=5s --retries=5 --start-period=1800s \
  CMD curl -fsS http://127.0.0.1:8080/health >/dev/null || exit 1
# the server has no authentication: publish the port on an address you choose, not on 0.0.0.0 of the host
ENTRYPOINT ["/opt/openset-llm/app/serve", "--host", "0.0.0.0", "--port", "8080"]
