# A profiling image: the published Qwen4 image plus a sampling profiler and bench/profile.sh. Nothing is compiled.
# For finding out where a token's time goes on a machine where perf needs root (FORK_GOALS.md, G1.5).
#
#   docker build -f myscripts/Dockerfile.profile --build-arg BASE=iphands/openset-llm:qwen4-<commit> \
#          -t openset-llm-profile bench
#   docker run --rm -v /path/to/the/two/files:/models:ro -v "$PWD/out:/out" openset-llm-profile --out /out
#
# The context is bench/ (it needs profile.sh only). Arguments after the image name go to bench/profile.sh.
ARG BASE=iphands/openset-llm:qwen4
FROM ${BASE}
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      google-perftools libgoogle-perftools4t64 binutils && rm -rf /var/lib/apt/lists/*
COPY profile.sh /opt/openset-llm/app/bench/profile.sh
ENTRYPOINT ["/opt/openset-llm/app/bench/profile.sh"]
