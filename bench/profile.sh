#!/usr/bin/env bash
# bench/profile.sh: where the time of decoding goes, by function, without root and without perf.
#
#   ./bench/profile.sh                       # decoding: the 4 shortest prompts x 96 tokens, the 40 hottest functions
#   ./bench/profile.sh --phase prefill       # reading prompts: the 4 longest prompts, one token each
#   ./bench/profile.sh --prompts 6 --tokens 128 --top 60 --out /out
#   ./bench/profile.sh -- --spec --threads 8 # everything after -- goes to ./serve (which has its own -- for llama-server)
#
# It samples the server from inside the process with the gperftools CPU profiler (LD_PRELOAD, a timer signal), so it
# needs nothing from the kernel: it works where kernel.perf_event_paranoid keeps perf away, and in a rootless container.
# Sampling is switched on after the model has loaded and one request has warmed it up, and off before the server
# stops, so loading is not in the numbers. The two phases run different code: llama.cpp's batched matmuls (llamafile,
# the tiled K-quant path) only take a matmul with several token columns, and a decoded token has one. So each run
# profiles one phase, and the report says how much of the sampled time the other phase still took. Needs libprofiler and pprof (Debian and Ubuntu: google-perftools,
# libgoogle-perftools4t64, binutils); myscripts/Dockerfile.profile adds them to the image.
#
# Shares are of CPU time over all threads. Threads that wait for work spin inside the OpenMP runtime (libgomp), and
# that is counted too: a large share there means the threads were not all busy. System libraries carry no symbol
# table, so a name from libgomp, libc or libm is the nearest exported symbol, not the function that ran
# (omp_get_num_procs for the wait loop, for one): read those rows as "inside that library".
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PORT=8192; NP=4; NTOK=96; TOP=40; OUT=; HZ=250; PHASE=decode; SERVE_ARGS=()
while [ $# -gt 0 ]; do case $1 in
  --prompts|--tokens|--port|--top|--hz)
    case ${2:-} in ''|*[!0-9]*) echo "$1 takes a positive number (got: ${2:-nothing})" >&2; exit 2 ;; esac
    [ -n "${2//0/}" ] || { echo "$1 takes a positive number (got: $2)" >&2; exit 2; } ;;&
  --prompts) NP=$2; shift ;; --tokens) NTOK=$2; shift ;; --port) PORT=$2; shift ;; --top) TOP=$2; shift ;; --hz) HZ=$2; shift ;;
  --out) [ -n "${2:-}" ] || { echo "--out takes a folder" >&2; exit 2; }; OUT=$2; shift ;;
  --phase) case ${2:-} in decode|prefill) PHASE=$2; shift ;; *) echo "--phase takes decode or prefill (got: ${2:-nothing})" >&2; exit 2 ;; esac ;;
  --) shift; SERVE_ARGS=("$@"); break ;;
  -h|--help) sed -n 2,21p "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
  *) echo "unknown option: $1 (flags for ./serve go after --)" >&2; exit 2 ;; esac; shift; done
LIB=${LIBPROFILER:-}
for f in /usr/lib/*/libprofiler.so.0 /usr/lib64/libprofiler.so.0 /usr/lib/libprofiler.so.0; do
  [ -n "$LIB" ] || { [ -f "$f" ] && LIB=$f; } || true
done
[ -n "$LIB" ] && [ -f "$LIB" ] || { echo "libprofiler.so.0 not found (install libgoogle-perftools4t64, or set LIBPROFILER)" >&2; exit 1; }
PPROF=$(command -v google-pprof || command -v pprof || true)
[ -n "$PPROF" ] || { echo "pprof not found (install google-perftools)" >&2; exit 1; }
PREFIX=${OPENSET_LLM_HOME:-$HOME/.openset-llm}
BIN=$PREFIX/bin; LOAD_S=300
[ "${OPENSET_LLM_MODEL:-}" = qwen4-35b-a3b ] && { BIN=$PREFIX/bin-mainline; LOAD_S=1800; }
[ -x "$BIN/llama-server" ] || { echo "not installed: $BIN/llama-server" >&2; exit 1; }
if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then echo "port $PORT is in use; pass --port" >&2; exit 1; fi
[ -n "$OUT" ] || OUT=$(mktemp -d)
mkdir -p "$OUT"; rm -f "$OUT"/cpu.prof*
PID=
stop() { [ -z "$PID" ] || { kill "$PID" 2>/dev/null || true; wait "$PID" 2>/dev/null || true; }; PID=; }
trap stop EXIT; trap 'exit 130' INT; trap 'exit 143' TERM

# serve ends in `exec llama-server`, so $! is the server. SIGUSR2 (12) starts the profiler, the next one stops it and
# writes $OUT/cpu.prof.0. The variables are set for this one command: nothing else here is sampled.
LD_PRELOAD=$LIB CPUPROFILE=$OUT/cpu.prof CPUPROFILESIGNAL=12 CPUPROFILE_FREQUENCY=$HZ \
  bash "$HERE/serve" --port "$PORT" --no-webui ${SERVE_ARGS[@]+"${SERVE_ARGS[@]}"} >"$OUT/server.log" 2>&1 &
PID=$!
ready=0
for _ in $(seq 1 "$LOAD_S"); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ready=1; break; }
  kill -0 "$PID" 2>/dev/null || { echo "the server stopped while loading:" >&2; tail -5 "$OUT/server.log" >&2; exit 1; }
  sleep 1
done
[ "$ready" = 1 ] || { echo "the server did not answer on port $PORT within $LOAD_S s" >&2; exit 1; }

run() {   # run <prompts> <tokens> <phase>: greedy completions; prints the speeds and how the time split between phases
  python3 - "$HERE/bench/prompts24.jsonl" "$PORT" "$1" "$2" "$3" <<'PY'
import json, statistics as st, sys, urllib.request
path, port, n, ntok, phase = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
P = [json.loads(l) for l in open(path)]
size = lambda p: sum(len(m["content"]) for m in p["messages"])
# decode: the shortest prompts, so reading them is a small part of the time; prefill: the longest, one token each
P = sorted(P, key=size, reverse=(phase == "prefill"))[:n]
if phase == "prefill":
    ntok = 1
dec, pp, ptok, dtok, pms, dms = [], [], 0, 0, 0.0, 0.0
for p in P:
    body = {"messages": p["messages"], "max_tokens": ntok, "temperature": 0, "cache_prompt": False}
    rq = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = json.load(urllib.request.urlopen(rq, timeout=1800))["timings"]
    dec.append(t["predicted_per_second"]); pp.append(t["prompt_per_second"])
    ptok += t["prompt_n"]; dtok += t["predicted_n"]; pms += t["prompt_ms"]; dms += t["predicted_ms"]
share = 100 * (pms if phase == "decode" else dms) / max(pms + dms, 1e-9)
other = "reading the prompts" if phase == "decode" else "decoding"
print(f"{st.median(dec):.2f} decode tok/s, {st.median(pp):.1f} prompt tok/s (medians); {ptok} prompt tokens read, "
      f"{dtok} decoded; {share:.0f} % of the time was {other}")
PY
}
run 1 16 decode >/dev/null                  # warm-up: the first request pages weights in
kill -USR2 "$PID"; sleep 0.2
speed=$(run "$NP" "$NTOK" "$PHASE")
kill -USR2 "$PID"
for _ in $(seq 1 50); do [ -s "$OUT/cpu.prof.0" ] && break; sleep 0.2; done
[ -s "$OUT/cpu.prof.0" ] || { echo "no profile was written to $OUT/cpu.prof.0 (see $OUT/server.log)" >&2; exit 1; }
sleep 0.5; mode=$(grep -m1 '^serving on' "$OUT/server.log" | sed 's/.*(\(.*\))/\1/')
# pprof reads the program and its libraries by the paths the profile recorded: run it before they go away
"$PPROF" --text "$BIN/llama-server" "$OUT/cpu.prof.0" >"$OUT/functions.txt" 2>"$OUT/pprof.log" \
  || { echo "pprof failed:" >&2; tail -5 "$OUT/pprof.log" >&2; exit 1; }
stop
cat <<OUT_

**openset-llm $PHASE profile** (\`bench/profile.sh --phase $PHASE\`, $(date -u +%Y-%m-%d), $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //'))

- $mode
- $([ "$PHASE" = decode ] && echo "the $NP shortest prompts x $NTOK tokens" || echo "the $NP longest prompts x 1 token"), greedy, with the profiler on: $speed
- $(head -1 "$OUT/functions.txt"), $HZ samples per CPU-second. Columns: samples, share, running total, then the same with callees

\`\`\`
$(sed -n "2,$((TOP + 1))p" "$OUT/functions.txt")
\`\`\`

A name from libgomp, libc or libm is the nearest exported symbol: omp_get_num_procs is threads waiting for work.
Everything is in $OUT (cpu.prof.0, functions.txt, server.log).
OUT_
