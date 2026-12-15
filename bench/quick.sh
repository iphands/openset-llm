#!/usr/bin/env bash
# bench/quick.sh: a 3-minute speed check of this engine on your machine, printed as a block you can paste into a
# "Measurement on my machine" issue. Not the benchmark behind the README (that is bench/box.sh + jobs.sh, hours per box).
#
#   ./bench/quick.sh              # default settings (what ./serve runs), 6 prompts x 128 tokens, greedy
#   ./bench/quick.sh --plain      # also measure plain decoding (./serve --no-spec)
#   ./bench/quick.sh --spec       # also measure ./serve --spec (speculation where ./serve turns it off by itself,
#                                 #   for example on a CPU without AVX-512)
#   ./bench/quick.sh --prompts 12 --tokens 256 --port 8191 --threads N
#   ./bench/quick.sh --model 9b   # measure another installed model (default: the one ./serve starts)
#   ./bench/quick.sh --ctx 16384  # with another context size (default: ./serve's own, 4096)
#   ./bench/quick.sh --thread-sweep 5,8,10,20   # one more row per thread count, default settings otherwise
#   ./bench/quick.sh --model qwen4-35b-a3b --model-file /path/to/...-00001-of-00002.gguf   # a copy you downloaded yourself
#   ./bench/quick.sh --spec-depth 1,2,3         # one ./serve --spec row per draft depth (instead of the one --spec row)
#   ./bench/quick.sh -- --load-mode none        # everything after -- goes to llama-server in every row (./serve -- ...)
#
# It starts its own server on a spare port, so stop a running ./serve first on an 8 GB machine (two do not fit).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PORT=8191; NP=6; NTOK=128; PLAIN=0; SPECARM=0; THREADS=; MODEL=; CTX=; SWEEP=; DEPTHS=; PASS=(); MODEL_FILE=${OPENSET_LLM_MODEL_FILE:-}
MODEL=${OPENSET_LLM_MODEL:-}
while [ $# -gt 0 ]; do case $1 in
  --prompts|--tokens|--port|--threads|--ctx)
    # checked here: a missing value tripped `set -u`, and 0 or a word failed later inside Python with a traceback
    case ${2:-} in ''|*[!0-9]*) echo "$1 takes a positive number (got: ${2:-nothing})" >&2; exit 2 ;; esac
    [ -n "${2//0/}" ] || { echo "$1 takes a positive number (got: $2)" >&2; exit 2; } ;;&
  --plain) PLAIN=1 ;; --spec) SPECARM=1 ;; --prompts) NP=$2; shift ;; --tokens) NTOK=$2; shift ;; --port) PORT=$2; shift ;;
  --threads) THREADS=$2; shift ;; --ctx) CTX=$2; shift ;;
  --model) [ -n "${2:-}" ] || { echo "--model takes a model id (27b, 27b-2.5, 9b, 4b, 2b or qwen4-35b-a3b)" >&2; exit 2; }; MODEL=$2; shift ;;
  --model-file) [ -n "${2:-}" ] || { echo "--model-file takes the path of a model file" >&2; exit 2; }; MODEL_FILE=$2; shift ;;
  --thread-sweep)
    case ${2:-} in ''|*[!0-9,]*|,*|*,|*,,*) echo "--thread-sweep takes thread counts separated by commas, such as 5,8,10 (got: ${2:-nothing})" >&2; exit 2 ;; esac
    for n in ${2//,/ }; do [ -n "${n//0/}" ] || { echo "--thread-sweep takes positive thread counts (got: $2)" >&2; exit 2; }; done
    SWEEP=${2//,/ }; shift ;;
  --spec-depth)
    case ${2:-} in ''|*[!0-9,]*|,*|*,|*,,*) echo "--spec-depth takes draft depths separated by commas, such as 1,2,3 (got: ${2:-nothing})" >&2; exit 2 ;; esac
    for n in ${2//,/ }; do [ -n "${n//0/}" ] || { echo "--spec-depth takes positive draft depths (got: $2)" >&2; exit 2; }; done
    DEPTHS=${2//,/ }; shift ;;
  --) shift
    [ $# -gt 0 ] || { echo "-- takes the llama-server flags to add to every row, such as -- --load-mode none" >&2; exit 2; }
    PASS=("$@"); break ;;
  -h|--help) sed -n 2,17p "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
  *) echo "unknown option: $1" >&2; exit 2 ;; esac; shift; done
command -v python3 >/dev/null || { echo "python3 is needed" >&2; exit 1; }
PREFIX=${OPENSET_LLM_HOME:-$HOME/.openset-llm}
# the qwen4-35b-a3b model has its own engine (install.sh); a 36 GB model can also take longer than 5 minutes to load
ENGINE_BIN=$PREFIX/bin; LOAD_S=300
[ "$MODEL" = qwen4-35b-a3b ] && { ENGINE_BIN=$PREFIX/bin-mainline; LOAD_S=1800; }
[ -x "$ENGINE_BIN/llama-server" ] || { echo "not installed: run ./install.sh (or ./start) first" >&2; exit 1; }
if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then echo "port $PORT is in use; pass --port" >&2; exit 1; fi
LOG=$(mktemp); ROWS=$(mktemp); PID=
stop() {
  if [ -n "$PID" ]; then
    kill "$PID" 2>/dev/null || true
    wait "$PID" 2>/dev/null || true
  fi
  PID=
}
trap 'stop; rm -f "$LOG" "$ROWS"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

arm() {   # arm <label> <serve args...>: one server, NP prompts, one result line on stdout
  local label=$1$TAIL; shift
  bash "$HERE/serve" --port "$PORT" --no-webui ${THREADS:+--threads "$THREADS"} ${MODEL:+--model "$MODEL"} ${MODEL_FILE:+--model-file "$MODEL_FILE"} ${CTX:+--ctx "$CTX"} "$@" \
       ${PASS[@]+-- "${PASS[@]}"} >"$LOG" 2>&1 &
  PID=$!
  local ready=0
  for _ in $(seq 1 "$LOAD_S"); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ready=1; break; }
    kill -0 "$PID" 2>/dev/null || { echo "the server stopped while loading:" >&2; tail -5 "$LOG" >&2; exit 1; }
    sleep 1
  done
  if [ "$ready" = 0 ]; then
    echo "the server did not answer on port $PORT within $LOAD_S s:" >&2; tail -5 "$LOG" >&2; exit 1
  fi
  LABEL=$label MODE=$(grep -m1 '^serving on' "$LOG" | sed 's/.*(\(.*\))/\1/') \
  python3 - "$HERE/bench/prompts24.jsonl" "$PORT" "$NP" "$NTOK" <<'PY'
import json, os, statistics as st, sys, urllib.request
path, port, n, ntok = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
P = [json.loads(l) for l in open(path)]
P = P[:: max(1, len(P) // n)][:n]
dec, pp, dn, da = [], [], 0, 0
for p in P:
    body = {"messages": p["messages"], "max_tokens": ntok, "temperature": 0, "cache_prompt": False}
    rq = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = json.load(urllib.request.urlopen(rq, timeout=1800))["timings"]
    dec.append(t["predicted_per_second"]); pp.append(t["prompt_per_second"])
    dn += t.get("draft_n") or 0; da += t.get("draft_n_accepted") or 0
    print(".", end="", file=sys.stderr, flush=True)
print(file=sys.stderr)
acc = f", {100 * da / dn:.0f} % of drafts accepted" if dn else ""
print(f"| {os.environ['LABEL']} | {st.median(dec):.2f} [{min(dec):.2f}–{max(dec):.2f}] | {st.median(pp):.1f} | {os.environ['MODE']}{acc} |")
PY
  stop
}

cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //')
flags=" $(grep -m1 '^flags' /proc/cpuinfo | cut -d: -f2) "
simd=; for f in avx f16c fma avx2 avx_vnni avx512f avx512bw avx512_vnni avx512vbmi; do case "$flags" in *" $f "*) simd="$simd $f" ;; esac; done
cores=$(lscpu 2>/dev/null | awk -F: '/^Core\(s\) per socket/ {c=$2} /^Socket\(s\)/ {s=$2} END {if (c && s) print c * s}')
ram=$(awk '/^MemTotal:/ {printf "%.1f", $2 / 1048576}' /proc/meminfo)
# what the machine was set to and doing when the run started: all three move a CPU-bound number
state="load average $(cut -d' ' -f1-3 /proc/loadavg 2>/dev/null || echo unknown)"
gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || true)
thp=$(sed -n 's/.*\[\(.*\)\].*/\1/p' /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null || true)
state="$state, governor ${gov:-unknown}, transparent huge pages ${thp:-unknown}"
commit=$(git -C "$HERE" rev-parse --short HEAD 2>/dev/null || echo "${OPENSET_LLM_COMMIT:-no git checkout}")   # an image has no checkout: it names its commit
echo "measuring: $NP prompts x $NTOK tokens per row (a few minutes)..." >&2
# Keep arms in this shell: command substitution disables errexit and hides PID
# from the EXIT trap, so a failed request could otherwise print a success report.
SERVE="./serve${MODEL:+ --model $MODEL}${CTX:+ --ctx $CTX}"
TAIL=; [ ${#PASS[@]} -eq 0 ] || TAIL=" -- ${PASS[*]}"   # shown at the end of every row's setting
arm "$SERVE" > "$ROWS"
if [ "$PLAIN" = 1 ]; then
  arm "$SERVE --no-spec" --no-spec >> "$ROWS"
fi
if [ -n "$DEPTHS" ]; then
  for n in $DEPTHS; do
    arm "$SERVE --spec --spec-depth $n" --spec --spec-depth "$n" >> "$ROWS"
  done
elif [ "$SPECARM" = 1 ]; then
  arm "$SERVE --spec" --spec >> "$ROWS"
fi
for n in $SWEEP; do   # the last --threads on serve's command line wins
  arm "$SERVE --threads $n" --threads "$n" >> "$ROWS"
done
rows=$(cat "$ROWS")
cat <<OUT

**openset-llm quick check** (\`bench/quick.sh\`, commit $commit, $(date -u +%Y-%m-%d))

- CPU: $cpu, ${cores:-?} cores / $(nproc) threads${THREADS:+ (run with --threads $THREADS)}
- SIMD:${simd:- none of avx / avx2 / avx512}
- RAM: $ram GiB, $(uname -sr)
- At the start: $state

| setting | decode tok/s, median [min–max] | prompt tok/s, median | server mode |
|---|---|---|---|
$rows

$NP prompts x $NTOK tokens, greedy, one run. Speed depends on the text and on what else the machine is doing.
OUT
