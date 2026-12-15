#!/usr/bin/env bash
# bench/ab.sh: a quick A/B of two settings of the same image, in a few minutes. Each arm is a fresh server in its own
# container with one setting changed; arms run A B B A (ROUNDS=2), so drift on the machine cannot favour either side;
# the same prompts in every arm, so the comparison is paired per prompt. The prompts are the benchmark's shortest, so
# that reading them takes seconds: this measures decoding.
#
#   bench/ab.sh IMAGE "ENV_A" "ENV_B" [serve args...]
#   bench/ab.sh docker.io/iphands/openset-llm:qwen4-<tag> "-e GGML_IVB=q8_0" "-e GGML_IVB=1" --spec --spec-depth 3
#
# Knobs (env): ROUNDS 2 (each round is A B or B A), PROMPTS 4, TOKENS 96, MODELS the folder with the model files
# (default /main/scratch/ai/llm/models/gguf), PODMAN podman. ENV_A / ENV_B are podman options, usually -e NAME=VALUE.
# ARGS_A / ARGS_B: serve arguments for one arm only, after the shared ones (ARGS_B="--spec-depth 4": the last wins).
# PICK=stride: the prompts quick.sh takes (spread over the set, long ones among them: slow to read) instead of the
# shortest. SAMPLING=server: the server's own sampling settings (no temperature in the request, seed 42) instead of
# greedy decoding.
#
# Prints one line per arm (median decode tok/s, drafts accepted, tok/s per prompt), then the medians of A and B over
# all their arms and the median over prompts of B / A. Each arm costs a server start (seconds, with the model in the
# page cache) and PROMPTS x TOKENS decoded tokens: about 40 s at 10 tok/s with the defaults.
set -euo pipefail
[ $# -ge 3 ] || { sed -n 2,16p "$0" | sed 's/^# \{0,1\}//'; exit 2; }
IMG=$1 A=$2 B=$3; shift 3
ROUNDS=${ROUNDS:-2} PROMPTS=${PROMPTS:-4} TOKENS=${TOKENS:-96} PICK=${PICK:-shortest} SAMPLING=${SAMPLING:-greedy}
MODELS=${MODELS:-/main/scratch/ai/llm/models/gguf}
read -r -a PODMAN <<<"${PODMAN:-podman}"
OUT=$(mktemp -d)
trap 'rm -rf "$OUT"' EXIT

# inside the container: start serve, wait for it, run the prompts, print one JSON line
# shellcheck disable=SC2016  # expanded inside the container
INNER='app=/opt/openset-llm/app
"$app/serve" --port 8299 --no-webui "$@" >/tmp/serve.log 2>&1 &
pid=$!
for i in $(seq 1 900); do
  curl -sf http://127.0.0.1:8299/health >/dev/null 2>&1 && break
  kill -0 $pid 2>/dev/null || break
  sleep 1
done
curl -sf http://127.0.0.1:8299/health >/dev/null || { tail -5 /tmp/serve.log >&2; exit 1; }
python3 - "$app/bench/prompts24.jsonl" "$PROMPTS" "$TOKENS" "$PICK" "$SAMPLING" <<PY
import json, sys, urllib.request
path, n, ntok, pick, sampling = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
P = [json.loads(l) for l in open(path)]
if pick == "stride":
    P = P[:: max(1, len(P) // n)][:n]
else:   # the shortest: reading a long prompt takes longer than decoding 96 tokens on a CPU, and decoding is measured
    P = sorted(P, key=lambda p: sum(len(m["content"]) for m in p["messages"]))[:n]
tps, dn, da = [], 0, 0
for p in P:
    body = {"messages": p["messages"], "max_tokens": ntok, "cache_prompt": False}
    body.update({"seed": 42} if sampling == "server" else {"temperature": 0})
    rq = urllib.request.Request("http://127.0.0.1:8299/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = json.load(urllib.request.urlopen(rq, timeout=1800))["timings"]
    tps.append(t["predicted_per_second"]); dn += t.get("draft_n") or 0; da += t.get("draft_n_accepted") or 0
print(json.dumps({"tps": tps, "acc": (da / dn if dn else None)}))
PY'

arm() {   # arm <label> <env options> [serve args...]: one fresh server, one JSON line appended to $OUT/<label>
  local label=$1 envs=$2
  shift 2
  # shellcheck disable=SC2086  # the env options are words
  "${PODMAN[@]}" run --rm --name "ab-$label-$$" $envs -e PROMPTS="$PROMPTS" -e TOKENS="$TOKENS" -e PICK="$PICK" -e SAMPLING="$SAMPLING" \
    -v "$MODELS:/models:ro" --entrypoint /bin/sh "$IMG" -c "$INNER" sh "$@" >>"$OUT/$label"
  python3 - "$OUT/$label" "$label" "$envs" <<'PY'
import json, statistics as st, sys
r = json.loads(open(sys.argv[1]).read().splitlines()[-1])
acc = f", {100 * r['acc']:.0f} % accepted" if r["acc"] is not None else ""
print(f"{sys.argv[2]} ({sys.argv[3] or 'no env'}): {st.median(r['tps']):.2f} tok/s{acc}  [" + " ".join(f"{x:.2f}" for x in r["tps"]) + "]")
PY
}

echo "== $(date -Is) A: ${A:-no env} ${ARGS_A:-}  B: ${B:-no env} ${ARGS_B:-}  serve $*  ($ROUNDS rounds, $PROMPTS $PICK prompts x $TOKENS tokens, $SAMPLING sampling)"
for r in $(seq 1 "$ROUNDS"); do
  # shellcheck disable=SC2086  # ARGS_A / ARGS_B are words
  if [ $((r % 2)) = 1 ]; then arm A "$A" "$@" ${ARGS_A:-}; arm B "$B" "$@" ${ARGS_B:-}
  else arm B "$B" "$@" ${ARGS_B:-}; arm A "$A" "$@" ${ARGS_A:-}; fi
done
python3 - "$OUT/A" "$OUT/B" <<'PY'
import json, statistics as st, sys
runs = [[json.loads(l) for l in open(f)] for f in sys.argv[1:3]]
med = [st.median(st.median(x["tps"]) for x in r) for r in runs]
# per prompt: the mean of its tok/s over the arms of each side, then B / A
n = len(runs[0][0]["tps"])
per = [st.mean(x["tps"][i] for x in runs[1]) / st.mean(x["tps"][i] for x in runs[0]) for i in range(n)]
print(f"== A {med[0]:.2f} tok/s, B {med[1]:.2f} tok/s (median of the arms' medians); "
      f"B / A per prompt: median {st.median(per):.3f}, " + " ".join(f"{x:.3f}" for x in per))
PY
