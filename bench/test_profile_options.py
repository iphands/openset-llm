import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import unittest

FAKE_SERVE = r"""#!/bin/bash
# a stand-in for ./serve: records its arguments and the profiler's variables, answers /health and completions, and
# on the second SIGUSR2 writes the profile the way the real profiler does
printf '%s\n' "$*" > "$TEST_ROOT/started"
printf '%s\n' "${CPUPROFILE:-} ${CPUPROFILESIGNAL:-} ${CPUPROFILE_FREQUENCY:-} ${LD_PRELOAD:-}" > "$TEST_ROOT/profiler"
exec python3 - "$@" <<'PY'
import json, os, signal, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
port = int(sys.argv[sys.argv.index("--port") + 1])
state = {"signals": 0, "requests": 0, "inside": 0}
def toggle(*_):
    state["signals"] += 1
    if state["signals"] == 1:
        state["inside"] = -state["requests"]          # requests before the first signal are not in the profile
    else:
        state["inside"] += state["requests"]
        open(os.environ["CPUPROFILE"] + ".0", "w").write(str(state["inside"]))
signal.signal(signal.SIGUSR2, toggle)
class Handler(BaseHTTPRequestHandler):
    def reply(self, body):
        data = json.dumps(body).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(data))); self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        self.reply({"status": "ok"})
    def do_POST(self):
        self.rfile_body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        state["requests"] += 1
        body = json.loads(self.rfile_body)
        state.setdefault("max_tokens", []).append(body["max_tokens"])
        state.setdefault("sizes", []).append(sum(len(m["content"]) for m in body["messages"]))
        open(os.environ["TEST_ROOT"] + "/requests", "w").write(json.dumps({k: state[k] for k in ("max_tokens", "sizes")}))
        self.reply({"timings": {"predicted_per_second": 10.0, "prompt_per_second": 50.0, "predicted_n": 8,
                                "prompt_n": 20, "prompt_ms": 100.0, "predicted_ms": 300.0}})
    def log_message(self, *args):
        pass
print(f"serving on http://127.0.0.1:{port}/v1 (a stand-in)", file=sys.stderr, flush=True)
HTTPServer(("127.0.0.1", port), Handler).serve_forever()
PY
"""

FAKE_CURL = r"""#!/usr/bin/env python3
import sys, urllib.request
try:
    urllib.request.urlopen(next(a for a in sys.argv[1:] if a.startswith("http")), timeout=2)
except Exception:
    sys.exit(7)
"""

# prints the number of requests the stand-in counted while "sampling", as the profile's total
FAKE_PPROF = r"""#!/bin/bash
echo "Total: $(cat "$3") samples"
echo "       5 100.0% 100.0%        5 100.0% a_function"
echo "       0   0.0% 100.0%        5 100.0% its_caller"
"""


class ProfileScriptTest(unittest.TestCase):
    """bench/profile.sh starts ./serve with the profiler preloaded, samples the measured requests only (not loading,
    not the warm-up request), and prints pprof's table. Checked with stand-ins: no model, profiler or root needed."""

    def run_profile(self, *args, lib=True):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for d in ("bench", "commands", "home/bin", "out"):
                (root / d).mkdir(parents=True)
            for name in ("profile.sh", "prompts24.jsonl"):
                shutil.copy(Path(__file__).with_name(name), root / "bench" / name)
            for name, text in (("home/bin/llama-server", "#!/bin/bash\nexit 0\n"), ("commands/curl", FAKE_CURL),
                               ("commands/google-pprof", FAKE_PPROF), ("serve", FAKE_SERVE)):
                (root / name).write_text(text)
                (root / name).chmod(0o755)
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            env = dict(os.environ, TEST_ROOT=str(root), TMPDIR=str(root), OPENSET_LLM_HOME=str(root / "home"),
                       LIBPROFILER=str(root / "libprofiler.so.0"),
                       PATH=str(root / "commands") + os.pathsep + os.environ["PATH"])
            for name in ("OPENSET_LLM_MODEL", "OPENSET_LLM_MODEL_FILE"):
                env.pop(name, None)
            if lib:
                (root / "libprofiler.so.0").write_bytes(b"")   # the loader ignores a file it cannot preload
            result = subprocess.run(["bash", str(root / "bench/profile.sh"), "--port", str(port), "--out",
                                     str(root / "out"), *args], env=env, capture_output=True, text=True, timeout=120)
            read = lambda name: (root / name).read_text().strip() if (root / name).exists() else None
            self.requests = json.loads(read("requests") or "{}")
            return result, read("started"), read("profiler"), root

    def test_only_the_measured_requests_are_sampled_and_the_table_is_printed(self):
        result, started, profiler, root = self.run_profile("--prompts", "3", "--tokens", "8", "--top", "1", "--hz", "99",
                                                           "--", "--spec", "--threads", "5")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(started.endswith("--no-webui --spec --threads 5"), started)
        self.assertEqual(profiler, f"{root}/out/cpu.prof 12 99 {root}/libprofiler.so.0")
        self.assertIn("- a stand-in\n", result.stdout)
        self.assertIn("the 3 shortest prompts x 8 tokens, greedy, with the profiler on: 10.00 decode tok/s, 50.0 prompt "
                      "tok/s (medians); 60 prompt tokens read, 24 decoded; 25 % of the time was reading the prompts", result.stdout)
        self.assertIn("**openset-llm decode profile**", result.stdout)
        measured = self.requests["sizes"][1:]                                            # after the warm-up
        self.assertEqual(self.requests["max_tokens"], [16, 8, 8, 8])
        self.assertEqual(measured, sorted(measured))
        self.assertLessEqual(max(measured), 600)                                         # the short ones
        self.assertIn("- Total: 3 samples, 99 samples per CPU-second", result.stdout)   # 3 requests, not the warm-up
        self.assertIn("a_function", result.stdout)
        self.assertNotIn("its_caller", result.stdout)                                    # --top 1

    def test_the_prefill_phase_reads_the_longest_prompts_for_one_token_each(self):
        result, _, _, _ = self.run_profile("--phase", "prefill", "--prompts", "2")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("**openset-llm prefill profile**", result.stdout)
        self.assertIn("the 2 longest prompts x 1 token", result.stdout)
        self.assertIn("75 % of the time was decoding", result.stdout)
        self.assertEqual(self.requests["max_tokens"], [16, 1, 1])
        self.assertGreater(min(self.requests["sizes"][1:]), 2000)

    def test_bad_values_and_a_missing_profiler_are_refused_before_a_server_starts(self):
        for option in ("--prompts", "--tokens", "--port", "--top", "--hz"):
            for value in ([], ["0"], ["six"]):
                with self.subTest(option=option, value=value):
                    result, started, _, _ = self.run_profile(option, *value)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn(f"{option} takes a positive number", result.stderr)
                    self.assertIsNone(started)
        result, started, _, _ = self.run_profile("--phase", "both")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("--phase takes decode or prefill", result.stderr)
        self.assertIsNone(started)
        result, started, _, _ = self.run_profile(lib=False)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("libprofiler.so.0 not found", result.stderr)
        self.assertIsNone(started)


if __name__ == "__main__":
    unittest.main()
