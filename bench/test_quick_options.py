import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import unittest


class QuickOptionValuesTest(unittest.TestCase):
    """--prompts, --tokens, --port and --threads take a positive number. A missing value, 0 or a word must be refused
    before anything starts (they used to end in "unbound variable" or a ZeroDivisionError traceback from Python)."""

    def run_quick(self, *args):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for d in ("bench", "commands", "home/bin"):
                (root / d).mkdir(parents=True)
            shutil.copy(Path(__file__).with_name("quick.sh"), root / "bench/quick.sh")
            for name, text in (("home/bin/llama-server", "exit 0\n"), ("commands/curl", "exit 7\n"),
                               ("serve", 'echo "$*" > "$TEST_ROOT/started"\nexit 1\n')):
                (root / name).write_text("#!/bin/bash\n" + text)
                (root / name).chmod(0o755)
            env = dict(os.environ, TEST_ROOT=str(root), TMPDIR=str(root), OPENSET_LLM_HOME=str(root / "home"),
                       PATH=str(root / "commands") + os.pathsep + os.environ["PATH"])
            result = subprocess.run(["bash", str(root / "bench/quick.sh"), *args], env=env, capture_output=True,
                                    text=True, timeout=10)
            self.served = (root / "started").read_text() if (root / "started").exists() else ""
            return result, (root / "started").exists()

    def test_bad_values_are_refused_before_a_server_starts(self):
        for option in ("--prompts", "--tokens", "--port", "--threads"):
            for value in ([], ["0"], ["000"], ["six"], ["-1"], ["2.5"]):
                with self.subTest(option=option, value=value):
                    result, started = self.run_quick(option, *value)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn(f"{option} takes a positive number", result.stderr)
                    self.assertNotIn("unbound variable", result.stderr)
                    self.assertFalse(started)

    def test_model_and_context_are_passed_to_the_server_and_checked_first(self):
        for bad in (["--ctx"], ["--ctx", "0"], ["--ctx", "8k"]):
            result, started = self.run_quick(*bad)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("--ctx takes a positive number", result.stderr)
            self.assertFalse(started)
        result, started = self.run_quick("--model")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("--model takes a model id", result.stderr)
        self.assertFalse(started)
        result, started = self.run_quick("--model", "9b", "--ctx", "16384")
        self.assertTrue(started, result.stderr)
        self.assertIn("--model 9b --ctx 16384", self.served)

    def test_good_values_reach_the_server_start(self):
        result, started = self.run_quick("--prompts", "3", "--tokens", "064", "--port", "8192", "--threads", "4")
        self.assertNotIn("takes a positive number", result.stderr)
        self.assertTrue(started, result.stderr)


FAKE_SERVE = r"""#!/bin/bash
# a stand-in for ./serve: it records its arguments (one line per start) and answers what quick.sh asks
printf '%s\n' "$*" >> "$TEST_ROOT/starts"
exec python3 - "$@" <<'PY'
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
port = int(sys.argv[sys.argv.index("--port") + 1])
class Handler(BaseHTTPRequestHandler):
    def reply(self, body):
        data = json.dumps(body).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(data))); self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        self.reply({"status": "ok"})
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.reply({"timings": {"predicted_per_second": 10.0, "prompt_per_second": 50.0}})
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


class QuickRowsTest(unittest.TestCase):
    """--spec-depth and the flags after -- reach ./serve in the rows they belong to, and the report names them. The
    stand-in server answers /health and one completion, so every row of a run is started, not only the first."""

    def run_quick(self, *args):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for d in ("bench", "commands", "home/bin"):
                (root / d).mkdir(parents=True)
            for name in ("quick.sh", "prompts24.jsonl"):
                shutil.copy(Path(__file__).with_name(name), root / "bench" / name)
            for name, text in (("home/bin/llama-server", "#!/bin/bash\nexit 0\n"), ("commands/curl", FAKE_CURL),
                               ("serve", FAKE_SERVE)):
                (root / name).write_text(text)
                (root / name).chmod(0o755)
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            env = dict(os.environ, TEST_ROOT=str(root), TMPDIR=str(root), OPENSET_LLM_HOME=str(root / "home"),
                       PATH=str(root / "commands") + os.pathsep + os.environ["PATH"])
            for name in ("OPENSET_LLM_MODEL", "OPENSET_LLM_MODEL_FILE"):
                env.pop(name, None)
            result = subprocess.run(["bash", str(root / "bench/quick.sh"), "--port", str(port), "--prompts", "1",
                                     "--tokens", "8", *args], env=env, capture_output=True, text=True, timeout=120)
            starts = (root / "starts").read_text().splitlines() if (root / "starts").exists() else []
            return result, starts

    def test_one_spec_row_per_depth_and_the_extra_flags_in_every_row(self):
        result, starts = self.run_quick("--spec-depth", "1,3", "--", "--no-mmap", "--mlock")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(starts), 3, starts)                       # the default row, then one per depth
        for line in starts:
            self.assertTrue(line.endswith(" -- --no-mmap --mlock"), line)
        self.assertNotIn("--spec", starts[0])
        self.assertIn(" --spec --spec-depth 1 -- ", starts[1])
        self.assertIn(" --spec --spec-depth 3 -- ", starts[2])
        self.assertIn("| ./serve -- --no-mmap --mlock | 10.00 [10.00–10.00] | 50.0 | a stand-in |", result.stdout)
        self.assertIn("| ./serve --spec --spec-depth 3 -- --no-mmap --mlock |", result.stdout)
        self.assertRegex(result.stdout, r"- At the start: load average \S+ \S+ \S+, governor \S+, transparent huge pages \S+")

    def test_spec_alone_is_one_row_at_serves_own_depth_and_nothing_is_added_without_the_separator(self):
        result, starts = self.run_quick("--spec")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(starts), 2, starts)
        self.assertTrue(starts[1].endswith(" --spec"), starts[1])
        self.assertNotIn(" -- ", " ".join(starts))
        self.assertIn("| ./serve --spec | 10.00", result.stdout)

    def test_bad_depths_and_an_empty_flag_list_are_refused_before_a_server_starts(self):
        for value in ([], ["0"], ["two"], ["1,,2"], [",1"], ["1,"], ["1,0"]):
            with self.subTest(value=value):
                result, starts = self.run_quick("--spec-depth", *value)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("--spec-depth takes", result.stderr)
                self.assertEqual(starts, [])
        result, starts = self.run_quick("--plain", "--")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("-- takes the llama-server flags", result.stderr)
        self.assertEqual(starts, [])


if __name__ == "__main__":
    unittest.main()
