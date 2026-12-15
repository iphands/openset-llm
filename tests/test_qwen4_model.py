import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
MODEL = "qwen4-35b-a3b"
REPO = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL/"
# file name -> sha256: what install.sh must ask for, written out a second time on purpose
PINNED = {
    "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf": "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6",
    "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf": "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
}
MAINLINE_SHA = "1579b02545274244eb159d204218d8dfab37baf0"
GGUF_STUB = b"GGUF\x03\x00\x00\x00fixture"
BASE = "fpu sse sse2 ssse3 sse4_1 sse4_2 popcnt avx"
CPUS = {
    "ivybridge": BASE + " f16c",                      # the CPU this model was added for: Xeon E5-2690 v2
    "sandybridge": BASE,
    "zen3": BASE + " fma f16c avx2 bmi2",
    "icelake": BASE + " fma f16c avx2 bmi2 avx512f avx512bw avx512vl avx512vbmi avx512_vnni",
    "nehalem": "fpu sse sse2 ssse3 sse4_1 sse4_2 popcnt",
}


def command(path, content):
    path.write_text(content)
    path.chmod(0o755)


def cpuinfo(cores, threads_per_core):
    """One socket, as /proc/cpuinfo lists it: every logical CPU names its core."""
    blocks = []
    for n in range(cores * threads_per_core):
        blocks.append(f"processor\t: {n}\nphysical id\t: 0\ncore id\t\t: {n % cores}\nflags\t\t: fpu avx f16c\n")
    return "\n".join(blocks)


class InstallQwen4(unittest.TestCase):
    """./install.sh --model qwen4-35b-a3b: a model the pinned PrismML fork cannot load. It gets a second engine
    (mainline llama.cpp at a pinned commit, in bin-mainline) and two files that llama.cpp loads as one split model.
    Nothing of the ternary models' installation changes."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)
        self.prefix = self.work / "installation"
        self.tools = self.work / "tools"
        self.tools.mkdir()
        (self.prefix / "bin-mainline").mkdir(parents=True)
        (self.prefix / "models").mkdir()
        command(self.prefix / "bin-mainline/llama-server", "#!/bin/sh\nexit 0\n")
        for name in ("dirname", "uname", "cut", "sed", "cat", "mkdir", "id", "mv", "rm", "touch", "head", "mktemp",
                     "basename", "sh", "cp", "cksum", "tail", "chmod", "sleep"):
            executable = shutil.which(name)
            if executable:
                (self.tools / name).symlink_to(executable)
        real_grep, real_awk = shutil.which("grep"), shutil.which("awk")
        command(self.tools / "grep", "#!/bin/bash\nfor last; do :; done\n"
                'if [ "$last" = /proc/cpuinfo ]; then\n'
                '  case " $* " in *"model name"*) echo "model name : Fixture CPU" ;; *) echo "flags : $FIXTURE_FLAGS" ;; esac\n'
                "  exit 0\nfi\n"
                f'exec {real_grep} "$@"\n')
        command(self.tools / "awk", "#!/bin/sh\nfor arg; do case $arg in /proc/meminfo) printf \"$MEM_KB\"; exit 0 ;; esac; done\n"
                f'exec {real_awk} "$@"\n')
        command(self.tools / "nproc", "#!/bin/sh\necho 4\n")
        command(self.tools / "df", "#!/bin/sh\nprintf 'Filesystem 1024-blocks Used Available Capacity Mounted\nfixture 999999999 0 999999999 0%% /\n'\n")
        command(self.tools / "du", "#!/bin/sh\nprintf '0 fixture\n'\n")
        command(self.tools / "sha256sum", "#!/bin/sh\necho \"${FAKE_SHA256:-$(cat \"$EXPECTED_SHA256\")}  $1\"\n")
        command(self.tools / "python3", "#!/bin/sh\nexit 0\n")
        table = "".join(f"    */{name}) echo {sha} ;;\n" for name, sha in PINNED.items())
        command(self.tools / "curl", "#!/bin/sh\n"
                "for a; do case $a in https://*) echo \"$a\" >> \"$DOWNLOAD_LOG\"\n"
                f"  case $a in\n{table}    *) echo not-pinned ;;\n  esac > \"$EXPECTED_SHA256\" ;; esac; done\n"
                "case \" $* \" in *\"$CURL_FAILS_ON\"*) [ -z \"${CURL_FAILS_ON:-}\" ] || exit 22 ;; esac\n"
                "while [ \"$#\" -gt 0 ]; do if [ \"$1\" = -o ]; then shift; printf 'GGUF\\003\\000\\000\\000fixture' > \"$1\"; fi; shift; done\n")
        self.env = {**os.environ, "OPENSET_LLM_HOME": str(self.prefix), "PATH": str(self.tools),
                    "DOWNLOAD_LOG": str(self.work / "downloads"), "EXPECTED_SHA256": str(self.work / "expected"),
                    "FIXTURE_FLAGS": CPUS["ivybridge"], "MEM_KB": "64000000", "CURL_FAILS_ON": ""}
        for name in ("OPENSET_LLM_BIN_URL", "HF_TOKEN", "OPENSET_LLM_MODEL", "OPENSET_LLM_MODEL_FILE"):
            self.env.pop(name, None)

    def install(self, *args, **extra):
        return subprocess.run(["/bin/bash", str(ROOT / "install.sh"), *args],
                              env={**self.env, **extra}, text=True, capture_output=True, timeout=30)

    def downloads(self):
        log = self.work / "downloads"
        return log.read_text().split() if log.exists() else []

    def model_dir(self):
        return self.prefix / "models" / MODEL

    def test_check_names_the_kernels_this_model_gets_on_every_cpu_class(self):
        def check(cpu):
            result = self.install("--check", "--model", MODEL, FIXTURE_FLAGS=CPUS[cpu])
            self.assertEqual(result.returncode, 0, result.stderr)
            return result.stdout
        for cpu in ("ivybridge", "sandybridge"):
            out = check(cpu)
            self.assertIn("AVX, no AVX2", out, cpu)
            self.assertIn("128-bit kernels", out, cpu)
            self.assertIn("not measured", out, cpu)
        for cpu in ("zen3", "icelake"):
            out = check(cpu)
            self.assertIn("llama.cpp's own kernels", out, cpu)
            # this model reads none of the ternary kernels, so none of their paths is promised
            self.assertNotIn("fast path", out, cpu)
            self.assertNotIn("256-bit", out, cpu)
        self.assertIn("slowly", check("nehalem"))
        self.assertIn(f"Model: {MODEL}", check("ivybridge"))

    def test_the_ternary_models_keep_their_own_cpu_paths(self):
        out = self.install("--check", "--model", "9b", FIXTURE_FLAGS=CPUS["ivybridge"]).stdout
        self.assertIn("no AVX2: the generic kernel", out)
        self.assertIn("full fast path", self.install("--check", "--model", "9b", FIXTURE_FLAGS=CPUS["icelake"]).stdout)

    def test_memory_floor_is_32_gb(self):
        small = self.install("--check", "--model", MODEL, MEM_KB="16000000")
        self.assertNotEqual(small.returncode, 0)
        self.assertIn("at least 32 GB", small.stderr)
        self.assertEqual(self.install("--check", "--model", MODEL, MEM_KB="32500000").returncode, 0)

    def test_both_files_come_from_the_pinned_revision_and_keep_split_names(self):
        result = self.install("--model-only", "--model", MODEL)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.downloads(), [REPO + name for name in PINNED])
        self.assertEqual(sorted(p.name for p in self.model_dir().iterdir()),
                         ["model-00001-of-00002.gguf", "model-00002-of-00002.gguf"])
        for part in self.model_dir().iterdir():
            self.assertEqual(part.read_bytes(), GGUF_STUB)
        self.assertEqual((self.prefix / "models/default").read_text().strip(), MODEL)
        # the head is in the file: nothing is grafted, and the model is not marked for plain decoding
        self.assertFalse((self.model_dir() / "no-mtp").exists())
        self.assertFalse((self.prefix / "bin").exists())          # the ternary models' engine folder is not made

    def test_a_second_run_downloads_nothing(self):
        self.assertEqual(self.install("--model-only", "--model", MODEL).returncode, 0)
        (self.work / "downloads").unlink()
        result = self.install("--model-only", "--model", MODEL)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.downloads(), [])

    def test_a_wrong_checksum_on_either_file_leaves_the_model_incomplete(self):
        result = self.install("--model-only", "--model", MODEL, FAKE_SHA256="0" * 64)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("does not match its published checksum", result.stderr)
        self.assertEqual(len(self.downloads()), 1)
        self.assertFalse((self.model_dir() / "model-00001-of-00002.gguf").exists())
        self.assertFalse((self.prefix / "models/default").exists())

    def test_a_failed_second_file_leaves_the_model_incomplete_and_is_resumed(self):
        second = "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
        result = self.install("--model-only", "--model", MODEL, CURL_FAILS_ON=second)
        self.assertNotEqual(result.returncode, 0)
        # the file ./serve looks for is published last, so a half-fetched model is never started
        self.assertFalse((self.model_dir() / "model-00001-of-00002.gguf").exists())
        self.assertFalse((self.prefix / "models/default").exists())
        (self.work / "downloads").unlink()
        result = self.install("--model-only", "--model", MODEL)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.downloads(), [REPO + second])        # the first file is not fetched again
        self.assertTrue((self.model_dir() / "model-00001-of-00002.gguf").exists())

    def test_the_engine_is_looked_for_in_its_own_folder(self):
        (self.prefix / "bin-mainline/llama-server").unlink()
        (self.prefix / "bin").mkdir()
        command(self.prefix / "bin/llama-server", "#!/bin/sh\nexit 0\n")   # the ternary models' engine is no substitute
        result = self.install("--model-only", "--model", MODEL)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("bin-mainline", result.stderr)
        self.assertEqual(self.downloads(), [])

    def test_options_that_do_not_exist_for_this_model_are_refused(self):
        for args in (("--prebuilt",), ("--bin-url", "https://example.invalid/engine.tar.gz")):
            result = self.install("--model", MODEL, *args)
            self.assertNotEqual(result.returncode, 0, args)
            self.assertIn("no prebuilt engine", result.stderr, args)
        result = self.install("--model", MODEL, "--engine-only", "--model-only")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("cannot be used together", result.stderr)
        self.assertEqual(self.downloads(), [])

    def engine_tools(self):
        """git and cmake that record what they are asked and leave an 'engine' behind, so the build path runs without
        a network or a compiler. The checkout git makes has the folder mainline/apply.sh copies kernels into."""
        command(self.tools / "git", "#!/bin/sh\necho \"$*\" >> \"$GIT_LOG\"\n"
                "case \" $* \" in *\" cat-file \"*) exit 1 ;; *\" init \"*) for last; do :; done; "
                "mkdir -p \"$last/ggml/src/ggml-cpu\" ;; esac\nexit 0\n")
        command(self.tools / "cmake", "#!/bin/sh\necho \"$*\" >> \"$CMAKE_LOG\"\n"
                "if [ \"$1\" = --build ]; then mkdir -p \"$2/bin\"; printf '#!/bin/sh\\nexit 0\\n' > \"$2/bin/llama-server\"; chmod +x \"$2/bin/llama-server\"; fi\n")
        for name in ("c++", "ninja"):
            command(self.tools / name, "#!/bin/sh\nexit 0\n")
        return {"GIT_LOG": str(self.work / "git"), "CMAKE_LOG": str(self.work / "cmake")}

    def test_engine_only_builds_mainline_llama_cpp_at_the_pinned_commit_and_fetches_no_model(self):
        logs = self.engine_tools()
        (self.prefix / "bin-mainline/llama-server").unlink()
        # an image build: far less memory than the model needs, and that is not this step's business
        result = self.install("--model", MODEL, "--engine-only", "--portable", MEM_KB="8000000", **logs)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        git = (self.work / "git").read_text()
        self.assertIn(f"fetch -q --depth 1 https://github.com/ggml-org/llama.cpp {MAINLINE_SHA}", git)
        self.assertNotIn("PrismML", git)
        # this fork's kernels and patches for the mainline engine are put into the checkout before it is built
        for patch in sorted((ROOT / "mainline/patches").glob("0*.patch")):
            self.assertIn(f"apply {patch}", git)
        for kernel in sorted((ROOT / "mainline").glob("kernels/*")):
            self.assertTrue((self.prefix / "llama.cpp-mainline/ggml/src/ggml-cpu" / kernel.name).exists(), kernel.name)
        cmake = (self.work / "cmake").read_text()
        self.assertIn("-DGGML_CPU_ALL_VARIANTS=ON", cmake)
        self.assertIn("-DGGML_NATIVE=OFF", cmake)
        self.assertTrue(os.access(self.prefix / "bin-mainline/llama-server", os.X_OK))
        self.assertTrue((self.prefix / "bin-mainline/.stamp").read_text().startswith(MAINLINE_SHA + " portable=1 "))
        self.assertEqual(self.downloads(), [])
        self.assertFalse(self.model_dir().exists())
        self.assertFalse((self.prefix / "models/default").exists())
        self.assertFalse((self.prefix / "bin").exists())
        # built once: a second run finds the engine made from the same sources and does not build again
        before = (self.work / "cmake").read_text()
        result = self.install("--model", MODEL, "--engine-only", "--portable", **logs)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("already built", result.stdout)
        self.assertEqual((self.work / "cmake").read_text(), before)

    def test_the_engine_builds_from_its_own_sources_alone(self):
        # the image build copies install.sh and mainline/ only: the ternary engine's patches/ and kernels/ are absent
        logs = self.engine_tools()
        (self.prefix / "bin-mainline/llama-server").unlink()
        source = self.work / "source"
        shutil.copytree(ROOT / "mainline", source / "mainline")
        shutil.copy(ROOT / "install.sh", source / "install.sh")
        result = subprocess.run(["/bin/bash", str(source / "install.sh"), "--model", MODEL, "--engine-only", "--portable"],
                                env={**self.env, **logs}, text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertTrue(os.access(self.prefix / "bin-mainline/llama-server", os.X_OK))

    def test_without_portable_the_engine_is_built_for_this_cpu(self):
        logs = self.engine_tools()
        (self.prefix / "bin-mainline/llama-server").unlink()
        result = self.install("--model", MODEL, "--engine-only", **logs)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        cmake = (self.work / "cmake").read_text()
        self.assertIn("-DGGML_NATIVE=ON", cmake)
        self.assertNotIn("GGML_CPU_ALL_VARIANTS", cmake)


class ServeQwen4(unittest.TestCase):
    """./serve --model qwen4-35b-a3b starts mainline llama-server: one thread per physical core, the model card's
    sampling, speculation on (off with --no-spec or --multi), and none of the ternary models' switches."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.prefix = Path(self.directory.name)
        # the stand-in server prints its arguments, and writes the fork's GGML_IVB* settings to $FIXTURE_ENV if set
        echo = ("#!/usr/bin/env python3\nimport json, os, sys\nprint(json.dumps(sys.argv[1:]))\n"
                "f = os.environ.get('FIXTURE_ENV')\n"
                "f and json.dump({k: v for k, v in os.environ.items() if k.startswith('GGML_IVB')}, open(f, 'w'))\n")
        for folder in ("bin", "bin-mainline"):
            (self.prefix / folder).mkdir()
            command(self.prefix / folder / "llama-server", echo)
        self.mdir = self.prefix / "models" / MODEL
        self.mdir.mkdir(parents=True)
        (self.mdir / "model-00001-of-00002.gguf").touch()
        (self.prefix / "models/model.gguf").touch()                       # a 27B next to it
        self.tools = self.prefix / "tools"
        self.tools.mkdir()
        real_awk = shutil.which("awk")
        # awk reading /proc/cpuinfo reads the fixture instead; an empty fixture is a kernel that lists no cores
        command(self.tools / "awk", "#!/bin/bash\nfor last; do :; done\n"
                'if [ "$last" = /proc/cpuinfo ]; then\n'
                '  [ -n "$FIXTURE_CPUINFO" ] || exit 0\n'
                f'  exec {real_awk} "${{@:1:$#-1}}" "$FIXTURE_CPUINFO"\nfi\n'
                f'exec {real_awk} "$@"\n')
        command(self.tools / "nproc", "#!/bin/sh\necho \"$FIXTURE_NPROC\"\n")
        self.cpuinfo = self.prefix / "cpuinfo"
        self.cpuinfo.write_text(cpuinfo(cores=10, threads_per_core=2))   # Xeon E5-2690 v2: 10 cores, 20 threads

    def serve(self, *args, **env):
        e = {**os.environ, "OPENSET_LLM_HOME": str(self.prefix), "FIXTURE_CPUINFO": str(self.cpuinfo),
             "FIXTURE_NPROC": "20", "PATH": str(self.tools) + os.pathsep + os.environ["PATH"], **env}
        for name in ("OPENSET_LLM_MODEL", "OPENSET_LLM_MODEL_FILE"):
            if name not in env:
                e.pop(name, None)
        return subprocess.run(["bash", str(ROOT / "serve"), "--model", MODEL, *args],
                              env=e, capture_output=True, text=True, timeout=10)

    def argv(self, *args, **env):
        result = self.serve(*args, **env)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout), result.stderr

    @staticmethod
    def value(argv, flag):
        return argv[argv.index(flag) + 1]

    def test_defaults(self):
        argv, notes = self.argv()
        self.assertEqual(self.value(argv, "-m"), str(self.mdir / "model-00001-of-00002.gguf"))
        self.assertEqual(self.value(argv, "-c"), "65536")
        self.assertEqual(self.value(argv, "-np"), "1")
        self.assertIn("--jinja", argv)
        self.assertEqual(self.value(argv, "--alias"), "openset-llm")
        # set up for coding: thinking at xhigh, the coding sampling settings (temperature 0.6, no presence penalty)
        self.assertEqual(self.value(argv, "--reasoning"), "on")
        self.assertEqual(self.value(argv, "--reasoning-effort"), "xhigh")
        self.assertEqual([self.value(argv, f) for f in ("--temp", "--top-p", "--top-k", "--min-p", "--presence-penalty")],
                         ["0.6", "0.95", "20", "0", "0"])
        self.assertEqual(self.value(argv, "--spec-type"), "draft-mtp")
        # the 8 GB guard rails of the ternary models are not this model's
        for flag in ("--cache-ram", "--ctx-checkpoints", "-ub", "-ctk"):
            self.assertNotIn(flag, argv)
        self.assertIn(f"(model: {MODEL}, engine: llama.cpp, threads: 10 of 10 cores / 20 logical, speculation: on at "
                      "depth 3, draft head over 65536 tokens, streams: 1, ctx: 65536, thinking: xhigh)", notes)

    def test_one_thread_per_physical_core(self):
        self.assertEqual(self.value(self.argv()[0], "-t"), "10")
        self.cpuinfo.write_text(cpuinfo(cores=8, threads_per_core=1))
        self.assertEqual(self.value(self.argv(FIXTURE_NPROC="8")[0], "-t"), "8")
        # a container limited to 4 CPUs of a 10-core machine: the limit counts
        self.cpuinfo.write_text(cpuinfo(cores=10, threads_per_core=2))
        self.assertEqual(self.value(self.argv(FIXTURE_NPROC="4")[0], "-t"), "4")
        # no core list in /proc/cpuinfo: the logical count, as before
        argv, notes = self.argv(FIXTURE_CPUINFO="")
        self.assertEqual(self.value(argv, "-t"), "20")
        self.assertIn("threads: 20 of ? cores / 20 logical", notes)
        self.assertEqual(self.value(self.argv("--threads", "7")[0], "-t"), "7")

    def test_the_ternary_models_keep_one_thread_per_logical_cpu(self):
        result = subprocess.run(["bash", str(ROOT / "serve"), "--no-spec", "--no-resume"], capture_output=True, text=True, timeout=10,
                                env={**os.environ, "OPENSET_LLM_HOME": str(self.prefix), "FIXTURE_CPUINFO": str(self.cpuinfo),
                                     "FIXTURE_NPROC": "20", "PATH": str(self.tools) + os.pathsep + os.environ["PATH"]})
        self.assertEqual(result.returncode, 0, result.stderr)
        argv = json.loads(result.stdout)
        self.assertEqual(self.value(argv, "-t"), "20")
        self.assertEqual(self.value(argv, "-m"), str(self.prefix / "models/model.gguf"))

    def test_speculation_is_on_unless_turned_off(self):
        self.assertNotIn("--spec-type", self.argv("--no-spec")[0])
        self.assertNotIn("--spec-type", self.argv("--multi", "2")[0])          # several streams: not measured together
        self.assertIn("--spec-type", self.argv("--multi", "2", "--spec")[0])
        argv, notes = self.argv("--spec")
        self.assertEqual(self.value(argv, "--spec-type"), "draft-mtp")
        self.assertEqual(self.value(argv, "--spec-draft-n-max"), "3")
        self.assertEqual(self.value(argv, "--spec-draft-p-min"), "0.5")
        self.assertIn("speculation: on at depth 3, draft head over 65536 tokens, streams: 1", notes)
        # bench/quick.sh prints what stands between the status line's last "(" and ")": nothing in it may use brackets
        status = next(line for line in notes.splitlines() if line.startswith("serving on"))
        self.assertEqual(status.count("("), 1)
        self.assertEqual(self.value(self.argv("--spec", "--spec-depth", "2")[0], "--spec-draft-n-max"), "2")
        self.assertNotIn("--spec-type", self.argv("--spec", "--no-spec")[0])
        (self.mdir / "no-mtp").touch()                                    # installed with --no-mtp
        self.assertNotIn("--spec-type", self.argv("--spec")[0])

    def test_speculation_drafts_over_the_token_list_unless_told_not_to(self):
        env_file = self.prefix / "env.json"
        self.argv("--spec", FIXTURE_ENV=str(env_file))
        self.assertEqual(json.loads(env_file.read_text()),
                         {"GGML_IVB_DRAFT_VOCAB": "65536", "GGML_IVB_DRAFT_IDS": str(ROOT / "data/x1-draft-ids.txt")})
        self.argv("--no-spec", FIXTURE_ENV=str(env_file))                 # no speculation: no draft head
        self.assertEqual(json.loads(env_file.read_text()), {})
        argv, notes = self.argv("--spec", FIXTURE_ENV=str(env_file), GGML_IVB_DRAFT_VOCAB="0")
        self.assertEqual(json.loads(env_file.read_text()), {"GGML_IVB_DRAFT_VOCAB": "0"})
        self.assertIn("speculation: on at depth 3, streams: 1", notes)
        argv, notes = self.argv("--spec", FIXTURE_ENV=str(env_file), GGML_IVB_DRAFT_VOCAB="32768")
        self.assertEqual(json.loads(env_file.read_text())["GGML_IVB_DRAFT_VOCAB"], "32768")
        self.assertIn("draft head over 32768 tokens", notes)

    def test_thinking_effort_and_the_instruct_settings_without_it(self):
        self.assertEqual(self.argv("--think")[0], self.argv()[0])              # thinking is the default already
        for level in ("high", "low"):
            argv, notes = self.argv("--effort", level)
            self.assertEqual(self.value(argv, "--reasoning-effort"), level)
            self.assertIn(f"thinking: {level})", notes)
        argv, notes = self.argv("--no-think")
        self.assertEqual(self.value(argv, "--reasoning"), "off")
        self.assertNotIn("--reasoning-effort", argv)
        # the Qwen4 card's non-thinking sampling
        self.assertEqual([self.value(argv, f) for f in ("--temp", "--top-p", "--top-k", "--min-p", "--presence-penalty")],
                         ["0.7", "0.8", "20", "0", "1.5"])
        self.assertIn("thinking: off)", notes)
        for bad in ("max", "off", ""):
            result = self.serve("--effort", bad)
            self.assertEqual(result.returncode, 2, bad)
            self.assertIn("--effort takes xhigh, high or low", result.stderr)
        self.assertIn("needs a value", self.serve("--effort").stderr)
        self.assertEqual(self.value(self.argv("--ctx", "16384")[0], "-c"), "16384")

    def test_the_ternary_models_switches_are_refused(self):
        for flag in ("--kv8", "--kv6", "--kv5", "--fl128", "--spec-adapt", "--no-x1"):
            result = self.serve(flag)
            self.assertEqual(result.returncode, 2, flag)
            self.assertIn("belong to the ternary models", result.stderr, flag)
            self.assertEqual(result.stdout, "", flag)

    def test_several_streams_are_llama_servers_own_slots(self):
        argv, notes = self.argv("--multi", "4", "--ctx", "8192")
        self.assertEqual(self.value(argv, "-np"), "4")
        self.assertEqual(self.value(argv, "-c"), "32768")
        self.assertIn("streams: 4, ctx: 32768", notes)
        self.assertEqual(self.serve("--multi", "9").returncode, 2)

    def test_extra_flags_and_no_webui_pass_through(self):
        argv, notes = self.argv("--no-webui", "--", "--alias", "noir-qwen4", "--no-mmap")
        self.assertIn("--no-webui", argv)
        self.assertEqual(argv[-3:], ["--alias", "noir-qwen4", "--no-mmap"])
        self.assertEqual(argv.count("--alias"), 1)                        # your own alias replaces the default
        self.assertNotIn("chat: open", notes)

    def test_a_model_file_from_elsewhere(self):
        own = self.prefix / "downloads" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
        own.parent.mkdir()
        own.touch()
        (self.mdir / "model-00001-of-00002.gguf").unlink()                # nothing installed by install.sh
        self.assertEqual(self.value(self.argv("--model-file", str(own))[0], "-m"), str(own))
        self.assertEqual(self.value(self.argv(OPENSET_LLM_MODEL_FILE=str(own))[0], "-m"), str(own))
        missing = self.serve("--model-file", str(own) + ".missing")
        self.assertEqual(missing.returncode, 1)
        self.assertIn("no such file", missing.stderr)
        self.assertEqual(self.serve("--model-file").returncode, 2)
        # the ternary models are prepared by install.sh: a raw download is not what their engine expects
        ternary = subprocess.run(["bash", str(ROOT / "serve"), "--model", "27b", "--model-file", str(own)],
                                 capture_output=True, text=True, timeout=10,
                                 env={**os.environ, "OPENSET_LLM_HOME": str(self.prefix)})
        self.assertEqual(ternary.returncode, 2)
        self.assertIn("prepared by ./install.sh", ternary.stderr)

    def test_not_installed_says_what_to_run(self):
        (self.mdir / "model-00001-of-00002.gguf").unlink()
        result = self.serve()
        self.assertEqual(result.returncode, 1)
        self.assertIn(f"./install.sh --model {MODEL}", result.stderr)
        own = self.prefix / "own.gguf"
        own.touch()
        (self.prefix / "bin-mainline/llama-server").unlink()
        result = self.serve("--model-file", str(own))
        self.assertEqual(result.returncode, 1)
        self.assertIn("--engine-only", result.stderr)


if __name__ == "__main__":
    unittest.main()
