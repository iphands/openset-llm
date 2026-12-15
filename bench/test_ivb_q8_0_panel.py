from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
FLAGS = ['-O2', '-msse4.2', '-mavx', '-mf16c']   # llama.cpp's "ivybridge" variant: no AVX2, no FMA


def cpu_flags():
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('flags'):
                return set(line.split(':', 1)[1].split())
    except OSError:
        pass
    return set()


class Q8_0PanelKernel(unittest.TestCase):
    """bench/ivb/q8_0-panel.h, the Q8_0 row panel measured for G2 and not used by the engine (FORK_GOALS.md), gives
    the same bits as llama.cpp's own AVX routine, and its |a| variant is seen to differ when a weight is -128."""

    def test_the_panel_matches_llama_cpps_avx_routine_bit_for_bit(self):
        compiler = shutil.which('cc') or shutil.which('gcc') or shutil.which('clang')
        if platform.machine() not in ('x86_64', 'AMD64') or not compiler:
            self.skipTest('needs an x86-64 C compiler')
        if not {'avx', 'f16c', 'ssse3'} <= cpu_flags():
            self.skipTest('this CPU has no AVX + F16C')
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'q8_0-panel'
            build = subprocess.run([compiler, *FLAGS, '-I', str(HERE / 'ivb'), str(HERE / 'ivb/q8_0-panel-bench.c'),
                                    '-o', str(exe), '-lpthread', '-lm'], capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=300)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertRegex(run.stdout, r'checks=\d+ failures=0 abs_y_m128_cases_differing=[1-9]')


if __name__ == '__main__':
    unittest.main()
