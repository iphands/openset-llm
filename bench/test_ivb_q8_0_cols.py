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


class Q8_0ColumnsKernel(unittest.TestCase):
    """mainline/kernels/ivb-q8_0-cols.h (one Q8_0 row against 1 to 4 columns per pass) gives, for every column, the same bits as
    llama.cpp's single-token AVX routine; llamafile's tile, which it is meant to replace, is seen not to."""

    def test_every_column_matches_the_single_token_routine_bit_for_bit(self):
        compiler = shutil.which('c++') or shutil.which('g++') or shutil.which('clang++')
        if platform.machine() not in ('x86_64', 'AMD64') or not compiler:
            self.skipTest('needs an x86-64 C++ compiler')
        if not {'avx', 'f16c', 'ssse3'} <= cpu_flags():
            self.skipTest('this CPU has no AVX + F16C')
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / 'q8_0-cols'
            build = subprocess.run([compiler, *FLAGS, '-I', str(HERE.parent / 'mainline/kernels'), str(HERE / 'ivb/q8_0-cols-bench.cpp'),
                                    '-o', str(exe), '-lpthread'], capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=300)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertRegex(run.stdout, r'checks=\d+ failures=0 llamafile_differs_from_single_token=[1-9]')


if __name__ == '__main__':
    unittest.main()
