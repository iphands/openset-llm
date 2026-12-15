import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

# a stand-in docker: `image inspect` answers with the revision label in $LABEL (or fails if it is empty)
FAKE_DOCKER = """#!/bin/sh
echo "$*" >> "$DOCKER_LOG"
case "$1 $2" in "image inspect") [ -n "$LABEL" ] || exit 1; echo "$LABEL" ;; esac
"""


class PublishTest(unittest.TestCase):
    """myscripts/publish pushes the image of a clean, pushed commit, and with --dirty the build of uncommitted work,
    moving :qwen4 to what it pushed. Checked with DRY_RUN=1 and a stand-in docker in a throwaway git checkout."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name) / "repo"
        shutil.copytree(ROOT / "myscripts", self.repo / "myscripts")
        tools = Path(self.tmp.name) / "tools"
        tools.mkdir()
        (tools / "docker").write_text(FAKE_DOCKER)
        (tools / "docker").chmod(0o755)
        self.log = Path(self.tmp.name) / "docker.log"
        git = ["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["commit", "-q", "-m", "x"], check=True)
        self.sha = subprocess.run(git[:3] + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        self.git = git
        self.env = dict(os.environ, PATH=f"{tools}{os.pathsep}{os.environ['PATH']}", DOCKER_LOG=str(self.log), DRY_RUN="1")

    def tearDown(self):
        self.tmp.cleanup()

    def on_remote(self):
        subprocess.run(self.git + ["update-ref", "refs/remotes/origin/main", "HEAD"], check=True)

    def publish(self, *args, label):
        return subprocess.run(["bash", str(self.repo / "myscripts/publish"), *args], env=dict(self.env, LABEL=label),
                              capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)

    def test_a_clean_pushed_commit_is_published_and_the_moving_tag_follows(self):
        self.on_remote()
        result = self.publish(label=self.sha)
        self.assertEqual(result.returncode, 0, result.stderr)
        tag = f"iphands/openset-llm:qwen4-{self.sha[:7]}"
        self.assertIn(f"+ docker push {tag}\n+ docker tag {tag} iphands/openset-llm:qwen4\n"
                      "+ docker push iphands/openset-llm:qwen4\n", result.stdout)

    def test_uncommitted_changes_are_refused_unless_dirty_is_asked_for(self):
        self.on_remote()
        (self.repo / "new-kernel.h").write_text("x\n")
        result = self.publish(label=self.sha)
        self.assertEqual(result.returncode, 1)
        self.assertIn("uncommitted changes", result.stderr)
        self.assertIn("./myscripts/publish --dirty", result.stderr)
        result = self.publish("--dirty", label=f"{self.sha}-dirty")
        self.assertEqual(result.returncode, 0, result.stderr)
        tag = f"iphands/openset-llm:qwen4-{self.sha[:7]}-dirty"
        self.assertIn("new-kernel.h", result.stderr)
        self.assertIn(f"+ docker push {tag}\n+ docker tag {tag} iphands/openset-llm:qwen4\n", result.stdout)

    def test_dirty_still_needs_the_build_of_this_tree(self):
        (self.repo / "new-kernel.h").write_text("x\n")
        for label, message in (("", "no local image"), (self.sha, "was built from")):
            result = self.publish("--dirty", label=label)
            self.assertEqual(result.returncode, 1, label)
            self.assertIn(message, result.stderr)
            self.assertNotIn("docker push", result.stdout)

    def test_dirty_warns_about_a_commit_that_is_on_no_remote_and_a_clean_publish_refuses_it(self):
        result = self.publish(label=self.sha)
        self.assertEqual(result.returncode, 1)
        self.assertIn("is on no remote branch", result.stderr)
        (self.repo / "new-kernel.h").write_text("x\n")
        result = self.publish("--dirty", label=f"{self.sha}-dirty")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("is on no remote branch", result.stderr)

    def test_dirty_on_a_clean_tree_and_other_arguments_are_refused(self):
        self.on_remote()
        result = self.publish("--dirty", label=self.sha)
        self.assertEqual(result.returncode, 1)
        self.assertIn("the working tree is clean", result.stderr)
        result = self.publish("--force", label=self.sha)
        self.assertEqual(result.returncode, 1)
        self.assertIn("takes no arguments but --dirty", result.stderr)

    def test_a_real_publish_still_needs_a_terminal(self):
        self.on_remote()
        env = dict(self.env, LABEL=self.sha)
        env.pop("DRY_RUN")
        result = subprocess.run(["bash", str(self.repo / "myscripts/publish")], env=env, capture_output=True, text=True,
                                timeout=30, stdin=subprocess.DEVNULL)
        self.assertEqual(result.returncode, 1)
        self.assertIn("needs a terminal", result.stderr)
        self.assertFalse(self.log.exists() and "push" in self.log.read_text())


if __name__ == "__main__":
    unittest.main()
