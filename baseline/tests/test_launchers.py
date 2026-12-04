"""Training launchers must resolve Python paths before changing directories."""
import os
from pathlib import Path
import posixpath
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
BASH = shutil.which("bash")
if BASH is None and os.name == "nt":
    git = shutil.which("git")
    candidate = Path(git).parents[1] / "bin/bash.exe" if git else None
    if candidate is not None and candidate.is_file():
        BASH = str(candidate)

LAUNCHERS = (
    (ROOT / "baseline/launch.sh", ["--verify-only"], ["train.py", "--verify-only"]),
    (ROOT / "experiments/hand_expert/launch.sh", ["single_arm", "--verify-only"],
     ["train.py", "--config", "configs/single_arm.json", "--verify-only"]),
)


@unittest.skipUnless(BASH, "Launcher checks require Bash")
class LauncherInterpreterTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="launcher paths ")
        self.addCleanup(temporary.cleanup)
        self.caller = Path(temporary.name)
        self.env = dict(os.environ)
        self.env.pop("PYTHON_BIN", None)
        self.env["PATH"] = str(Path(BASH).parent) + os.pathsep + self.env.get("PATH", "")

    def shell_path(self, path):
        if os.name != "nt":
            return str(path)
        result = subprocess.run(
            [BASH, "-c", 'cygpath -u "$1"', "bash", str(path)],
            env=self.env, capture_output=True, check=True, timeout=10,
        )
        return result.stdout.decode("utf-8").strip()

    def interpreter(self, relative):
        path = self.caller / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$0" "$PWD" "$@"\n',
                        encoding="utf-8", newline="\n")
        path.chmod(0o755)
        return path

    def check_launchers(self, value, expected, path_directory=None):
        env = dict(self.env)
        if value is not None:
            env["PYTHON_BIN"] = value
        if path_directory is not None:
            env["PATH"] = str(path_directory) + os.pathsep + env["PATH"]
        for launcher, arguments, expected_arguments in LAUNCHERS:
            with self.subTest(launcher=launcher.relative_to(ROOT), python=value):
                result = subprocess.run(
                    [BASH, self.shell_path(launcher), *arguments], cwd=self.caller,
                    env=env, capture_output=True, timeout=10,
                )
                self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", "replace"))
                lines = result.stdout.decode("utf-8").splitlines()
                self.assertEqual(posixpath.normpath(lines[0]), self.shell_path(expected))
                self.assertEqual(lines[1], self.shell_path(launcher.parent))
                self.assertEqual(lines[2:], expected_arguments)

    def test_relative_interpreter_is_relative_to_caller(self):
        for name in ("venv/bin/python", "env with spaces/bin/python"):
            with self.subTest(path=name):
                path = self.interpreter(name)
                self.check_launchers("./" + name, path)

    def test_absolute_interpreter_with_spaces_is_preserved(self):
        path = self.interpreter("env with spaces/bin/python")
        self.check_launchers(self.shell_path(path), path)

    def test_bare_command_uses_path(self):
        path = self.interpreter("commands/custom-python")
        self.check_launchers("custom-python", path, path.parent)

    def test_default_python_uses_path(self):
        path = self.interpreter("commands/python")
        self.check_launchers(None, path, path.parent)

    def test_virtualenv_interpreter_symlink_is_not_dereferenced(self):
        target = self.interpreter("system/bin/python")
        alias = self.caller / "venv/bin/python"
        alias.parent.mkdir(parents=True)
        try:
            alias.symlink_to(target)
        except (OSError, NotImplementedError):
            self.skipTest("Creating symlinks is not available")
        self.check_launchers("venv/bin/python", alias)


if __name__ == "__main__":
    unittest.main()
