import os
import subprocess
import sys

from crisismmd import paths


def _paths_with_env(env_updates):
    env = {**os.environ, **env_updates}
    code = "from crisismmd import paths; print(paths.RESULTS_DIR); print(paths.CHECKPOINT_DIR)"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    return out.stdout.splitlines()


def test_default_output_dirs_are_in_the_repository():
    results, checkpoints = _paths_with_env({"CRISISMMD_RESULTS": "", "CRISISMMD_CHECKPOINTS": ""})
    assert results == str(paths.ROOT / "results")
    assert checkpoints == str(paths.ROOT / "checkpoints")


def test_relative_override_is_taken_from_the_repository_root():
    results, checkpoints = _paths_with_env({"CRISISMMD_RESULTS": "results_repro",
                                            "CRISISMMD_CHECKPOINTS": "results_repro/checkpoints"})
    assert results == str(paths.ROOT / "results_repro")
    assert checkpoints == str(paths.ROOT / "results_repro" / "checkpoints")


def test_absolute_override_is_used_as_is(tmp_path):
    results, _ = _paths_with_env({"CRISISMMD_RESULTS": str(tmp_path)})
    assert results == str(tmp_path)
