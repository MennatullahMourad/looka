"""Tests for ml/common/runlog.py (everything is written to pytest's temp folders, never to ml/runs).

Run from the repo root:  python -m pytest ml/common/test_runlog.py -v
"""
from __future__ import annotations

import json
import shutil
import subprocess

import numpy as np
import pytest

from ml.common import runlog
from ml.common.runlog import RunLogger


def _logger(tmp_path, **kw):
    return RunLogger(
        kw.pop("run_id", "blink-001"),
        runs_dir=tmp_path,
        date="2026-11-03",
        commit="abc1234",
        **kw,
    )


# ---------------------------------------------------------------- ids
@pytest.mark.parametrize("bad", ["", "../x", "a b", "a/b", "-x", ".hidden", "x\\y"])
def test_bad_run_ids_are_rejected(tmp_path, bad):
    with pytest.raises(ValueError, match="run_id"):
        RunLogger(bad, runs_dir=tmp_path)


def test_good_run_ids(tmp_path):
    for ok in ["blink-001", "dist-001", "qual_002", "exp.3", "A1"]:
        assert RunLogger(ok, runs_dir=tmp_path).run_id == ok


# ------------------------------------------------------------- saving
def test_save_writes_json_with_expected_fields(tmp_path):
    run = _logger(tmp_path, config={"model": "tiny_cnn", "epochs": 5}, data_version="RT-BENE v1")
    run.log_metrics("val", {"f1": 0.71})
    run.add_note("threshold picked on fold 2")
    path = run.save()
    assert path == tmp_path / "blink-001.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["run_id"] == "blink-001"
    assert data["date"] == "2026-11-03"
    assert data["commit"] == "abc1234"
    assert data["data_version"] == "RT-BENE v1"
    assert data["config"] == {"model": "tiny_cnn", "epochs": 5}
    assert data["metrics"] == {"val": {"f1": 0.71}}
    assert data["notes"] == ["threshold picked on fold 2"]
    assert data["python"] and data["platform"]
    assert RunLogger.load(path) == data


def test_save_leaves_no_temp_file(tmp_path):
    _logger(tmp_path).save()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["blink-001.json"]


def test_save_creates_missing_folder(tmp_path):
    target = tmp_path / "a" / "b"
    RunLogger("x-1", runs_dir=target, commit="c").save()
    assert (target / "x-1.json").exists()


def test_save_refuses_to_overwrite_unless_asked(tmp_path):
    run = _logger(tmp_path)
    run.save()
    with pytest.raises(FileExistsError):
        run.save()
    run.log_metrics("val", {"f1": 0.5})
    run.save(overwrite=True)
    assert json.loads((tmp_path / "blink-001.json").read_text())["metrics"] == {"val": {"f1": 0.5}}


def test_numpy_values_and_nan_become_plain_json(tmp_path):
    run = _logger(tmp_path, config={"lr": np.float32(0.5), "sizes": np.array([60, 36])})
    run.log_metrics("test", {"f1": np.float64(0.25), "n": np.int64(7), "bad": float("nan")})
    path = run.save()
    data = json.loads(path.read_text())            # would raise if NaN / numpy leaked into the file
    assert data["config"] == {"lr": 0.5, "sizes": [60, 36]}
    assert data["metrics"]["test"] == {"f1": 0.25, "n": 7, "bad": None}


def test_log_metrics_without_group_and_relogging(tmp_path):
    run = _logger(tmp_path)
    run.log_metrics(None, {"latency_ms": 12.0})
    run.log_metrics("val", {"f1": 0.1})
    run.log_metrics("val", {"f1": 0.2, "pr_auc": 0.3})      # replaces f1, keeps adding keys
    assert run.metrics == {"latency_ms": 12.0, "val": {"f1": 0.2, "pr_auc": 0.3}}


def test_config_is_copied_not_shared(tmp_path):
    cfg = {"epochs": 5}
    run = _logger(tmp_path, config=cfg)
    cfg["epochs"] = 99
    assert run.config["epochs"] == 5


# ------------------------------------------------------------ markdown row
def test_markdown_row_exact(tmp_path):
    run = _logger(tmp_path, config={"model": "tiny_cnn", "epochs": 5, "lr": 0.001}, data_version="RT-BENE v1")
    run.log_metrics("val", {"f1": 0.71234, "pr_auc": 0.8})
    run.add_note("threshold on fold 2")
    assert run.to_markdown_row() == (
        "| 2026-11-03 | blink-001 | model=tiny_cnn, epochs=5, lr=0.001 | RT-BENE v1 | `abc1234` "
        "| val.f1 = 0.712, val.pr_auc = 0.800 | threshold on fold 2 |"
    )


def test_markdown_row_has_seven_cells_like_the_project_table(tmp_path):
    row = _logger(tmp_path).to_markdown_row()
    assert row.count(" | ") == 6 and row.startswith("| ") and row.endswith(" |")


def test_markdown_row_selected_keys_and_missing_values_are_visible(tmp_path):
    run = _logger(tmp_path, config={"a": 1, "b": 2})
    run.log_metrics("val", {"f1": 0.5, "pr_auc": 0.6})
    row = run.to_markdown_row(keys=["val.f1", "test.f1"], config_keys=["a", "zzz"])
    assert "val.f1 = 0.500, test.f1 = n/a" in row        # a metric that was never logged is not invented
    assert "a=1, zzz=n/a" in row
    assert "pr_auc" not in row and "b=2" not in row


def test_markdown_row_nested_config_and_empty_fields(tmp_path):
    run = _logger(tmp_path, config={"opt": {"name": "adam", "lr": 0.01}})
    assert "opt.name=adam, opt.lr=0.010" in run.to_markdown_row()
    bare = _logger(tmp_path, run_id="blink-002").to_markdown_row()
    assert "| n/a | unknown | `abc1234` | n/a | - |" in bare


def test_markdown_row_cells_cannot_break_the_table(tmp_path):
    run = _logger(tmp_path, data_version="a | b")
    run.add_note("line one\nline two | with pipe")
    row = run.to_markdown_row()
    assert "\n" not in row
    assert row.count(" | ") == 6


# ------------------------------------------------------------------ git
@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_git_commit_clean_dirty_and_not_a_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
            cwd=repo, check=True, capture_output=True,
        )

    git("init")
    (repo / "f.txt").write_text("one\n")
    git("add", "f.txt")
    git("commit", "-m", "first")
    clean = runlog.git_commit(repo)
    assert clean != "unknown" and not clean.endswith("+dirty")

    (repo / "f.txt").write_text("two\n")                       # tracked file changed
    assert runlog.git_commit(repo) == clean + "+dirty"

    git("checkout", "--", "f.txt")
    (repo / "untracked.bin").write_text("x")                   # untracked data / notes do not count
    assert runlog.git_commit(repo) == clean

    (repo / "new_script.py").write_text("print(1)\n")         # an uncommitted script does count
    assert runlog.git_commit(repo) == clean + "+dirty"
    (repo / "new_script.py").unlink()
    assert runlog.git_commit(repo) == clean

    not_repo = tmp_path / "plain"
    not_repo.mkdir()
    assert runlog.git_commit(not_repo) == "unknown"
