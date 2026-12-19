"""Run logger: one JSON file per experiment run + a ready-made row for PROJECT.md.

Why: every run is logged in PROJECT.md -> Experiment log with date, ID,
config, data version, commit, metrics. This module collects those fields while the run
happens, so the row is not rebuilt from memory afterwards.

What it does
  * writes `ml/runs/<run_id>.json` (the folder is gitignored; it is your local record),
  * stores the git commit (short hash, "+dirty" if there are uncommitted changes),
  * turns numpy numbers into plain JSON numbers,
  * `to_markdown_row()` gives one line to paste into the Experiment log table.

What it does NOT do: it never edits PROJECT.md for you, and it never invents a value -
a missing field is written as "unknown" / "n/a" so the gap is visible in the table.

Rules
  * run_id is unique: `save()` refuses to overwrite an existing file unless overwrite=True.
    Use the naming style of the log: blink-001, dist-001, qual-001 ...
  * a dirty commit means the code that ran is NOT exactly the commit hash. Commit first,
    then run, when the result will go into the report.
  * never put frames, face crops or personal data in `config`, `metrics` or `notes`.

Example
    from ml.common import metrics as m
    from ml.common.runlog import RunLogger

    run = RunLogger("blink-001", config={"model": "tiny_cnn", "epochs": 5, "seed": 0},
                    data_version="RT-BENE noglasses_eyes, folds 0+1 train / 2 val, label 0.5 dropped")
    run.log_metrics("val", {"f1": 0.71, "pr_auc": 0.78})
    run.add_note("threshold picked on fold 2")
    run.save()
    print(run.to_markdown_row(keys=["val.f1", "val.pr_auc"]))
"""
from __future__ import annotations

import datetime as _dt
import json
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS_DIR = REPO_ROOT / "ml" / "runs"

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


# ---------------------------------------------------------------- helpers
def git_commit(repo_root: Path | None = None) -> str:
    """Short commit hash of HEAD, with '+dirty' if the code differs from that commit.

    Dirty = a tracked file is modified/staged, or there is an untracked *.py file (a new script
    that is not committed yet is code the hash does not describe). Other untracked files (e.g.
    notes) and git-ignored folders (ml/data, ml/runs) do not count.
    Returns 'unknown' when git is missing or this is not a git repository.
    """
    cwd = str(repo_root or REPO_ROOT)
    try:
        head = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd, capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=cwd, capture_output=True, text=True, timeout=10, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if not head:
        return "unknown"
    changed = [line for line in status.splitlines() if not line.startswith("??") or line.rstrip().endswith(".py")]
    return head + ("+dirty" if changed else "")


def _to_jsonable(obj: Any) -> Any:
    """Make numpy / Path / tuple values safe for json.dump (no numpy import needed)."""
    if isinstance(obj, Mapping):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "tolist"):  # numpy scalar or array
        return _to_jsonable(obj.tolist())
    if isinstance(obj, float) and obj != obj:  # NaN is not valid JSON
        return None
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def _flatten(d: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat.update(_flatten(value, name + "."))
        else:
            flat[name] = value
    return flat


def _fmt_value(value: Any) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _md_cell(text: str) -> str:
    """Make text safe inside a Markdown table cell (no pipes, no line breaks)."""
    return " ".join(str(text).replace("|", "/").split())


# ------------------------------------------------------------------ logger
class RunLogger:
    def __init__(
        self,
        run_id: str,
        *,
        config: Mapping[str, Any] | None = None,
        data_version: str = "unknown",
        runs_dir: str | Path | None = None,
        date: str | None = None,
        commit: str | None = None,
    ) -> None:
        if not _RUN_ID_RE.match(run_id):
            raise ValueError(
                f"bad run_id {run_id!r}: use letters, digits, '.', '_' and '-' only (e.g. blink-001)"
            )
        self.run_id = run_id
        self.config: dict[str, Any] = _to_jsonable(dict(config or {}))
        self.data_version = data_version
        self.runs_dir = Path(runs_dir) if runs_dir is not None else DEFAULT_RUNS_DIR
        self.date = date or _dt.date.today().isoformat()
        self.commit = commit if commit is not None else git_commit()
        self.metrics: dict[str, Any] = {}
        self.notes: list[str] = []

    # -- collecting
    def log_metrics(self, group: str | None, values: Mapping[str, Any]) -> None:
        """Add metrics. With a group name they are stored as metrics[group][key] and shown as
        'group.key'; with group=None they are stored at the top level. Re-logging a key replaces it."""
        clean = _to_jsonable(dict(values))
        if group is None:
            self.metrics.update(clean)
        else:
            self.metrics.setdefault(group, {}).update(clean)

    def add_note(self, text: str) -> None:
        self.notes.append(str(text))

    # -- output
    @property
    def path(self) -> Path:
        return self.runs_dir / f"{self.run_id}.json"

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "date": self.date,
            "commit": self.commit,
            "data_version": self.data_version,
            "config": self.config,
            "metrics": self.metrics,
            "notes": self.notes,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        }

    def save(self, overwrite: bool = False) -> Path:
        """Write the JSON file (atomic: temp file, then rename). Returns the path."""
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and not overwrite:
            raise FileExistsError(
                f"{self.path} already exists - every run needs its own ID "
                "(or pass overwrite=True if you are re-running the same ID on purpose)"
            )
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(self.path)
        return self.path

    @classmethod
    def load(cls, path: str | Path) -> dict[str, Any]:
        """Read a saved run back as a plain dict."""
        return json.loads(Path(path).read_text(encoding="utf-8"))

    def to_markdown_row(self, keys: Sequence[str] | None = None, config_keys: Sequence[str] | None = None) -> str:
        """One row for PROJECT.md -> Experiment log:
        | Date | ID | Change / config | Data version | Commit | Metric(s) | Notes |

        keys:        which metrics to show, as 'group.key' or 'key' (default: all, in logged order).
                     A key that was never logged is shown as 'key = n/a' - nothing is made up.
        config_keys: which config entries to show (default: all).
        """
        flat_cfg = _flatten(self.config)
        if config_keys is not None:
            flat_cfg = {k: flat_cfg.get(k, "n/a") for k in config_keys}
        cfg = ", ".join(f"{k}={_fmt_value(v)}" for k, v in flat_cfg.items()) or "n/a"

        flat_metrics = _flatten(self.metrics)
        if keys is not None:
            flat_metrics = {k: flat_metrics.get(k, "n/a") for k in keys}
        met = ", ".join(f"{k} = {_fmt_value(v)}" for k, v in flat_metrics.items()) or "n/a"

        notes = "; ".join(self.notes) or "-"
        cells = [self.date, self.run_id, cfg, self.data_version, f"`{self.commit}`", met, notes]
        return "| " + " | ".join(_md_cell(c) for c in cells) + " |"
