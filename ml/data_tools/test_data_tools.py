"""Tests for ml/data_tools/ on tiny synthetic images in pytest's tmp_path (grey squares, no faces).
No real photo is read, written or moved. Run from the repo root:  python -m pytest ml/data_tools -q
"""
import json
import os

import pytest
from PIL import Image

from ml.data_tools import exif_report as er
from ml.data_tools import make_locked_split as mls
from ml.data_tools import rename_by_plan as rbp


def jpeg(path, when=None, subsec=None, iso=None, exposure=None, focal=None, f35=None, orientation=None,
         size=(40, 30), exif=True):
    """Write a small grey JPEG with the given EXIF tags (tmp_path only)."""
    im = Image.new("RGB", size, (128, 128, 128))
    if not exif:
        im.save(path, "JPEG")
        return path
    ex = Image.Exif()
    ex[0x0110] = "Test Phone"
    if orientation:
        ex[0x0112] = orientation
    sub = ex.get_ifd(0x8769)
    for tag, v in ((0x9003, when), (0x9291, subsec), (0x8827, iso), (0x829A, exposure),
                   (0x920A, focal), (0xA405, f35)):
        if v is not None:
            sub[tag] = v
    im.save(path, "JPEG", exif=ex)
    return path


def plan(tmp_path, names):
    p = tmp_path / "plan.txt"
    p.write_text("# comment\n\n" + "\n".join(names) + "\n", encoding="utf-8")
    return str(p)


def folder_with_three(tmp_path):
    d = tmp_path / "photos"
    d.mkdir()
    # file names deliberately NOT in capture order
    jpeg(d / "20261125_100003.jpg", when="2026:11:25 10:00:03")
    jpeg(d / "20261125_100001.jpg", when="2026:11:25 10:00:01")
    jpeg(d / "IMG_B.JPG", when="2026:11:25 10:00:02")
    return d


# ---------- rename_by_plan ----------

def test_rename_dry_run_by_default_changes_nothing(tmp_path, capsys):
    d = folder_with_three(tmp_path)
    before = sorted(os.listdir(d))
    assert rbp.main([str(d), plan(tmp_path, ["d20_01", "d20_02", "d25_01"])]) == 0
    out = capsys.readouterr().out
    assert sorted(os.listdir(d)) == before
    assert "DRY RUN" in out
    assert "20261125_100001.jpg  ->  d20_01.jpg" in out
    assert "IMG_B.JPG  ->  d20_02.JPG" in out          # own extension kept
    assert "20261125_100003.jpg  ->  d25_01.jpg" in out


def test_rename_apply_renames_in_exif_order(tmp_path):
    d = folder_with_three(tmp_path)
    assert rbp.main([str(d), plan(tmp_path, ["d20_01", "d20_02", "d25_01"]), "--apply"]) == 0
    assert sorted(os.listdir(d)) == ["d20_01.jpg", "d20_02.JPG", "d25_01.jpg"]


@pytest.mark.parametrize("names", [["d20_01", "d20_02"], ["d20_01", "d20_02", "d25_01", "d25_02"]])
def test_rename_refuses_when_count_differs(tmp_path, capsys, names):
    d = folder_with_three(tmp_path)
    before = sorted(os.listdir(d))
    assert rbp.main([str(d), plan(tmp_path, names), "--apply"]) == 2
    assert "REFUSED" in capsys.readouterr().out
    assert sorted(os.listdir(d)) == before


def test_rename_refuses_without_exif_time_unless_mtime(tmp_path, capsys):
    d = tmp_path / "wa"
    d.mkdir()
    jpeg(d / "a.jpeg", exif=False)
    jpeg(d / "b.jpeg", exif=False)
    os.utime(d / "a.jpeg", (2_000_000_000, 2_000_000_100))
    os.utime(d / "b.jpeg", (2_000_000_000, 2_000_000_050))
    p = plan(tmp_path, ["d20_01", "d20_02"])
    assert rbp.main([str(d), p, "--apply"]) == 2
    assert "no EXIF capture time" in capsys.readouterr().out
    assert rbp.main([str(d), p, "--order", "mtime", "--apply"]) == 0
    assert os.path.exists(d / "d20_01.jpeg") and os.path.exists(d / "d20_02.jpeg")
    # b had the earlier mtime -> b became d20_01
    assert os.path.getmtime(d / "d20_01.jpeg") == 2_000_000_050


def test_rename_ties_warn_and_block_apply(tmp_path, capsys):
    d = tmp_path / "tie"
    d.mkdir()
    jpeg(d / "x.jpg", when="2026:11:25 10:00:01")
    jpeg(d / "y.jpg", when="2026:11:25 10:00:01")
    p = plan(tmp_path, ["d20_01", "d20_02"])
    assert rbp.main([str(d), p]) == 0
    assert "WARNING: same exif time" in capsys.readouterr().out
    assert rbp.main([str(d), p, "--apply"]) == 2
    assert sorted(os.listdir(d)) == ["x.jpg", "y.jpg"]
    assert rbp.main([str(d), p, "--apply", "--allow-ties"]) == 0
    assert sorted(os.listdir(d)) == ["d20_01.jpg", "d20_02.jpg"]


def test_rename_subsec_breaks_same_second(tmp_path):
    d = tmp_path / "ss"
    d.mkdir()
    jpeg(d / "a.jpg", when="2026:11:25 10:00:01", subsec="900")
    jpeg(d / "b.jpg", when="2026:11:25 10:00:01", subsec="100")
    pairs, ties = rbp.make_plan(str(d), ["d20_01", "d20_02"], rbp.capture_times(str(d), ["a.jpg", "b.jpg"], "exif"))
    assert pairs == [("b.jpg", "d20_01.jpg"), ("a.jpg", "d20_02.jpg")] and ties == []


def test_rename_refuses_existing_target(tmp_path, capsys):
    d = folder_with_three(tmp_path)
    (d / "notes.txt").write_text("x")
    # a LATER photo already carries the name the earliest photo should get -> clash, refuse
    jpeg(d / "d20_01.jpg", when="2026:11:25 11:00:00")
    before = sorted(os.listdir(d))
    assert rbp.main([str(d), plan(tmp_path, ["d20_01", "d20_02", "d25_01", "d25_02"]), "--apply"]) == 2
    assert "already exist" in capsys.readouterr().out
    assert sorted(os.listdir(d)) == before


def test_rename_photo_already_at_its_planned_name_is_left_as_is(tmp_path):
    d = folder_with_three(tmp_path)
    jpeg(d / "d20_01.jpg", when="2026:11:25 09:00:00")   # earliest, already named right
    assert rbp.main([str(d), plan(tmp_path, ["d20_01", "d20_02", "d25_01", "d25_02"]), "--apply"]) == 0
    assert sorted(os.listdir(d)) == ["d20_01.jpg", "d20_02.jpg", "d25_01.JPG", "d25_02.jpg"]


@pytest.mark.parametrize("names", [["d20_01", "d20_01"], ["D20_01", "d20_01"], ["../x", "d20_02"], ["a/b", "c"]])
def test_rename_refuses_bad_plans(tmp_path, names):
    with pytest.raises(rbp.PlanError):
        rbp.read_plan(plan(tmp_path, names))


def test_rename_ignores_non_photos(tmp_path, capsys):
    d = folder_with_three(tmp_path)
    (d / "notes.txt").write_text("x")
    assert rbp.main([str(d), plan(tmp_path, ["d20_01", "d20_02", "d25_01"]), "--apply"]) == 0
    assert "notes.txt" in os.listdir(d)
    assert "left alone" in capsys.readouterr().out


# ---------- exif_report ----------

def test_exif_report_numbers_and_flags(tmp_path, capsys):
    d = tmp_path / "e"
    d.mkdir()
    jpeg(d / "a.jpg", iso=200, exposure=0.01, focal=3.3, f35=31, orientation=6, size=(40, 30),
         when="2026:11:25 10:00:01")
    jpeg(d / "b.jpeg", exif=False)
    jpeg(d / "c.jpg")                                # EXIF with model only
    r = er.read_exif(str(d / "a.jpg"))
    assert (r["width"], r["height"]) == (30, 40)      # orientation 6 -> shown rotated
    assert (r["iso"], r["exposure_s"], r["focal_mm"], r["focal35_mm"]) == (200, 0.01, 3.3, 31)
    assert r["flag"] == ""
    assert er.read_exif(str(d / "b.jpeg"))["flag"] == "NO_EXIF"
    assert er.read_exif(str(d / "c.jpg"))["flag"] == "NO_CAMERA_EXIF"
    files_before = sorted(os.listdir(d))
    assert er.main([str(d)]) == 0
    out = capsys.readouterr().out
    assert "1/100 (0.0100)" in out and "3 photo(s), 2 flagged" in out
    assert sorted(os.listdir(d)) == files_before      # nothing written


def test_exif_report_recursive(tmp_path, capsys):
    (tmp_path / "ok").mkdir()
    jpeg(tmp_path / "ok" / "x.jpg", exif=False)
    assert er.main([str(tmp_path)]) == 1             # no photo at the top level
    assert er.main([str(tmp_path), "--recursive"]) == 0
    assert os.path.join("ok", "x.jpg") in capsys.readouterr().out


# ---------- make_locked_split ----------

def person_dir(tmp_path, name="sister_s2", n=(15, 12, 10)):
    d = tmp_path / name
    for label, k in zip(mls.CLASSES, n):
        (d / label).mkdir(parents=True)
        for i in range(k):
            (d / label / f"d30_{i + 1:02d}.jpg").write_bytes(b"x")   # names only matter
    return d


def test_locked_split_10_per_class_names_only(tmp_path):
    m = tmp_path / "split.json"
    status, entry = mls.lock(str(person_dir(tmp_path)), str(m))
    assert status == "written"
    data = json.loads(m.read_text(encoding="utf-8"))
    assert data["seed"] == 0 and data["n_per_class"] == 10
    locked = data["sets"]["sister_s2"]["locked"]
    assert {k: len(v) for k, v in locked.items()} == {"ok": 10, "dark": 10, "blurry": 10}
    assert all("/" not in f and "\\" not in f for v in locked.values() for f in v)   # file names only
    assert data["sets"]["sister_s2"]["pool_size"] == {"ok": 15, "dark": 12, "blurry": 10}


def test_locked_split_is_deterministic_and_matches_seed_0(tmp_path):
    files = [f"d30_{i:02d}.jpg" for i in range(1, 16)]
    import random
    expect = sorted(random.Random(0).sample(sorted(files), 10))
    got = mls.pick_locked({"ok": files[::-1], "dark": files, "blurry": files})   # input order ignored
    assert got["ok"] == got["dark"] == expect


def test_locked_split_rerun_same_is_noop_and_changed_folder_refuses(tmp_path):
    m = tmp_path / "split.json"
    d = person_dir(tmp_path)
    mls.lock(str(d), str(m))
    text = m.read_text(encoding="utf-8")
    assert mls.lock(str(d), str(m))[0] == "already locked"
    assert m.read_text(encoding="utf-8") == text
    for i in range(16, 30):                       # more ok photos -> a different draw
        (d / "ok" / f"d30_{i:02d}.jpg").write_bytes(b"x")
    with pytest.raises(mls.SplitError, match="already locked"):
        mls.lock(str(d), str(m))
    assert m.read_text(encoding="utf-8") == text


def test_locked_split_refuses_too_few_and_writes_nothing(tmp_path):
    m = tmp_path / "split.json"
    with pytest.raises(mls.SplitError, match="at least 10"):
        mls.lock(str(person_dir(tmp_path, n=(5, 5, 5))), str(m))   # quality-002 brother size
    assert not m.exists()


def test_locked_split_dry_run_and_second_person(tmp_path):
    m = tmp_path / "split.json"
    p1 = person_dir(tmp_path, "p1")
    assert mls.lock(str(p1), str(m), write=False)[0] == "dry run"
    assert not m.exists()
    mls.lock(str(p1), str(m))
    mls.lock(str(person_dir(tmp_path, "p2")), str(m))
    assert sorted(json.loads(m.read_text(encoding="utf-8"))["sets"]) == ["p1", "p2"]


def test_locked_files_reader(tmp_path):
    m = tmp_path / "split.json"
    assert mls.locked_files(str(m), "sister_s2") is None
    mls.lock(str(person_dir(tmp_path)), str(m))
    lf = mls.locked_files(str(m), "sister_s2")
    assert set(lf) == set(mls.CLASSES) and all(len(v) == 10 for v in lf.values())
    assert mls.locked_files(str(m), "other") is None


# ---------- explore_face_blur reads only non-locked files ----------

def test_explore_face_blur_skips_locked_by_default(tmp_path):
    efb = pytest.importorskip("ml.quality.explore_face_blur")   # needs cv2
    m = tmp_path / "split.json"
    d = person_dir(tmp_path)
    mls.lock(str(d), str(m))
    locked = mls.locked_files(str(m), "sister_s2")
    chosen, skipped = efb.select_files(str(d), locked)
    assert skipped == {"ok": 10, "dark": 10, "blurry": 10}
    assert {k: len(v) for k, v in chosen.items()} == {"ok": 5, "dark": 2, "blurry": 0}
    assert not any(os.path.basename(p) in locked[k] for k, v in chosen.items() for p in v)
    chosen_all, skipped_all = efb.select_files(str(d), locked, include_locked=True)
    assert {k: len(v) for k, v in chosen_all.items()} == {"ok": 15, "dark": 12, "blurry": 10}
    assert skipped_all == {"ok": 0, "dark": 0, "blurry": 0}


def test_explore_face_blur_include_locked_warns(tmp_path, capsys, monkeypatch):
    efb = pytest.importorskip("ml.quality.explore_face_blur")
    d = tmp_path / "empty"
    for label in efb.LABELS:
        (d / label).mkdir(parents=True)
    m = tmp_path / "split.json"
    efb.main(["--model", "unused", "--photos", str(d), "--split", str(m), "--include-locked"])
    cap = capsys.readouterr()
    assert "WARNING: --include-locked" in cap.out and "WARNING: --include-locked" in cap.err


def test_explore_face_blur_no_entry_reads_all(tmp_path, capsys):
    efb = pytest.importorskip("ml.quality.explore_face_blur")
    d = tmp_path / "brother"
    for label in efb.LABELS:
        (d / label).mkdir(parents=True)
    efb.main(["--model", "unused", "--photos", str(d), "--split", str(tmp_path / "none.json")])
    assert "no locked split for 'brother'" in capsys.readouterr().out
