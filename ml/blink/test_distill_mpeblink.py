"""T2 distillation on SYNTHETIC clips in the Colab format (no MPEblink). Smoke + loss checks."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ml.blink import distill_mpeblink as d  # noqa: E402
from ml.blink.test_train_mpeblink import _clip_file  # noqa: E402


@pytest.fixture
def frames(tmp_path):
    rng = np.random.default_rng(0)
    for split, n in (("train", 3), ("val", 2)):
        p = tmp_path / "frames" / split
        p.mkdir(parents=True)
        for c in range(n):
            _clip_file(p / f"{c + 1}.npz", rng)
    return tmp_path / "frames"


def test_models_have_the_right_shapes():
    x = torch.zeros(4, 10, 36, 60)
    for spec in (d.TEACHERS["wide"], d.TEACHERS["resnet"], d.STUDENT):
        assert d.make_model(spec)(x).shape == (4,)
    assert d.make_model(d.TEACHERS["longctx"])(torch.zeros(2, 18, 36, 60)).shape == (2,)
    # the student is the phone model: same size as mpb-cnn-k5-001
    assert sum(p.numel() for p in d.make_model(d.STUDENT).parameters()) == 24769


def test_kd_loss_alpha0_is_the_hard_loss_and_soft_part_is_smallest_at_the_teacher():
    y = torch.tensor([0.0, 1.0, 0.0])
    logit = torch.tensor([-2.0, 1.0, 0.5])
    hard = d.kd_loss(logit, y, None, pos_weight=4.0, alpha=0.0, temp=2.0)
    assert torch.isclose(d.kd_loss(logit, y, torch.tensor([3.0, 3.0, 3.0]), pos_weight=4.0, alpha=0.0, temp=2.0), hard)
    off = float(np.log(4.0))
    teacher = torch.tensor([-1.0, 2.0, 0.0])
    at_teacher = d.kd_loss(teacher + off, y, teacher, pos_weight=4.0, alpha=1.0, temp=2.0)
    away = d.kd_loss(teacher + off + 1.5, y, teacher, pos_weight=4.0, alpha=1.0, temp=2.0)
    assert at_teacher < away


def test_teachers_then_student_smoke(frames, tmp_path):
    common = ["--frames", str(frames), "--epochs", "1", "--batch", "64", "--out-dir", str(tmp_path / "out"), "--runs-dir", str(tmp_path / "runs")]
    res = d.main(["teachers", "--run-id", "t2-smoke", "--only", "wide", "longctx", *common])
    assert set(res) == {"wide", "longctx", "ensemble"}
    f = tmp_path / "out" / "t2_teachers_t2-smoke.npz"
    with np.load(f) as z:
        assert z["ensemble_train"].shape == (int(z["train_n"][0]),)
    s = d.main(["student", "--run-id", "t2-s-smoke", "--teachers", str(f), "--alpha", "0.7", "--seeds", "0", "1", *common])
    assert len(s["per_seed"]) == 2 and 0.0 <= s["pr_auc_mean"] <= 1.0
    assert (tmp_path / "out" / "t2-s-smoke-seed1.pt").exists()
    # the scores file feeds T3
    from ml.blink import calibrate

    r = calibrate.main(["--scores", str(tmp_path / "out" / "cnn_scores_t2-s-smoke-seed0.npz")])
    assert set(r) == {"A->B", "B->A"}
    with pytest.raises(FileExistsError):
        d.main(["student", "--run-id", "t2-s-smoke", "--teachers", str(f), *common])


def test_resume_skips_finished_teachers_and_seeds(frames, tmp_path, capsys):
    common = ["--frames", str(frames), "--epochs", "1", "--batch", "64", "--out-dir", str(tmp_path / "out"), "--runs-dir", str(tmp_path / "runs")]
    d.main(["teachers", "--run-id", "t2-r", "--only", "wide", *common])
    assert (tmp_path / "out" / "t2_teacher_t2-r_wide.npz").exists()
    capsys.readouterr()
    d.main(["teachers", "--run-id", "t2-r", "--only", "wide", "longctx", "--resume", *common])
    out = capsys.readouterr().out
    assert "teacher wide: already done" in out and "teacher longctx: {" in out
    f = str(tmp_path / "out" / "t2_teachers_t2-r.npz")
    d.main(["student", "--run-id", "t2-rs", "--teachers", f, "--seeds", "0", *common])
    capsys.readouterr()
    s = d.main(["student", "--run-id", "t2-rs", "--teachers", f, "--seeds", "0", "1", "--resume", *common])
    assert "student seed 0: already done" in capsys.readouterr().out
    assert len(s["per_seed"]) == 2


def test_student_with_9_frames(frames, tmp_path):
    common = ["--frames", str(frames), "--epochs", "1", "--batch", "64", "--out-dir", str(tmp_path / "out"), "--runs-dir", str(tmp_path / "runs")]
    d.main(["teachers", "--run-id", "t2-k", "--only", "longctx", *common])
    assert (tmp_path / "out" / "t2_teacher_t2-k_longctx.pt").exists()  # tiny teachers keep their weights
    s = d.main(["student", "--run-id", "t2-s-k9", "--teachers", str(tmp_path / "out" / "t2_teachers_t2-k.npz"), "--student-k", "9", *common])
    ck = torch.load(tmp_path / "out" / "t2-s-k9-seed0.pt")
    assert ck["temporal"] == 9 and ck["in_ch"] == 18 and 0.0 <= s["pr_auc_mean"] <= 1.0
