"""teacher2 on made-up rows (no real data, no ImageNet download)."""
from __future__ import annotations

import numpy as np
import pytest

from ml.blink import teacher2 as t2


def rows(n_clips=4, n=50, gap_at=20):
    parts = []
    for c in range(n_clips):
        f = np.arange(n)
        f[gap_at:] += 5  # a gap -> two runs per clip
        y = np.zeros(n, np.uint8)
        y[10:13] = 1
        y[35:38] = 1
        parts.append({"clip": np.full(n, f"rtbene/s{c:03d}"), "person": np.zeros(n, np.int16), "frame": f, "blink": y,
                      "left60": np.zeros((n, 36, 60), np.uint8), "right60": np.zeros((n, 36, 60), np.uint8)})
    return t2.concat_rows(parts)


def test_chunks_stay_inside_runs():
    r = rows()
    ch = t2.chunks(r, length=16, stride=8)
    bounds = t2.run_bounds(r)
    assert len(bounds) == 8
    for s, n in ch:
        assert any(a <= s and s + n <= b for a, b in bounds)
    covered = np.zeros(len(r["frame"]), bool)
    for s, n in ch:
        covered[s:s + n] = True
    assert covered.all()


def test_two_fold_threshold_never_uses_same_group():
    r = rows()
    score = r["blink"].astype(float) + np.random.default_rng(0).normal(0, 0.05, len(r["blink"]))
    res = t2.two_fold_eval(r, score)
    assert len(res["threshold"]) == 2 and res["pr_auc"] > 0.99 and res["event_f1"] > 0.99


@pytest.mark.parametrize("select", ["last", "best"])
def test_select_last_keeps_final_epoch_weights(monkeypatch, select):
    torch = pytest.importorskip("torch")
    from torch import nn

    class Tiny(nn.Module):  # stands in for the ResNet18 model: mean brightness per eye -> logit
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(2, 1)

        def forward(self, x):
            return self.lin(x.float().mean(dim=(3, 4)) / 255.0).squeeze(-1)

    made = []
    monkeypatch.setattr(t2, "build_model", lambda pretrained=True: made.append(Tiny()) or made[-1])
    r = rows()
    rng = np.random.default_rng(0)
    r["left60"] = rng.integers(0, 256, r["left60"].shape, dtype=np.uint8)
    r["right60"] = rng.integers(0, 256, r["right60"].shape, dtype=np.uint8)
    snaps = []  # weights after each epoch (log is called once per epoch, after validation)
    log = lambda *a: snaps.append({k: v.clone() for k, v in made[-1].state_dict().items()})  # noqa: E731
    model, hist = t2.train(r, {"val": r}, epochs=2, lr=0.5, batch=4, seed=0, dev=torch.device("cpu"), select=select, log=log)
    assert len(hist) == 2 and len(snaps) == 3  # 1 "train rows" line + 2 epoch lines
    assert any(not torch.equal(snaps[1][k], snaps[2][k]) for k in snaps[2])  # weights moved in epoch 2
    want = snaps[2] if select == "last" else snaps[1 + int(np.argmax([h["pr_auc_val"] for h in hist]))]
    assert all(torch.equal(model.state_dict()[k], want[k]) for k in want)


def test_model_forward_shape():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    model = t2.build_model(pretrained=False).eval()
    x = torch.zeros(2, 9, 2, 36, 60, dtype=torch.uint8)
    assert model(x).shape == (2, 9)
