"""export_student_v2 end to end on made-up data (needs litert-torch / ai-edge-torch: skipped where not installed)."""
from __future__ import annotations

import base64
import json

import numpy as np
import pytest


def test_export_split_models_and_fixtures(tmp_path, monkeypatch):
    pytest.importorskip("ai_edge_litert")
    try:
        import litert_torch  # noqa: F401
    except ImportError:
        pytest.importorskip("ai_edge_torch")
    import torch

    from ml.blink import export_student_v2 as ex
    from ml.blink import student_v2 as s2
    from ml.blink import test_teacher3 as tt3

    rng = np.random.default_rng(0)
    tt3.write_split(tmp_path / "mpb", "val", 3, rng)
    net = s2.build_model("base", pretrained=False).eval()
    spec = {"size": "base", "inputs": {"feats": {"standardise": {"mean": [0.0] * 12, "std": [1.0] * 12}}}}
    ck = tmp_path / "ml" / "checkpoints" / "v2.pt"
    ck.parent.mkdir(parents=True)
    torch.save({"state_dict": net.state_dict(), "spec": spec, "size": "base"}, ck)
    cj = tmp_path / "counting.json"
    cj.write_text(json.dumps({"run_id": "c", "results": {"base_soft": {"final_rule": ["peak", 0.7, 1, 2, 2],
                  "metrics": {"recall": 0.6, "precision": 0.6, "event_f1": 0.6, "rate_mae": 5.0, "tracks": 3}},
                              "approved_for_main": {"value": True, "v2": "base_soft"}}}))  # where counting_eval writes it
    meta = ex.main(["--checkpoint", str(ck), "--counting-json", str(cj), "--mpeblink", str(tmp_path / "mpb"),
                    "--out", str(tmp_path / "out"), "--n-check", "6"])
    assert meta["checks"]["ok"] and meta["approved_for_main"] is True
    assert meta["counting_rule"]["threshold"] == 0.7 and meta["counting_rule"]["refractory_frames"] == 2
    par = json.loads((tmp_path / "out" / "blink_v2_parity.json").read_text())
    w = par["windows"][0]
    crops = np.frombuffer(base64.b64decode(w["crops_uint8_b64"]), np.uint8).reshape(w["crops_shape"])
    with torch.no_grad():
        p = float(net(torch.from_numpy(crops[None].astype(np.float32) / 255), torch.tensor([w["feats"]]), torch.tensor([w["avail"]])))
    assert abs(p - w["expected_prob"]) < 1e-4
    fs = par["feature_sequence"]
    assert len(fs["raw"]) == len(fs["expected_feats"]) == len(fs["frames"]) > 0 and len(fs["expected_feats"][0]) == 12
    assert 150 not in fs["frames"] and fs["raw"][40][6] is None  # face-loss gap + a missing iris value
    rows = ex.synthetic_feature_rows(np.random.default_rng(7))
    assert np.allclose(ex.std_features(rows, np.zeros(12, np.float32), np.ones(12, np.float32)), np.asarray(fs["expected_feats"]), atol=1e-5)
    assert "warm_up" in meta and "run_breaks" in meta and meta["raw_inputs"]["order"][0] == "ear_left"
