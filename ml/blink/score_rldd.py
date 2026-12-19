"""Teacher scores on UTA-RLDD (no human labels): first step of the RLDD pseudo-labels (AI plan, week 2).

For every RLDD v2 clip (ml/data/processed/rldd_v2/all/*.npz, face-found rows only) this writes one file
ml/data/processed/rldd_v2/scores/<clip>.npz with, per 15 fps row:
  slot, person          where the row is
  p_t2, p_t3            teacher 2 (eye patches 36x60) and teacher 3 (MediaPipe features) blink probability
  look_down, iris_v     reading-filter inputs, mean of both eyes (blink_features.reading_filter_inputs)
Nothing here is a label yet: calibration, agreement and the reading filter come next. Test splits are not involved
(RLDD has none here). Only checkpoints made by this repo (ml/checkpoints/*.pt) are loaded.

    python -u -m ml.blink.score_rldd --t2 ml/checkpoints/teacher2-002.pt --t3 ml/checkpoints/teacher3-001.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ml.blink import teacher2 as t2
from ml.blink import teacher3 as t3
from ml.common import blink_features as bf

ROOT = Path(__file__).resolve().parents[2]
KEYS = ("slot", "person", "blink", "left60", "right60", *t3.RAW, "look_down_left", "look_down_right", "iris_v_left", "iris_v_right")


def load_clip(path: Path) -> dict[str, np.ndarray]:
    """Face-found rows of one RLDD v2 file, sorted by (person, slot); `frame` = the 15 fps slot."""
    with np.load(path) as z:
        missing = [k for k in KEYS if k not in z.files]
        if missing:
            raise SystemExit(f"{path.name} has no {missing}: not an RLDD v2 file with 60x36 crops")
        ok = z["status"] == 0
        rows = {k: z[k][ok] for k in KEYS}
    rows["frame"] = rows.pop("slot").astype(np.int64)
    rows["clip"] = np.full(len(rows["frame"]), f"all/{path.stem}")
    order = np.lexsort((rows["frame"], rows["person"]))
    return {k: v[order] for k, v in rows.items()}


def load_ckpt(path: Path, dev):
    import torch

    path = path.resolve()
    if (ROOT / "ml" / "checkpoints") not in path.parents:
        raise SystemExit(f"{path} is not in ml/checkpoints: only checkpoints made by this repo are loaded")
    return torch.load(path, map_location=dev, weights_only=False)  # our own files (they hold numpy mu/sd)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rldd", type=Path, default=ROOT / "ml" / "data" / "processed" / "rldd_v2")
    ap.add_argument("--t2", type=Path, required=True)
    ap.add_argument("--t3", type=Path, required=True)
    ap.add_argument("--commit", default="uncommitted")
    ap.add_argument("--max-clips", type=int, default=None, help="smoke runs only")
    a = ap.parse_args(argv)
    dev = t2.device()

    m2 = t2.build_model(pretrained=False).to(dev)
    m2.load_state_dict(load_ckpt(a.t2, dev)["state_dict"])
    c3 = load_ckpt(a.t3, dev)
    m3 = t3.build_model(len(c3["features"])).to(dev)
    m3.load_state_dict(c3["state_dict"])
    mu, sd = np.asarray(c3["mu"], np.float32), np.asarray(c3["sd"], np.float32)

    files = sorted(p for p in (a.rldd / "all").glob("*.npz") if not p.name.endswith(".part.npz"))[:a.max_clips]
    if not files:
        raise SystemExit(f"no RLDD files in {a.rldd / 'all'}")
    out_dir = a.rldd / "scores"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for f in files:
        rows = load_clip(f)
        if not len(rows["frame"]):
            print(f"{f.stem}: no face-found rows, skipped", flush=True)
            continue
        p2 = t2.predict(m2, rows, dev)
        p3 = t3.predict(m3, t3.normalise(t3.raw_features(rows), mu, sd), rows, dev)
        ld, iv = bf.reading_filter_inputs(rows)
        np.savez_compressed(out_dir / f"{f.stem}.npz", slot=rows["frame"].astype(np.int32), person=rows["person"],
                            p_t2=p2.astype(np.float32), p_t3=p3.astype(np.float32),
                            look_down=ld.astype(np.float32), iris_v=iv.astype(np.float32))
        agree = float(np.mean((p2 > 0.5) == (p3 > 0.5)))
        s = {"clip": f.stem, "rows": int(len(p2)), "t2_>0.5_%": round(100 * float(np.mean(p2 > 0.5)), 2),
             "t3_>0.5_%": round(100 * float(np.mean(p3 > 0.5)), 2), "agree_at_0.5_%": round(100 * agree, 2)}
        summary.append(s)
        print(s, flush=True)
    tot = sum(s["rows"] for s in summary)
    w = lambda k: sum(s[k] * s["rows"] for s in summary) / max(tot, 1)  # noqa: E731
    overall = {"clips": len(summary), "rows": tot, "t2_>0.5_%": round(w("t2_>0.5_%"), 2),
               "t3_>0.5_%": round(w("t3_>0.5_%"), 2), "agree_at_0.5_%": round(w("agree_at_0.5_%"), 2)}
    print("OVERALL", overall)
    meta = {"t2": str(a.t2), "t3": str(a.t3), "commit": a.commit, "overall": overall, "clips": summary}
    (out_dir / "scores_meta.json").write_text(json.dumps(meta, indent=1))
    return meta


if __name__ == "__main__":
    main()
