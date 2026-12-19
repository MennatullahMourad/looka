from ml.quality import fairface_audit as fa


def face(iris_px=10.0, span_px=60.0, w=200, h=200):
    """478 normalised points: iris edges iris_px apart, outer eye corners span_px apart."""
    pts = [(0.5, 0.5)] * 478
    r = iris_px / 2 / w
    for c, (a, b, cc, d) in ((0.4, (469, 470, 471, 472)), (0.6, (474, 475, 476, 477))):
        pts[a] = (c + r, 0.5)
        pts[cc] = (c - r, 0.5)
        pts[b] = (c, 0.5 - iris_px / 2 / h)
        pts[d] = (c, 0.5 + iris_px / 2 / h)
    pts[33] = (0.5 - span_px / 2 / w, 0.5)
    pts[263] = (0.5 + span_px / 2 / w, 0.5)
    return pts


def test_record_from_a_face():
    r = fa.record_from_result(face(10, 60), {"eyeBlinkLeft": 0.1, "eyeBlinkRight": 0.4}, 200, 200)
    assert r["detected"] and r["iris_ok"]
    assert abs(r["iris_ratio"] - 10 / 60) < 1e-9
    assert r["blink"] == 0.4


def test_no_face():
    assert fa.record_from_result(None, None, 200, 200) == {"detected": False, "iris_ok": False, "blink": None, "iris_ratio": None}


def test_metrics_and_groups():
    recs = [fa.record_from_result(face(), {"eyeBlinkLeft": b, "eyeBlinkRight": 0}, 200, 200) for b in (0.1, 0.2, 0.5)]
    recs.append(fa.record_from_result(None, None, 200, 200))
    m = fa.metrics(recs)
    assert m["n"] == 4 and m["detect_rate"] == 0.75
    assert abs(m["closed_rate"] - 1 / 3) < 1e-9
    assert fa.group_of("3-9") == "child_3_9" and fa.group_of("0-2") is None and fa.group_of("40-49") == "adult_20_59"


def test_bootstrap_sees_a_real_difference():
    kid = [fa.record_from_result(None, None, 200, 200)] * 50 + [fa.record_from_result(face(), {}, 200, 200)] * 50
    adult = [fa.record_from_result(face(), {}, 200, 200)] * 100
    d = fa.bootstrap_diff(kid, adult, "detect_rate", reps=200)
    assert abs(d["diff"] + 0.5) < 1e-9 and d["ci95"][1] < 0


def test_sample_by_group_caps_and_skips():
    items = [("3-9", i) for i in range(10)] + [("0-2", 99)] + [("20-29", i) for i in range(3)]
    s = fa.sample_by_group(items, per_group=4)
    assert len(s["child_3_9"]) == 4 and len(s["adult_20_59"]) == 3 and s["teen_10_19"] == []
    s2 = fa.summarize({"child_3_9": [fa.record_from_result(face(), {}, 200, 200)] * 5, "adult_20_59": [fa.record_from_result(face(), {}, 200, 200)] * 5}, reps=50)
    assert "child_3_9" in s2["child_minus_adult"] and "| child_3_9 | 5 |" in fa.table(s2)
