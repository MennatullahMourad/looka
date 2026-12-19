import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import make_audio_gemini as m  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def batches_in_tmp(tmp_path, monkeypatch):
    """Saved raw batches go to the test's temp folder, never to the real stories/tools/_batches/."""
    folder = tmp_path / "_batches"
    monkeypatch.setattr(m, "BATCH_DIR", folder)
    return folder


def fake_synth(calls):
    def synth(turns):
        assert len({v.name for _, v in turns}) <= 2
        calls.extend((text, v.name, v.style) for text, v in turns)
        synth.n = getattr(synth, "n", 0) + 1
        return m.silence(0.2)  # 0.2 s of PCM
    return synth


def story(tmp_path):
    s = {"id": "t", "pages": [
        {"lines": [{"who": "narrator", "text": "كان يا ما كان"}, {"who": "looka", "text": "«أهلاً!»"}]},
        {"lines": [{"who": "looka", "text": "«بص»", "textGirl": "«بصّي»"}]},
    ]}
    (tmp_path / "story.json").write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    return tmp_path


def test_cast_has_every_role_and_the_child_sounds_like_looka():
    # names come from CAST, so changing a voice never breaks the tests
    for role in ("narrator", "looka", "grandma", "child"):
        assert m.CAST[role].name and m.CAST[role].style
    assert m.CAST["child"].name == m.CAST["looka"].name  # decision 2026-11-23: the child voice follows Looka's


def test_story_pages_voices_styles_and_girl(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "load_pronounce", lambda: {})  # independent of the real pronounce.json (it grows)
    calls = []
    made = m.make_story(story(tmp_path), fake_synth(calls))
    assert made == ["audio/page-01.mp3", "audio/page-02.mp3", "audio/page-02-girl.mp3"]
    assert calls[0][:2] == ("كان يا ما كان", m.CAST["narrator"].name) and calls[1][:2] == ("أهلاً!", m.CAST["looka"].name)
    assert "Cairene" in calls[0][2]
    assert calls[-1][0] == "بصّي"
    out = json.loads((tmp_path / "story.json").read_text(encoding="utf-8"))
    assert out["pages"][1]["audioGirl"] == "audio/page-02-girl.mp3"
    head = (tmp_path / "audio/page-01.mp3").read_bytes()
    assert head[:3] == b"ID3" or head[0] == 0xFF  # MP3 frame sync
    # second run keeps files; --only limits pages
    assert m.make_story(tmp_path, fake_synth([])) == []
    assert m.make_story(tmp_path, fake_synth([]), only={1}, force=True) == ["audio/page-01.mp3"]


def test_quota_stops_cleanly_and_keeps_progress(tmp_path):
    n = {"k": 0}

    def synth(turns):
        n["k"] += 1
        if n["k"] > 2:
            raise m.QuotaExceeded("429")
        return m.silence(0.1)

    made = m.make_story(story(tmp_path), synth)
    assert made == ["audio/page-01.mp3", "audio/page-02.mp3"]  # one call per page now, then 429 on the girl page
    out = json.loads((tmp_path / "story.json").read_text(encoding="utf-8"))
    assert out["pages"][1]["audio"] == "audio/page-02.mp3" and "audioGirl" not in out["pages"][1]


def test_join_adds_gap():
    assert len(m.join_lines([b"ab", b"cd"])) == 4 + len(m.silence(m.GAP_S))


def test_voice_lines(tmp_path):
    lines = tmp_path / "lines.json"
    lines.write_text(json.dumps({"lines": {"too_close": "إنت قريب!", "too_close_girl": "إنتي قريبة!", "rest_done": "برافو"}}, ensure_ascii=False), encoding="utf-8")
    calls = []
    made = m.make_voice_lines(lines, fake_synth(calls), only={"too_close"})
    assert sorted(made) == ["too_close.mp3", "too_close_girl.mp3"]
    # alerts = Looka speaking: exactly her CAST voice and style (same as in the story)
    assert all(c[1] == m.CAST["looka"].name and c[2] == m.CAST["looka"].style for c in calls)
    assert not hasattr(m, "ALERT_STYLE")


def test_pronunciation_map_whole_words_only():
    fake = {"عينيكي": "عِنِيكِي", "قمر": "قَمَر"}
    assert m.speakable("«إن عينيكي غالية»", fake) == "إن عِنِيكِي غالية"
    assert m.speakable("القمر والقمرين", fake) == "القمر والقمرين"  # part of a longer word: unchanged
    assert m.speakable("قمر، قمر!", fake) == "قَمَر، قَمَر!"
    assert m.speakable("مفيش حاجة هنا", {}) == "مفيش حاجة هنا"


def test_pronounce_diacritics_are_part_of_the_word():
    table = {"بص": "بُصّ", "راحت": "رَاحِتْ", "راحتك": "رَاحْتَك"}
    # «بص» must not match inside «بصّت» (the shadda belongs to the word): no «بُصّّت» with a double shadda
    assert m.speakable("لوكا بصّت على السحاب", table) == "لوكا بصّت على السحاب"
    assert m.speakable("بص بعيد", table) == "بُصّ بعيد"
    # «راحت» must not match inside «راحتَك» (a fatha follows): no mixed / doubled vowels
    assert m.speakable("خدت راحتَك؟", table) == "خدت راحتَك؟"
    assert m.speakable("خدت راحتك؟", table) == "خدت رَاحْتَك؟"  # the whole word still gets its own entry
    # one pass: an output is never matched again by a shorter entry
    assert m.speakable("بصّي", {"بصّي": "بُصِّي", "بص": "بُصّ"}) == "بُصِّي"


def test_page1_settings_page_by_page_one_request_per_page_and_dry_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(m, "load_pronounce", lambda: {})
    calls = []
    m.make_story(story(tmp_path), fake_synth(calls), page1=True, dry_run=True)
    out = capsys.readouterr().out
    assert calls == [] and "DRY RUN: 3 request(s)" in out  # page 1, page 2, page 2 girl; no call
    assert "multi-speaker" in out and "temperature 1.0" in out
    made = m.make_story(tmp_path, fake_synth(calls), page1=True)
    assert len(made) == 3
    narrator = [c for c in calls if c[1] == m.CAST["narrator"].name]
    assert narrator and all(c[2] == m.NARRATOR_PAGE1_STYLE for c in narrator)  # page-1 narrator style
    looka = [c for c in calls if c[1] == m.CAST["looka"].name]
    assert looka and all(c[2] == m.CAST["looka"].style for c in looka)  # Looka keeps her agreed style
    assert m.page1_voice("grandma") == m.Voice("Hali", m.CAST["grandma"].style, 1.0)


def test_moon_style_matches_the_moon_manifest_and_runs_page_by_page(tmp_path, monkeypatch, capsys):
    man = json.loads((ROOT / "assets/stories/dadd-moon/audio/manifest.json").read_text(encoding="utf-8"))
    assert m.MOON_NARRATOR_STYLE == man["cast"]["narrator"]["style"]  # word for word as recorded on 2026-11-23
    assert m.MOON_TEMPERATURE == man["temperature"] and m.CAST["narrator"].name == man["cast"]["narrator"]["voice"]
    monkeypatch.setattr(m, "load_pronounce", lambda: {})
    calls = []
    m.make_story(story(tmp_path), fake_synth(calls), moon=True, dry_run=True)
    out = capsys.readouterr().out
    assert calls == [] and "narrator style (moon):" in out and "temperature 0.7" in out
    m.make_story(tmp_path, fake_synth(calls), moon=True)
    narrator = [c for c in calls if c[1] == "Cleo"]
    assert narrator and all(c[2] == m.MOON_NARRATOR_STYLE for c in narrator)  # no pause hint page by page
    assert m.moon_voice("looka") == m.Voice("Tari", m.CAST["looka"].style, 0.7)


def test_pronounce_allows_a_one_letter_prefix():
    table = {"رمشت": "رَمَشِتْ", "عينيك": "عِنِيك", "لعينيك": "لِعِنِيك"}
    assert m.speakable("لوكا ورمشت بعينيها", table) == "لوكا ورَمَشِتْ بعينيها"  # «و» + the «رمشت» rule, no shadda
    for pre in "وفبل":
        assert m.speakable(f"{pre}رمشت", table) == f"{pre}رَمَشِتْ"
    assert m.speakable("لعينيك", table) == "لِعِنِيك"  # its own entry wins over «ل» + «عينيك»
    assert m.speakable("ورمشتي", table) == "ورمشتي"  # still whole words only
    assert m.speakable("كرمشت", table) == "كرمشت"  # «ك» is not one of the prefixes


def test_real_pronounce_file_has_no_doubled_marks_on_story_and_alert_lines():
    import re
    texts = []
    for story in ("looka-origin", "dadd-louis-braille"):
        d = json.loads((ROOT / "assets/stories" / story / "story.json").read_text(encoding="utf-8"))
        texts += [t for p in d["pages"] for ln in p["lines"] for t in (ln["text"], ln.get("textGirl", ""))]
    texts += json.loads((ROOT / "assets/voice/lines.json").read_text(encoding="utf-8"))["lines"].values()
    vowels = "ًٌٍَُِْ"
    for t in texts:
        for run in re.findall("[ً-ْ]{2,}", m.speakable(t)):
            assert run.count("ّ") <= 1 and sum(c in vowels for c in run) <= 1, (t, run)
    assert m.speakable("لوكا بصّت على السحاب") == "لوكا بُصّت على السحاب"  # Menna's «بص» -> «بُصّ» intent kept


def test_real_pronounce_file_loads():
    p = m.load_pronounce()
    assert p.get("عينيكي") == "عِنِيكِي" and p.get("استراحة") == "اِسْتِرَاحَة"


def test_each_character_always_gets_its_one_fixed_style(tmp_path):
    s = {"id": "t", "pages": [
        {"lines": [{"who": "narrator", "text": "١"}, {"who": "looka", "text": "٢"}, {"who": "grandma", "text": "٣"}]},
        {"lines": [{"who": "grandma", "text": "٤"}, {"who": "looka", "text": "٥"}, {"who": "child", "text": "٦"}]},
        {"lines": [{"who": "looka", "text": "٧"}, {"who": "narrator", "text": "٨"}]},
    ]}
    (tmp_path / "story.json").write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    seen = []

    def synth(turns):
        seen.extend(turns)
        return m.silence(0.1)

    m.make_story(tmp_path, synth)
    who_of = {line["text"]: line["who"] for p in s["pages"] for line in p["lines"]}
    by_role: dict[str, set[str]] = {}
    for text, v in seen:
        by_role.setdefault(who_of[text], set()).add(v.style)
    for role, styles in by_role.items():
        assert styles == {m.CAST[role].style}, role  # one identical style string per character
    assert set(by_role) == {"narrator", "looka", "grandma", "child"}


def test_429_rule_1_per_day_in_quota_id_or_metric_is_daily():
    # even with a short retryDelay, a per-day quota id wins
    assert m.classify_429("429 {'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier'}, {'retryDelay': '21s'}") == ("daily", 21.0)
    assert m.classify_429("429 {'quotaMetric': 'generativelanguage.googleapis.com/generate_requests_per_model_per_day'}")[0] == "daily"


def test_429_rule_2_per_minute_in_quota_id_or_metric_is_minute():
    assert m.classify_429("429 {'quotaId': 'GenerateRequestsPerMinutePerProjectPerModel-FreeTier'}, {'retryDelay': '34s'}") == ("minute", 34.0)
    assert m.classify_429("429 {'quotaMetric': 'generate_requests_per_model_per_minute'}") == ("minute", 60.0)  # no delay -> 60 s


def test_429_rule_3_no_period_but_short_retry_delay_is_minute():
    assert m.classify_429("429 RESOURCE_EXHAUSTED {'retryDelay': '21s'}") == ("minute", 21.0)
    assert m.classify_429("429 {'retryDelay': '120s'}") == ("minute", 120.0)  # 120 s still counts


def test_429_rule_4_otherwise_daily():
    assert m.classify_429("429 {'retryDelay': '121s'}")[0] == "daily"  # long delay, no period
    assert m.classify_429("429 something else") == ("daily", 60.0)  # nothing known -> stop
    # "per day" words in free text (not in quotaId / quotaMetric) do not count
    assert m.classify_429("429 try again per day later {'retryDelay': '30s'}")[0] == "minute"


def test_429_details_are_printed_in_full_and_the_key_is_masked():
    msg = ("429 RESOURCE_EXHAUSTED. {'error': {'details': [{'violations': [{'quotaMetric': "
           "'generativelanguage.googleapis.com/generate_requests_per_model_per_day', 'quotaId': "
           "'GenerateRequestsPerDayPerProjectPerModel-FreeTier'}]}, {'retryDelay': '21s'}]}} key=SECRET123")
    out = m.describe_429(msg, key="SECRET123")
    assert "quotaMetric=generativelanguage.googleapis.com/generate_requests_per_model_per_day" in out
    assert "quotaId=GenerateRequestsPerDayPerProjectPerModel-FreeTier" in out
    assert "retryDelay=21s" in out
    assert "429 full text: 429 RESOURCE_EXHAUSTED" in out
    assert "SECRET123" not in out and "***" in out
    assert "quotaId=-" in m.describe_429("429 nothing known")


def test_per_minute_limit_waits_and_retries_then_gives_up():
    waits = []
    n = {"k": 0}

    def flaky(turns):
        n["k"] += 1
        if n["k"] <= 2:
            raise m.RateLimited(7.0)
        return b"ok"

    assert m.call_with_retry(flaky, [], sleep=waits.append) == b"ok"
    assert waits == [7.0, 7.0]

    def always(turns):
        raise m.RateLimited(1.0)

    waits.clear()
    try:
        m.call_with_retry(always, [], sleep=waits.append)
        raise AssertionError("should stop")
    except m.QuotaExceeded:
        pass
    assert len(waits) == m.MAX_MINUTE_RETRIES == 5


def test_daily_quota_inside_a_story_stops_without_retry(tmp_path):
    calls = {"n": 0}

    def synth(turns):
        calls["n"] += 1
        raise m.QuotaExceeded("daily")

    assert m.make_story(story(tmp_path), synth) == []
    assert calls["n"] == 1  # no retry on the daily limit


def test_chunks_respect_the_two_voice_limit():
    n, l, g = m.CAST["narrator"], m.CAST["looka"], m.CAST["grandma"]
    turns = [("a", n), ("b", l), ("c", n), ("d", g), ("e", l)]
    chunks = m.chunks_of_two_voices(turns)
    assert [[t for t, _ in c] for c in chunks] == [["a", "b", "c"], ["d", "e"]]
    assert all(len({v.name for _, v in c}) <= 2 for c in chunks)


def test_looka_story_needs_few_calls():
    st = json.loads((Path(__file__).resolve().parents[2] / "assets/stories/looka-origin/story.json").read_text(encoding="utf-8"))
    calls = sum(len(m.chunks_of_two_voices([(t, m.CAST[w]) for w, t in lines])) for _, _, lines in m.page_jobs(st))
    # 24: the story was rewritten to 15 pages with Lulu introducing every speaker (Menna, 2026-11-23)
    assert calls <= 24


# ---- batch mode (synthetic PCM: a "voice" = a loud square wave, pauses = zeros) ----

def tone(seconds: float, amp: int = 6000) -> bytes:
    import struct as st
    n = int(m.RATE * seconds)
    return b"".join(st.pack("<h", amp if (i // 40) % 2 else -amp) for i in range(n))


def batch_audio(page_seconds: list[float], gap: float = 2.0, short_gaps: float = 0.3) -> bytes:
    """Pages of speech; inside a page small 0.3 s pauses between sentences, between pages 2 s pauses."""
    out = b""
    for i, s in enumerate(page_seconds):
        if i:
            out += m.silence(gap)
        half = s / 2
        out += tone(half) + m.silence(short_gaps) + tone(half)
    return out


def test_split_pages_cuts_in_the_long_pauses():
    pcm = batch_audio([3.0, 2.0, 4.0])
    pieces = m.split_pages(pcm, [150, 100, 200])  # text lengths proportional to the speech
    assert pieces is not None and len(pieces) == 3
    secs = [len(p) / 2 / m.RATE for p in pieces]
    assert abs(secs[0] - (3.3 + 1.0)) < 0.1 and abs(secs[1] - (2.3 + 2.0)) < 0.1 and abs(secs[2] - (4.3 + 1.0)) < 0.1
    assert b"".join(pieces) == pcm  # nothing lost


def test_split_pages_fails_when_a_pause_is_missing():
    pcm = tone(3.0) + m.silence(2.0) + tone(2.0) + tone(4.0)  # the model ran pages 2 and 3 together
    assert m.split_pages(pcm, [150, 100, 200]) is None


def test_split_pages_length_check():
    pcm = batch_audio([3.0, 2.0, 4.0])
    assert m.split_pages(pcm, [150, 100, 200]) is not None
    # page 2 is far too long for its few characters (seconds per char > 1.6x the average) -> reject
    assert m.split_pages(pcm, [200, 10, 200]) is None


def narrator_story(tmp_path, n_pages=5):
    s = {"id": "moon", "pages": [{"lines": [{"who": "narrator", "text": "ب" * (50 * (i + 1))}]} for i in range(n_pages)]}
    (tmp_path / "story.json").write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    return tmp_path


def test_batch_mode_one_call_for_five_pages(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "load_pronounce", lambda: {})
    calls = []

    def synth(turns):
        calls.append(turns)
        (text, voice), = turns
        assert voice.name == m.CAST["narrator"].name and voice.style.endswith(m.BATCH_PAUSE_HINT)
        pages = text.split("\n\n")
        return batch_audio([len(p) / 50 for p in pages])  # 1 s per 50 characters

    made = m.make_story(narrator_story(tmp_path), synth, batch=5)
    assert len(calls) == 1
    assert made == [f"audio/page-{i:02d}.mp3" for i in range(1, 6)]
    out = json.loads((tmp_path / "story.json").read_text(encoding="utf-8"))
    assert all(p["audio"] == f"audio/page-{i:02d}.mp3" for i, p in enumerate(out["pages"], start=1))


def test_batch_mode_falls_back_to_page_by_page_when_the_split_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "load_pronounce", lambda: {})
    calls = []

    def synth(turns):
        calls.append(turns)
        if len(turns) == 1 and "\n\n" in turns[0][0]:
            return tone(10.0)  # no pauses at all -> split fails
        return tone(1.0)

    made = m.make_story(narrator_story(tmp_path, 3), synth, batch=3)
    assert len(calls) == 1 + 3  # the batch, then each page alone
    assert made == ["audio/page-01.mp3", "audio/page-02.mp3", "audio/page-03.mp3"]
    # page-by-page calls use the plain narrator style (no pause hint)
    assert all(t[0][1].style == m.CAST["narrator"].style for t in calls[1:])


def test_batch_is_ignored_for_multi_speaker_stories(tmp_path):
    calls = []
    m.make_story(story(tmp_path), fake_synth(calls), batch=5)
    assert {c[1] for c in calls} >= {m.CAST["narrator"].name, m.CAST["looka"].name}  # page by page as before


def alert_lines(tmp_path):
    lines = tmp_path / "lines.json"
    lines.write_text(json.dumps({"lines": {
        "too_close": "ا" * 60, "too_close_girl": "ا" * 70, "rest_done": "ا" * 30, "low_blink": "ا" * 50,
        "rest_done_girl": "ا" * 35, "low_blink_girl": "ا" * 55,
    }}, ensure_ascii=False), encoding="utf-8")
    return lines


def test_voice_batch_boys_and_girls_apart_in_lookas_voice_and_style(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "load_pronounce", lambda: {})
    calls = []

    def synth(turns):
        calls.append(turns)
        (text, voice), = turns
        assert voice.name == m.CAST["looka"].name
        assert voice.style == f"{m.CAST['looka'].style} {m.BATCH_PAUSE_HINT}"  # her story style + the pause hint
        return batch_audio([len(t) / 20 for t in text.split("\n\n")])

    made = m.make_voice_lines(alert_lines(tmp_path), synth, batch=6)
    assert len(calls) == 2  # one boy batch, one girl batch
    assert made == ["too_close.mp3", "rest_done.mp3", "low_blink.mp3",
                    "too_close_girl.mp3", "rest_done_girl.mp3", "low_blink_girl.mp3"]
    assert all((tmp_path / f).exists() for f in made)


def test_voice_batch_split_failure_stops_and_saves_nothing_of_that_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "load_pronounce", lambda: {})
    calls = []

    def synth(turns):
        calls.append(turns)
        if len(calls) == 2:
            return tone(8.0)  # the girl batch has no pauses -> split fails
        return batch_audio([len(t) / 20 for t in turns[0][0].split("\n\n")])

    made = m.make_voice_lines(alert_lines(tmp_path), synth, batch=6)
    assert len(calls) == 2  # no line-by-line retry
    assert made == ["too_close.mp3", "rest_done.mp3", "low_blink.mp3"]  # the boy batch is kept
    assert not any((tmp_path / f"{v}_girl.mp3").exists() for v in ("too_close", "rest_done", "low_blink"))


def test_voice_dry_run_makes_no_call_and_prints_every_request(tmp_path, capsys):
    def synth(turns):
        raise AssertionError("no API call in a dry run")

    lines = alert_lines(tmp_path)
    assert m.make_voice_lines(lines, synth, batch=2, dry_run=True) == []
    out = capsys.readouterr().out
    assert out.count("--- request ") == 4  # boys 2+1, girls 2+1
    assert "DRY RUN: 4 request(s) for 6 line(s)" in out
    assert f"voice: {m.CAST['looka'].name}" in out and m.BATCH_PAUSE_HINT in out
    assert not list(tmp_path.glob("*.mp3"))


def test_long_pause_inside_a_line_does_not_steal_a_cut():
    # line 1 has a 1.2 s pause after "!" -- LONGER than the 0.8 s pauses between the lines (20 chars per second)
    line1 = tone(1.5) + m.silence(1.2) + tone(1.5)
    pcm = line1 + m.silence(0.8) + tone(2.0) + m.silence(0.8) + tone(2.5)
    pieces, report = m.split_report(pcm, [60, 40, 50])
    assert pieces is not None, report
    secs = [len(p) / 2 / m.RATE for p in pieces]
    # cuts in the middle of the two between-line pauses, not in the in-line one
    assert abs(secs[0] - (4.2 + 0.4)) < 0.05 and abs(secs[1] - (0.4 + 2.0 + 0.4)) < 0.05 and abs(secs[2] - (0.4 + 2.5)) < 0.05
    assert b"".join(pieces) == pcm
    # the old rule (N-1 longest silences) would have cut inside line 1
    runs = m.silences(pcm, min_s=m.CANDIDATE_MIN_S)
    longest = sorted(sorted(runs, key=lambda r: r[1] - r[0], reverse=True)[:2])
    assert longest[0][1] - longest[0][0] > runs[1][1] - runs[1][0]


def test_choose_cuts_keeps_order_and_picks_the_closest():
    assert m.choose_cuts([10, 40, 50, 90], [45, 52]) == [40, 50]  # in order, never the same candidate twice
    assert m.choose_cuts([10, 40, 50, 90], [12, 88]) == [10, 90]
    assert m.choose_cuts([10], [5, 20]) is None  # fewer candidates than cuts


def test_near_tie_prefers_the_longer_silence_batch_break_sleep_2_of_2026_11_23():
    # the real numbers of batch 20261123-141749-voice-break_sleep_2-6: silences (start s, length s) and expected cuts
    runs_s = [(2.80, 0.40), (5.02, 0.86), (9.68, 0.88), (12.56, 0.42), (14.88, 0.96),
              (19.12, 0.78), (21.76, 0.54), (24.46, 0.78), (27.40, 0.38)]
    expected_s = [4.89, 9.20, 14.05, 18.45, 23.58]
    sec = lambda x: round(x * m.RATE)  # noqa: E731
    mids = [sec(a + n / 2) for a, n in runs_s]
    cuts = m.choose_cuts(mids, [sec(e) for e in expected_s], [sec(n) for _, n in runs_s])
    got = [round(c / m.RATE, 2) for c in cuts]
    assert got[2] == 15.36  # the 0.96 s pause between the lines, not the 0.42 s one after «دقيقتين،» at 12.77
    assert got == [5.45, 10.12, 15.36, 19.51, 24.85]
    # without silence lengths the old rule (pure distance) picks 12.77 -- the bug Menna heard
    assert round(m.choose_cuts(mids, [sec(e) for e in expected_s])[2] / m.RATE, 2) == 12.77


def test_length_check_is_0_6x_to_1_6x():
    pcm = tone(2.0) + m.silence(1.0) + tone(2.0)  # cut at 2.5 s -> two equal 2.5 s pieces
    assert m.split_report(pcm, [40, 40])[0] is not None
    # piece 2 = 2.0 s of speech for 20 of 70 chars -> x1.79 > 1.6 (it would have passed the old 2x limit)
    pieces, report = m.split_report(pcm, [50, 20])
    assert pieces is None and "x1.79) OUT OF RANGE" in report[-1]


def test_short_pauses_are_not_candidates():
    pcm = tone(2.0) + m.silence(0.2) + tone(2.0)  # 0.2 s < 0.35 s: a breath, not a line break
    assert m.split_report(pcm, [40, 40])[0] is None


def test_split_report_lists_silences_and_piece_lengths(capsys):
    pcm = batch_audio([3.0, 2.0, 4.0])
    pieces, report = m.split_report(pcm, [150, 100, 200])
    text = "\n".join(report)
    assert pieces is not None
    assert "silences (start s, length s): (3.30, 2.00), (7.60, 2.00)" in text
    assert "piece 1:" in text and "vs expected" in text and "piece 3:" in text


def test_voice_batch_saves_raw_audio_before_splitting_even_when_the_split_fails(tmp_path, batches_in_tmp, capsys):
    def synth(turns):
        return tone(8.0)  # no pauses -> split fails

    made = m.make_voice_lines(alert_lines(tmp_path), synth, batch=6)
    assert made == []
    metas = sorted(batches_in_tmp.glob("*.json"))
    assert len(metas) == 1  # stopped after the first failed batch
    info = json.loads(metas[0].read_text(encoding="utf-8"))
    assert info["job"] == "voice" and Path(info["target"]) == tmp_path.resolve()
    assert [x["id"] for x in info["items"]] == ["too_close", "rest_done", "low_blink"]
    assert info["items"][0]["text"] == "ا" * 60
    assert (batches_in_tmp / info["wav"]).stat().st_size == 44 + len(tone(8.0))
    out = capsys.readouterr().out
    assert "silences (start s, length s): none" in out and "--resplit" in out


def test_story_batch_saves_raw_audio_too(tmp_path, batches_in_tmp, monkeypatch):
    monkeypatch.setattr(m, "load_pronounce", lambda: {})

    def synth(turns):
        return batch_audio([len(p) / 50 for p in turns[0][0].split("\n\n")])

    m.make_story(narrator_story(tmp_path, 3), synth, batch=3)
    info = json.loads(next(batches_in_tmp.glob("*.json")).read_text(encoding="utf-8"))
    assert info["job"] == "story" and [x["id"] for x in info["items"]] == [f"audio/page-{i:02d}.mp3" for i in (1, 2, 3)]


def test_resplit_saves_voice_files_with_no_api_call(tmp_path, batches_in_tmp, monkeypatch):
    monkeypatch.setattr(m, "gemini_synth", lambda turns: (_ for _ in ()).throw(AssertionError("no API call")))
    items = [("too_close", "ا" * 60), ("rest_done", "ا" * 30), ("low_blink", "ا" * 50)]
    meta = m.save_batch(batch_audio([3.0, 1.5, 2.5]), "voice", tmp_path, items)
    m.main(["--resplit", str(meta)])
    assert all((tmp_path / f"{v}.mp3").exists() for v, _ in items)
    assert (tmp_path / "manifest.json").exists()


def test_resplit_saves_nothing_when_the_check_fails(tmp_path, capsys):
    meta = m.save_batch(tone(6.0), "voice", tmp_path, [("a", "ا" * 30), ("b", "ا" * 30)])
    assert m.resplit(meta) == []
    assert not list(tmp_path.glob("*.mp3"))
    assert "nothing was saved" in capsys.readouterr().out


def test_resplit_manual_cuts_override_the_choice_and_need_force_to_overwrite(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(m, "gemini_synth", lambda turns: (_ for _ in ()).throw(AssertionError("no API call")))
    # line 1 has a short in-line pause after «دقيقتين،» close to where the automatic cut is expected
    line1 = tone(1.5) + m.silence(0.4) + tone(1.5)  # 0.0-3.4 s
    pcm = line1 + m.silence(1.0) + tone(3.0)  # between-line pause 3.4-4.4 s (middle 3.9), line 2 4.4-7.4 s
    items = [("a", "ا" * 60), ("b", "ا" * 60)]
    meta = m.save_batch(pcm, "voice", tmp_path, items)
    (tmp_path / "a.mp3").write_bytes(b"old")
    (tmp_path / "b.mp3").write_bytes(b"old")

    # existing files and no --force -> nothing is overwritten
    m.main(["--resplit", str(meta), "--cuts", "3.9"])
    assert (tmp_path / "a.mp3").read_bytes() == b"old"
    assert "add --force" in capsys.readouterr().out

    # wrong number of cuts -> check fails, nothing written
    assert m.resplit(meta, [1.0, 2.0], force=True) == []
    assert (tmp_path / "a.mp3").read_bytes() == b"old"

    # manual cut + --force -> the manual time is used, the check runs, both files are overwritten
    pieces, report = m.split_report(pcm, [60, 60], [3.9])
    assert "manual cuts (s): 3.90" in "\n".join(report)
    assert abs(len(pieces[0]) / 2 / m.RATE - 3.9) < 0.001
    m.main(["--resplit", str(meta), "--cuts", "3.9", "--force"])
    assert (tmp_path / "a.mp3").read_bytes() != b"old" and (tmp_path / "b.mp3").read_bytes() != b"old"
    assert "manual cuts (s): 3.90" in capsys.readouterr().out


def test_manual_cuts_run_the_length_check_but_only_warn():
    pcm = tone(2.0) + m.silence(1.0) + tone(2.0)
    details = []
    pieces, report = m.split_report(pcm, [40, 40], [0.3], details)  # 0.3 s first piece for 40 chars -> out of range
    assert pieces is not None and len(pieces) == 2  # kept: Menna listens to every clip
    assert "WARNING (manual cuts: kept)" in report[-2] and not details[0][3]
    assert m.split_report(pcm, [40, 40], [1.0, 2.0])[0] is None  # a wrong NUMBER of cuts still stops


def test_expected_cuts_add_the_pauses_between_lines():
    # 2 s pauses between lines, 0.1 s per character; a long line then two short ones
    pcm = tone(10.0) + m.silence(2.0) + tone(1.5) + m.silence(2.0) + tone(2.0)
    cuts, rate, pause = m.expected_cuts(pcm, [100, 15, 20], m.silences(pcm, min_s=m.CANDIDATE_MIN_S))
    assert abs(pause - 2.0) < 0.05 and abs(rate - 0.1) < 0.005
    assert [round(c / m.RATE, 1) for c in cuts] == [11.0, 14.5]  # the middles of the two real pauses
    # the old share-of-characters estimate would put the first cut at 17.5 x 100/135 = 13.0 s, 2 s too late
    pieces, report = m.split_report(pcm, [100, 15, 20])
    assert pieces is not None, report
    speech = [len(m.trim(p)) / 2 / m.RATE - 2 * m.CLIP_PAD_S for p in pieces]  # trim keeps a 0.05 s pad each side
    assert all(abs(s - w) < 0.1 for s, w in zip(speech, [10.0, 1.5, 2.0])), speech  # 20 ms frames + pad


def test_resplit_lists_the_warned_clips(tmp_path, monkeypatch, batches_in_tmp, capsys):
    monkeypatch.setattr(m, "load_pronounce", lambda: {})
    folder = speaker_story(tmp_path)
    items = [("p02-l1", "ن" * 60), ("p02-l2", "ل" * 30), ("p02-l3", "ت" * 50)]
    pcm = tone(3.0) + m.silence(2.0) + tone(1.5) + m.silence(2.0) + tone(2.5)
    meta = m.save_batch(pcm, "speaker", folder, items)
    # a manual cut inside line 1 -> lines 1 and 2 out of range, saved anyway and listed
    m.resplit(meta, [1.0, 7.25], clips_only=True)  # line 1: 1.0 s of its 3 s; line 2: the rest of line 1 + line 2
    out = capsys.readouterr().out
    assert "listen to: p02-l1, p02-l2" in out
    assert (batches_in_tmp / "clips" / "sp" / "p02-l1.wav").exists()


def test_resplit_story_updates_story_json(tmp_path, monkeypatch):
    folder = narrator_story(tmp_path, 2)
    (folder / "audio").mkdir()
    items = [("audio/page-01.mp3", "ب" * 50), ("audio/page-02.mp3", "ب" * 100)]
    meta = m.save_batch(batch_audio([1.0, 2.0]), "story", folder, items)
    assert m.resplit(meta) == ["audio/page-01.mp3", "audio/page-02.mp3"]
    out = json.loads((folder / "story.json").read_text(encoding="utf-8"))
    assert [p["audio"] for p in out["pages"]] == ["audio/page-01.mp3", "audio/page-02.mp3"]


# ---- --by-speaker ----

def speaker_story(tmp_path):
    s = {"id": "sp", "pages": [
        {"lines": [{"who": "narrator", "text": "ن" * 40}]},  # page 1: final already, skipped with pages 2-3
        {"lines": [{"who": "narrator", "text": "ن" * 60}, {"who": "looka", "text": "ل" * 30},
                   {"who": "grandma", "text": "ت" * 50}]},
        {"lines": [{"who": "narrator", "text": "ن" * 45},
                   {"who": "looka", "text": "ل" * 40, "textGirl": "ل" * 44}]},
    ]}
    (tmp_path / "story.json").write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    return tmp_path


def speaker_synth(calls):
    def synth(turns):
        calls.append(turns)
        (text, voice), = turns
        return batch_audio([len(t) / 20 for t in text.split("\n\n")])
    return synth


def test_by_speaker_one_request_per_speaker_and_pages_built(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "load_pronounce", lambda: {})
    calls = []
    made = m.make_story_by_speaker(speaker_story(tmp_path), speaker_synth(calls), pages={2, 3})
    # narrator: 2 lines, looka: boy + boy + girl = 3 lines, grandma: 1 line -> 3 requests, one voice each
    assert [(t[0][1].name, t[0][0].count("\n\n") + 1) for t in calls] == [
        (m.CAST["narrator"].name, 2), (m.CAST["looka"].name, 3), (m.CAST["grandma"].name, 1)]
    assert calls[0][0][1].style.endswith(m.BATCH_PAUSE_HINT) and calls[2][0][1].style == m.CAST["grandma"].style
    assert made == ["audio/page-02.mp3", "audio/page-03.mp3", "audio/page-03-girl.mp3"]
    out = json.loads((tmp_path / "story.json").read_text(encoding="utf-8"))
    assert "audio" not in out["pages"][0]  # page 1 untouched
    assert out["pages"][2]["audioGirl"] == "audio/page-03-girl.mp3"
    assert (tmp_path / "audio" / "manifest.json").exists()


def test_by_speaker_clips_are_cached_so_a_rerun_makes_no_call(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "load_pronounce", lambda: {})
    calls = []
    m.make_story_by_speaker(speaker_story(tmp_path), speaker_synth(calls), pages={2, 3})
    n = len(calls)
    made = m.make_story_by_speaker(tmp_path, speaker_synth(calls), pages={2, 3})
    assert len(calls) == n and made == []  # pages exist, no --force -> kept, and no request
    made = m.make_story_by_speaker(tmp_path, speaker_synth(calls), pages={2, 3}, force=True)
    assert len(calls) == n and len(made) == 3  # rebuilt from cached clips, still no request


def test_by_speaker_page_joins_clips_with_a_045_s_gap(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "load_pronounce", lambda: {})
    captured = {}
    monkeypatch.setattr(m, "to_mp3", lambda pcm: captured.setdefault(len(captured), pcm) and b"mp3")
    def synth(turns):  # 0.6 s of silence before and after the speech, like the real model -> must be trimmed
        return m.silence(0.6) + batch_audio([len(t) / 20 for t in turns[0][0].split("\n\n")]) + m.silence(0.6)

    m.make_story_by_speaker(speaker_story(tmp_path), synth, pages={2})
    page2 = captured[0]
    runs = m.silences(page2, min_s=0.4)  # (the 0.3 s pauses inside each synthetic line are shorter)
    assert len(runs) == 2  # 3 clips -> 2 gaps
    for a, b in runs:  # 0.45 s gap + 0.05 s pad on each side of the speech
        assert abs((b - a) / m.RATE - (m.CLIP_GAP_S + 2 * m.CLIP_PAD_S)) < 0.03


def test_by_speaker_split_failure_stops_and_uses_nothing(tmp_path, monkeypatch, batches_in_tmp):
    monkeypatch.setattr(m, "load_pronounce", lambda: {})
    calls = []

    def synth(turns):
        calls.append(turns)
        return tone(6.0)  # no pauses -> the narrator batch cannot split

    made = m.make_story_by_speaker(speaker_story(tmp_path), synth, pages={2, 3})
    assert len(calls) == 1 and made == []
    assert not (batches_in_tmp / "clips").exists() or not list((batches_in_tmp / "clips").rglob("*.wav"))
    assert len(list(batches_in_tmp.glob("*-speaker-*.json"))) == 1  # raw audio kept for --resplit


def test_by_speaker_resplit_caches_clips_and_builds_pages(tmp_path, monkeypatch, batches_in_tmp):
    monkeypatch.setattr(m, "load_pronounce", lambda: {})
    folder = speaker_story(tmp_path)
    items = [("p02-l1", "ن" * 60), ("p03-l1", "ن" * 45)]
    meta = m.save_batch(batch_audio([3.0, 2.25]), "speaker", folder, items)
    m.resplit(meta)
    assert (batches_in_tmp / "clips" / "sp" / "p02-l1.wav").exists()
    assert not (folder / "audio" / "page-02.mp3").exists()  # page 2 still misses looka's and grandma's clips


def test_by_speaker_resplit_clips_only_does_not_build_pages_and_needs_force_to_overwrite(tmp_path, monkeypatch,
                                                                                       batches_in_tmp, capsys):
    monkeypatch.setattr(m, "load_pronounce", lambda: {})
    folder = speaker_story(tmp_path)
    items = [("p02-l1", "ن" * 60), ("p02-l2", "ل" * 30), ("p02-l3", "ت" * 50)]
    meta = m.save_batch(batch_audio([3.0, 1.5, 2.5]), "speaker", folder, items)
    assert m.resplit(meta, clips_only=True) == ["p02-l1.wav", "p02-l2.wav", "p02-l3.wav"]
    assert not (folder / "audio").exists()  # page 2 has all its clips but is not built
    out = capsys.readouterr().out
    assert "clip  1 p02-l1:" in out and "pages not built (--clips-only)" in out
    assert m.resplit(meta, clips_only=True) == []  # cached clips are kept without --force
    assert "add --force" in capsys.readouterr().out


def test_by_speaker_dry_run_counts_requests_and_makes_no_call(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(m, "load_pronounce", lambda: {})

    def synth(turns):
        raise AssertionError("no API call in a dry run")

    assert m.make_story_by_speaker(speaker_story(tmp_path), synth, pages={2, 3}, dry_run=True) == []
    out = capsys.readouterr().out
    assert "request 1/3: narrator (voice %s), 2 line(s), 105 characters, temperature 1.0" % m.CAST["narrator"].name in out
    assert "request 2/3: looka (voice %s), 3 line(s), 114 characters, temperature %s" % (
        m.CAST["looka"].name, m.TEMPERATURE) in out
    assert m.NARRATOR_PAGE1_STYLE in out and "--- transcript" in out
    assert "DRY RUN: 3 request(s); no API call made" in out
    assert not (tmp_path / "audio").exists() or not list((tmp_path / "audio").glob("*.mp3"))


def test_by_speaker_speaker_filter_page1_narrator_style_and_redo(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "load_pronounce", lambda: {})
    calls = []
    m.make_story_by_speaker(speaker_story(tmp_path), speaker_synth(calls), pages={2, 3}, speakers={"narrator"})
    assert len(calls) == 1  # only the narrator request
    (text, voice), = calls[0]
    assert voice.name == m.CAST["narrator"].name  # Cleo, as on page 1
    assert voice.style == f"{m.NARRATOR_PAGE1_STYLE} {m.BATCH_PAUSE_HINT}"  # page 1's style + only the pause hint
    assert voice.temperature == 1.0  # page 1's temperature
    assert m.NARRATOR_PAGE1_STYLE == ("Natural everyday Cairene Egyptian Arabic (not Modern Standard Arabic). A warm, "
                                      "gentle bedtime story for a 7-year-old: slow and clear, smiling, soft pauses "
                                      "between sentences.")  # word for word as in commit 48b1a46
    m.make_story_by_speaker(tmp_path, speaker_synth(calls), pages={2, 3}, speakers={"narrator"})
    assert len(calls) == 1  # cached -> no new request
    m.make_story_by_speaker(tmp_path, speaker_synth(calls), pages={2, 3}, speakers={"narrator"}, redo=True)
    assert len(calls) == 2  # --redo asks again
    # Looka / Teta keep their CAST styles and the default temperature
    assert m.speaker_voice("looka", True) == m.Voice(m.CAST["looka"].name, f"{m.CAST['looka'].style} {m.BATCH_PAUSE_HINT}")
    assert m.speaker_voice("grandma", False) == m.CAST["grandma"]


def test_by_speaker_max_chars_splits_a_speaker_into_more_requests():
    clips = [m.Clip(f"p02-l{i}", 2, "narrator", "ن" * 100) for i in range(1, 6)]
    assert [len(g) for _, g in m.speaker_requests(clips, max_chars=250)] == [2, 2, 1]


def test_parse_pages():
    assert m.parse_pages("2-5,9") == {2, 3, 4, 5, 9} and m.parse_pages("") == set()


def test_voice_batch_keeps_existing_files(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "load_pronounce", lambda: {})
    lines = alert_lines(tmp_path)
    (tmp_path / "too_close.mp3").write_bytes(b"x")
    calls = []

    def synth(turns):
        calls.append(turns)
        return batch_audio([len(t) / 20 for t in turns[0][0].split("\n\n")])

    made = m.make_voice_lines(lines, synth, batch=6)
    assert "too_close.mp3" not in made and len(made) == 5 and len(calls) == 2  # boys (2 left) + girls (3)


def test_usage_counter_per_pacific_day_and_key_fingerprint(batches_in_tmp, monkeypatch, capsys):
    import calendar
    import hashlib

    key = "test-key-not-real"
    fp = hashlib.sha256(key.encode()).hexdigest()[:8]
    assert m.key_fingerprint(key) == fp and len(fp) == 8
    # 2026-11-24 09:59 Cairo (07:59 UTC) is still the Pacific day 2026-11-23; 10:00 Cairo starts 2026-11-24
    before = calendar.timegm((2026, 11, 24, 7, 59, 0))
    after = calendar.timegm((2026, 11, 24, 8, 0, 0))
    assert m.pacific_day(before) == "2026-11-23" and m.pacific_day(after) == "2026-11-24"
    assert m.record_usage(key, before) == 1
    assert m.record_usage(key, after) == 1  # a new quota day
    assert m.record_usage(key, after + 60) == 2
    assert m.record_usage("another-key", after) == 1  # counted apart
    assert m.usage_today(key, after) == 2
    text = (batches_in_tmp / "usage.json").read_text(encoding="utf-8")
    assert key not in text and "another-key" not in text and fp in text  # only fingerprints are stored
    assert m.usage_line(key, 2) == f"key {fp}: 2/10 used today"
    # --usage prints the current key's count, never the key
    monkeypatch.setenv("GEMINI_API_KEY", key)
    monkeypatch.setattr(m, "pacific_day", lambda now=None: "2026-11-24")
    m.main(["--usage"])
    out = capsys.readouterr().out
    assert f"key {fp}: 2/10 used today" in out and "(another key)" in out and key not in out


def test_api_key_from_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    f = tmp_path / ".env"
    f.write_text("VITE_X=1\nGEMINI_API_KEY = \"abc123\"\n", encoding="utf-8")
    assert m.api_key(f) == "abc123"
    assert m.api_key(tmp_path / "missing") is None
    monkeypatch.setenv("GEMINI_API_KEY", "fromenv")
    assert m.api_key(f) == "fromenv"
