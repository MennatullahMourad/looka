import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import make_audio_gemini as m  # noqa: E402
import splice_page as sp  # noqa: E402

R = m.RATE


def tone(seconds, amp):
    return b"".join(struct.pack("<h", amp if (i // 40) % 2 else -amp) for i in range(int(R * seconds)))


def page():
    """0.3 s quiet | narrator 1.2 s (with a 0.15 s breath inside) | 0.7 s | Looka 2.0 s | 0.6 s | narrator 1.0 s | 0.3 s"""
    return (m.silence(0.3) + tone(0.5, 3000) + m.silence(0.15) + tone(0.55, 3000) + m.silence(0.7)
            + tone(2.0, 6000) + m.silence(0.6) + tone(1.0, 3000) + m.silence(0.3))


def test_segments_keep_short_breaths_inside_speech():
    segs = [(round(a / R, 2), round(b / R, 2)) for a, b in sp.speech_segments(page())]
    assert segs == [(0.3, 1.5), (2.2, 4.2), (4.8, 5.8)]


def test_rough_range_picks_the_speech_mostly_inside_it_not_a_neighbour():
    segs = sp.speech_segments(page())
    assert [round(x / R, 2) for x in sp.pick(segs, 0, 1)] == [0.3, 1.5]  # whole line, breath included
    assert [round(x / R, 2) for x in sp.pick(segs, 1.4, 4.5)] == [2.2, 4.2]  # only touches its neighbours
    assert sp.pick(segs, 6.0, 7.0) is None


def test_splice_replaces_exactly_the_speech_keeps_the_pauses_and_matches_loudness():
    old = page()
    clip = m.silence(0.5) + tone(2.0, 12000) + m.silence(0.5)  # loud, with silence around it
    new, (lg,) = sp.splice(old, [(0, 1, clip)])
    assert [round(x, 2) for x in lg["removed_s"]] == [0.3, 1.5]
    assert abs(lg["clip_s"] - 2.0) < 0.03  # the clip's speech only
    assert abs(lg["silence_before_s"] - 0.3) < 0.03 and abs(lg["silence_after_s"] - 0.7) < 0.03
    assert abs(len(new) / 2 / R - (len(old) / 2 / R - 1.2 + 2.0)) < 0.03
    # the rest of the page is untouched, and the new speech sits where the old one was
    assert new[-int(R * 4.6) * 2 :] == old[-int(R * 4.6) * 2 :]
    assert new[: int(R * 0.3) * 2] == old[: int(R * 0.3) * 2]
    # loudness of the clip = loudness of the rest of the page's speech (Looka 2 s at 6000, narrator 1 s at 3000)
    target = ((2 * 6000**2 + 1 * 3000**2) / 3) ** 0.5
    assert abs(sp.speech_rms(new[int(R * 0.3) * 2 : int(R * 2.3) * 2]) - target) < 0.02 * target


def test_short_pause_is_padded_to_0_3_s():
    old = tone(1.0, 3000) + m.silence(0.1 + 0.2) + tone(1.0, 3000)  # 0.3 s quiet: separate segments
    old = m.silence(0.1) + old
    new, (lg,) = sp.splice(old, [(0, 1.05, tone(1.0, 3000))])
    assert lg["silence_before_s"] < 0.3 and len(new) / 2 / R > len(old) / 2 / R + 0.15  # padded to 0.3 s


def test_two_replacements_and_overlap_is_refused():
    old = page()
    new, logs = sp.splice(old, [(5, 6, tone(0.5, 3000)), (0, 1, tone(0.8, 3000))])
    assert [round(lg["removed_s"][0], 2) for lg in logs] == [4.8, 0.3]
    assert abs(len(new) / 2 / R - (len(old) / 2 / R - 1.2 + 0.8 - 1.0 + 0.5)) < 0.05
    try:
        sp.splice(old, [(0, 1, tone(1, 3000)), (0.2, 1.2, tone(1, 3000))])
    except ValueError as e:
        assert "same speech" in str(e)
    else:
        raise AssertionError("overlap must be refused")


def test_cli_dry_run_writes_nothing(tmp_path, monkeypatch, capsys):
    page_file = tmp_path / "page-06.mp3"
    page_file.write_bytes(b"original")
    (tmp_path / "p06-l1.wav").write_bytes(m.wav_header(len(tone(1.0, 3000))) + tone(1.0, 3000))
    monkeypatch.setattr(sp, "decode_mp3", lambda p: page())
    sp.main([str(page_file), "--replace", "0-1=p06-l1", "--clips", str(tmp_path), "--dry-run"])
    out = capsys.readouterr().out
    assert "removed 0.30-1.50 s" in out and "DRY RUN" in out
    assert page_file.read_bytes() == b"original"
