"""Replace parts of a story page's audio with new clips. No API call.

    python stories/tools/splice_page.py assets/stories/looka-origin/audio/page-06.mp3 \
        --replace 0-1=p06-l1 --replace 5-6=p06-l3 --clips stories/tools/_batches/clips/looka-origin [--dry-run]

Each START-END (seconds, rough) names the speech to replace: the speech segment(s) that lie mostly inside that range
are found, and exactly that speech is cut (both ends snap to the silences around it; a pause shorter than 0.25 s is
part of the speech, so a cut never lands inside speech). The new clip (its speech only) goes in its place; the silence
before and after is the old one (at least 0.3 s), and the clip's loudness is matched to the rest of the page's speech.
The page is re-encoded like make_audio_gemini.py (lameenc, same bitrate). Keep a copy of the original first.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_audio_gemini as m  # noqa: E402

RATE = m.RATE
GAP_MIN_S = 0.25  # a quiet stretch shorter than this is inside speech (a breath, a comma)
MIN_PAUSE_S = 0.3  # silence kept before and after a new clip
FRAME = int(RATE * m.FRAME_S)


def decode_mp3(path: Path) -> bytes:
    """16-bit mono PCM at 24 kHz, decoded with ffmpeg."""
    exe = shutil.which("ffmpeg")
    if not exe:
        raise SystemExit("ffmpeg not found")
    cmd = [exe, "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", str(RATE), "-"]
    return subprocess.run(cmd, capture_output=True, check=True).stdout


def read_clip(path: Path) -> bytes:
    return path.read_bytes()[44:]  # WAV written by make_audio_gemini.wav_header (44-byte header, same format)


def samples(pcm: bytes) -> array:
    a = array("h")
    a.frombytes(pcm[: len(pcm) // 2 * 2])
    if sys.byteorder == "big":
        a.byteswap()
    return a


def speech_segments(pcm: bytes, gap_min_s: float = GAP_MIN_S) -> list[tuple[int, int]]:
    """(start, end) in samples of each stretch of speech; quiet gaps shorter than gap_min_s stay inside it."""
    loud = [r >= m.SILENCE_RMS for r in m.frame_rms(pcm)]
    total = len(pcm) // 2
    runs, start = [], None
    for i, x in enumerate(loud + [False]):
        if x and start is None:
            start = i
        elif not x and start is not None:
            runs.append([start, i])
            start = None
    merged: list[list[int]] = []
    for a, b in runs:
        if merged and (a - merged[-1][1]) * m.FRAME_S < gap_min_s:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a * FRAME, min(b * FRAME, total)) for a, b in merged]


def pick(segs: list[tuple[int, int]], start_s: float, end_s: float) -> tuple[int, int] | None:
    """The speech the rough range points at: every segment that lies mostly inside it (overlap >= half of the
    shorter of the two), from the first to the last of them. None if nothing matches."""
    s, e = round(start_s * RATE), round(end_s * RATE)
    chosen = [(a, b) for a, b in segs if min(b, e) - max(a, s) >= 0.5 * min(b - a, e - s)]
    if not chosen:
        return None
    return chosen[0][0], chosen[-1][1]


def speech_rms(pcm: bytes, skip: list[tuple[int, int]] = ()) -> float:
    """RMS of the loud frames (speech), leaving out the sample ranges in skip."""
    x = samples(pcm)
    total = n = 0
    for i, r in enumerate(m.frame_rms(pcm)):
        a = i * FRAME
        if r < m.SILENCE_RMS or any(s <= a < e for s, e in skip):
            continue
        chunk = x[a : a + FRAME]
        total += sum(v * v for v in chunk)
        n += len(chunk)
    return (total / n) ** 0.5 if n else 0.0


def scaled(pcm: bytes, gain: float) -> bytes:
    x = samples(pcm)
    peak = max((abs(v) for v in x), default=0)
    if peak and peak * gain > 32000:  # never clip
        gain = 32000 / peak
    out = array("h", (max(-32768, min(32767, round(v * gain))) for v in x))
    if sys.byteorder == "big":
        out.byteswap()
    return out.tobytes()


def splice(pcm: bytes, replacements: list[tuple[float, float, bytes]]) -> tuple[bytes, list[dict]]:
    """Returns (new page PCM, one log dict per replacement, in the order given)."""
    segs = speech_segments(pcm)
    picks = []
    for start_s, end_s, clip in replacements:
        p = pick(segs, start_s, end_s)
        if p is None:
            raise ValueError(f"no speech found in {start_s}-{end_s} s")
        picks.append(p)
    order = sorted(range(len(picks)), key=lambda i: picks[i][0])
    for i, j in zip(order, order[1:]):
        if picks[j][0] < picks[i][1]:
            raise ValueError("two replacements point at the same speech")
    target = speech_rms(pcm, picks)
    logs: list[dict] = [{} for _ in replacements]
    out = pcm
    for i in sorted(order, key=lambda k: picks[k][0], reverse=True):  # from the end: earlier offsets stay valid
        a, b = picks[i]
        clip = replacements[i][2]
        ca, cb = m.speech_span(clip)
        clip = clip[ca * 2 : cb * 2]  # the clip's speech only
        level = speech_rms(clip)
        gain = target / level if level and target else 1.0
        clip = scaled(clip, gain)
        prev_end = max([e for s, e in segs if e <= a], default=0)
        next_start = min([s for s, e in segs if s >= b], default=len(pcm) // 2)
        before, after = (a - prev_end) / RATE, (next_start - b) / RATE
        pad_before = m.silence(max(0.0, MIN_PAUSE_S - before))
        pad_after = m.silence(max(0.0, MIN_PAUSE_S - after))
        out = out[: a * 2] + pad_before + clip + pad_after + out[b * 2 :]
        logs[i] = {"removed_s": (a / RATE, b / RATE), "clip_s": len(clip) / 2 / RATE, "gain": gain,
                   "silence_before_s": before, "silence_after_s": after}
    return out, logs


def parse_replace(spec: str) -> tuple[float, float, str]:
    rng, _, clip_id = spec.partition("=")
    a, _, b = rng.partition("-")
    if not clip_id or not b:
        raise argparse.ArgumentTypeError(f"--replace needs START-END=CLIP_ID, got {spec!r}")
    return float(a), float(b), clip_id


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("page", type=Path, help="page mp3, overwritten in place (keep a copy first)")
    ap.add_argument("--replace", type=parse_replace, action="append", required=True, metavar="START-END=CLIP_ID")
    ap.add_argument("--clips", type=Path, required=True, help="folder with <CLIP_ID>.wav")
    ap.add_argument("--dry-run", action="store_true", help="print what would be cut and inserted; write nothing")
    a = ap.parse_args(argv)
    pcm = decode_mp3(a.page)
    reps = [(s, e, read_clip(a.clips / f"{cid}.wav")) for s, e, cid in a.replace]
    new, logs = splice(pcm, reps)
    print(f"{a.page.name}: {len(pcm) / 2 / RATE:.2f} s -> {len(new) / 2 / RATE:.2f} s")
    for (s, e, cid), lg in zip(a.replace, logs):
        r0, r1 = lg["removed_s"]
        print(f"  {s:g}-{e:g} -> {cid}: removed {r0:.2f}-{r1:.2f} s ({r1 - r0:.2f} s of speech), new clip "
              f"{lg['clip_s']:.2f} s, gain x{lg['gain']:.2f}, silence before {lg['silence_before_s']:.2f} s / "
              f"after {lg['silence_after_s']:.2f} s (kept, at least {MIN_PAUSE_S} s)")
    if a.dry_run:
        print("  DRY RUN: nothing written")
        return
    a.page.write_bytes(m.to_mp3(new))
    print(f"  wrote {a.page}")


if __name__ == "__main__":
    main()
