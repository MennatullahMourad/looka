"""LOOKA audio with Gemini 3.8 Flash TTS (decision 2026-11-22): prebuilt voices, free tier, style per speaker.

Runs on the laptop (needs internet). The key is read from the environment (GEMINI_API_KEY, e.g. from the
repo's .env, which is gitignored) and is never printed or written anywhere.

  python stories/tools/make_audio_gemini.py story assets/stories/looka-origin [--only 1,2] [--force]
  python stories/tools/make_audio_gemini.py voice assets/voice/lines.json [--only too_close] [--force]
  python stories/tools/make_audio_gemini.py story assets/stories/dadd-moon --batch 5   # narrator-only: 5 pages per call
  python stories/tools/make_audio_gemini.py voice assets/voice/lines.json --batch 5    # 5 alert lines per call

A page is made in as few calls as possible: consecutive lines with at most 2 different voices go in one call
(the model's 2-speaker limit), each line with its speaker's style; the pieces are joined with a short silence and
saved as MP3 (lameenc, no ffmpeg). Pages with girl lines also get page-NN-girl.mp3.
Existing files are kept, so a run stopped by the free daily quota (HTTP 429) continues where it stopped.
A per-minute 429 is waited out and the same call retried (at most 5 times); a daily 429 stops the run.
Pronunciation fixes for the voice only (never shown on screen): stories/tools/pronounce.json.
Listen to every file before it ships. Needs: pip install google-genai lameenc
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import re
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

MODEL = "gemini-3.8-flash-tts"
RATE = 24000  # Gemini TTS returns 16-bit mono PCM at 24 kHz (audio/L16;rate=24000)
GAP_S = 0.45  # silence between two lines of a page

EG = "Natural everyday Cairene Egyptian Arabic (not Modern Standard Arabic)."


@dataclass(frozen=True)
class Voice:
    name: str  # prebuilt Gemini voice
    style: str
    temperature: float | None = None  # None = TEMPERATURE; set only where a request must match an older one


# Menna's picks (2026-11-22). Change a voice or a style here only.
CAST: dict[str, Voice] = {
    # narrator = Lulu (لولو), the wizard teen girl, voice Cleo; she narrates every story (Looka's story and the
    # DADD library stories). Do not change voices or styles unless Menna asks.
    "narrator": Voice("Cleo", f"{EG} Like an Egyptian woman telling a bedtime حدوتة to a 7-year-old in a natural way, at a normal everyday speaking pace: warm, with a smile in her voice, clear and alive."),
    "looka": Voice("Tari", f"{EG} Looka, a cute little owl girl, the hero of an Egyptian children's cartoon: speaks like a young child in a dubbed Egyptian cartoon, bright, cheerful and playful, confident and happy, a steady clear voice with a smile in it, normal speed. Never trembling, never shaky, never nervous or anxious, never whispering."),
    "grandma": Voice("Hali", f"{EG} A tender, loving Egyptian grandmother talking to her little granddaughter with all the warmth and kindness in the world: a soft, gentle, caring voice (not deep, not heavy, not husky), smiling as she speaks, affectionate like a hug, a natural everyday pace, calm and reassuring, natural, never shaky or theatrical."),
    "child": Voice("Tari", f"{EG} A natural Egyptian child, relaxed and friendly."),
}
# Spoken alerts are Looka's lines: exactly her CAST voice AND style, so she sounds the same everywhere.
# Each character always gets its one fixed CAST style (never a style per line or per page).

TEMPERATURE = 0.7  # between steady (0.3 sounded read-out and slow on page 7) and lively (1) — Menna, 2026-11-24
PRONOUNCE_FILE = Path(__file__).resolve().parent / "pronounce.json"
MAX_MINUTE_RETRIES = 5

Synth = Callable[[list[tuple[str, Voice]]], bytes]  # [(text, voice), ...] with <= 2 different voices -> raw 16-bit PCM


class QuotaExceeded(RuntimeError):
    """The free DAILY quota is used up: stop the run (continue tomorrow)."""


class RateLimited(RuntimeError):
    """The PER-MINUTE limit: wait `delay_s` and retry the same call."""

    def __init__(self, delay_s: float, msg: str = ""):
        super().__init__(msg)
        self.delay_s = delay_s


def _fields(message: str, field: str) -> list[str]:
    return re.findall(rf"{field}['\"]?\s*[:=]\s*['\"]?([^'\",}}\s]+)", message)


def classify_429(message: str) -> tuple[str, float]:
    """('daily' | 'minute', retry delay in s) from a 429 error text, in this order (Menna, 2026-11-24):
      1) quotaId / quotaMetric says per day     -> daily (stop)
      2) quotaId / quotaMetric says per minute  -> minute (wait retryDelay, retry)
      3) neither, but retryDelay <= 120 s       -> minute
      4) otherwise                              -> daily (stop)
    "Per day" = PerDay (quotaId) or per_day (quotaMetric, e.g. generate_requests_per_model_per_day); same for
    minute. Without a retryDelay the wait is 60 s."""
    m = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", message)
    delay = float(m.group(1)) if m else None
    ids = " ".join(_fields(message, "quotaId") + _fields(message, "quotaMetric")).lower()
    if "perday" in ids or "per_day" in ids:
        return "daily", delay if delay is not None else 60.0
    if "perminute" in ids or "per_minute" in ids:
        return "minute", delay if delay is not None else 60.0
    if delay is not None and delay <= 120:
        return "minute", delay
    return "daily", delay if delay is not None else 60.0


def describe_429(message: str, key: str | None = None) -> str:
    """Full 429 text for the log (Menna, 2026-11-24): quotaMetric, quotaId and retryDelay pulled out first, then
    the whole message. The API key is masked if it ever appears in the text (it never should)."""
    def all_of(field: str) -> str:
        return ", ".join(dict.fromkeys(_fields(message, field))) or "-"
    text = message.replace(key, "***") if key else message
    return (f"429 details: quotaMetric={all_of('quotaMetric')} quotaId={all_of('quotaId')} "
            f"retryDelay={all_of('retryDelay')}\n429 full text: {text}")


def call_with_retry(synth: Synth, turns: list[tuple[str, Voice]], sleep: Callable[[float], None] = time.sleep) -> bytes:
    """Per-minute 429: print, wait the retryDelay (60 s if none) and retry, at most MAX_MINUTE_RETRIES times;
    after that, or on a daily 429, raise QuotaExceeded (the run stops, finished files are kept)."""
    for attempt in range(MAX_MINUTE_RETRIES + 1):
        try:
            return synth(turns)
        except RateLimited as e:
            if attempt == MAX_MINUTE_RETRIES:
                raise QuotaExceeded("per-minute limit still hit after retries") from e
            print(f"  per-minute limit, waiting {e.delay_s:.0f} s", flush=True)
            sleep(e.delay_s)
    raise QuotaExceeded("unreachable")


def api_key(env_file: Path = Path(__file__).resolve().parents[2] / ".env") -> str | None:
    """GEMINI_API_KEY from the environment, else from the repo's root .env (gitignored). Never printed."""
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"].strip()
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip() == "GEMINI_API_KEY":
                return value.strip().strip('"').strip("'") or None
    return None


# ---- local request counter (Menna, 2026-11-24): the free tier allows 10 requests a day per project ----
# Every served request adds 1 to stories/tools/_batches/usage.json (gitignored) under the Pacific day (the quota
# resets at midnight Pacific = 10:00 Cairo in winter) and a fingerprint of the key: the first 8 hex chars of its
# sha256. The key itself is never written or printed. A request that ends in a 429 or another API error is not counted.

DAILY_LIMIT = 10


def usage_file() -> Path:
    return BATCH_DIR / "usage.json"


def key_fingerprint(key: str) -> str:
    import hashlib

    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]


def pacific_day(now: float | None = None) -> str:
    """The quota day: today's date in America/Los_Angeles."""
    import datetime as dt
    from zoneinfo import ZoneInfo

    t = dt.datetime.fromtimestamp(time.time() if now is None else now, dt.timezone.utc)
    return t.astimezone(ZoneInfo("America/Los_Angeles")).date().isoformat()


def _read_usage() -> dict:
    f = usage_file()
    try:
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    except (OSError, ValueError):
        return {}


def record_usage(key: str, now: float | None = None) -> int:
    """+1 for this key today; returns today's count for this key."""
    data = _read_usage()
    day, fp = pacific_day(now), key_fingerprint(key)
    data.setdefault(day, {})
    data[day][fp] = data[day].get(fp, 0) + 1
    usage_file().parent.mkdir(parents=True, exist_ok=True)
    usage_file().write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return data[day][fp]


def usage_today(key: str, now: float | None = None) -> int:
    return _read_usage().get(pacific_day(now), {}).get(key_fingerprint(key), 0)


def usage_line(key: str, n: int) -> str:
    return f"key {key_fingerprint(key)}: {n}/{DAILY_LIMIT} used today"


def print_usage(now: float | None = None) -> None:
    """--usage: today's count for the current key, and every key fingerprint seen today."""
    day = pacific_day(now)
    key = api_key()
    print(f"quota day {day} (Pacific; resets at 10:00 Cairo)")
    print(usage_line(key, usage_today(key, now)) if key else "no GEMINI_API_KEY set: no current key to show")
    others = {fp: n for fp, n in _read_usage().get(day, {}).items() if not key or fp != key_fingerprint(key)}
    for fp, n in sorted(others.items()):
        print(f"key {fp}: {n}/{DAILY_LIMIT} used today (another key)")


def gemini_synth(turns: list[tuple[str, Voice]]) -> bytes:
    """One call for up to 2 speakers (the model's limit): one voice = single-speaker, two = a dialogue.
    Each turn carries its speaker's style. Returns raw PCM. Raises QuotaExceeded on HTTP 429."""
    from google import genai
    from google.genai import errors, types

    key = api_key()
    if not key:
        raise SystemExit("GEMINI_API_KEY is not set (put it in the repo's .env or the environment; never in code)")
    voices = list(dict.fromkeys(v.name for _, v in turns))
    if len(voices) > 2:
        raise ValueError("a call takes at most 2 voices")
    client = genai.Client(api_key=key, http_options=types.HttpOptions(api_version="v1beta"))

    def vc(name: str):
        return types.VoiceConfig(prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=name))

    if len(voices) == 1:
        parts = [types.Part(text=t, speech_metadata=types.SpeechMetadata(style=v.style)) for t, v in turns]
        speech = types.SpeechConfig(voice_config=vc(voices[0]))
    else:
        label = {name: f"Speaker {i + 1}" for i, name in enumerate(voices)}
        parts = [types.Part(text=t, speech_metadata=types.SpeechMetadata(speaker=label[v.name], style=v.style)) for t, v in turns]
        speech = types.SpeechConfig(multi_speaker_voice_config=types.MultiSpeakerVoiceConfig(
            speaker_voice_configs=[types.SpeakerVoiceConfig(speaker=label[n], voice_config=vc(n)) for n in voices]))
    temps = {v.temperature for _, v in turns if v.temperature is not None}
    temperature = temps.pop() if len(temps) == 1 else TEMPERATURE
    config = types.GenerateContentConfig(temperature=temperature, response_modalities=["audio"], speech_config=speech)
    pcm = bytearray()
    try:
        for chunk in client.models.generate_content_stream(model=MODEL, contents=[types.Content(role="user", parts=parts)], config=config):
            if chunk.parts and chunk.parts[0].inline_data and chunk.parts[0].inline_data.data:
                mime = chunk.parts[0].inline_data.mime_type or ""
                if "rate=" in mime and f"rate={RATE}" not in mime:
                    raise RuntimeError(f"unexpected audio format {mime}")
                pcm.extend(chunk.parts[0].inline_data.data)
    except errors.APIError as e:  # pragma: no cover - network
        if getattr(e, "code", None) == 429:
            print(describe_429(str(e), key), flush=True)  # shown before deciding per-minute / daily
            kind, delay = classify_429(str(e))
            print(f"  -> treated as: {kind} (retry delay {delay:.0f} s)", flush=True)
            if kind == "minute":
                raise RateLimited(delay, str(e)) from e
            raise QuotaExceeded(str(e)) from e
        raise
    print(usage_line(key, record_usage(key)), flush=True)  # the request was served: it counts
    if not pcm:
        raise RuntimeError(f"no audio for: {turns[0][0][:40]}")
    return bytes(pcm)


def chunks_of_two_voices(turns: list[tuple[str, Voice]]) -> list[list[tuple[str, Voice]]]:
    """Split a page's lines, in order, into runs that use at most 2 different voices (one API call each)."""
    out: list[list[tuple[str, Voice]]] = []
    for t in turns:
        if out and len({v.name for _, v in out[-1]} | {t[1].name}) <= 2:
            out[-1].append(t)
        else:
            out.append([t])
    return out


def silence(seconds: float) -> bytes:
    return b"\x00\x00" * int(RATE * seconds)


def join_lines(parts: list[bytes]) -> bytes:
    out = bytearray()
    for i, p in enumerate(parts):
        if i:
            out += silence(GAP_S)
        out += p
    return bytes(out)


# ---- batch mode (narrator-only stories): N pages in one call, split at the long pauses ----

BATCH_PAUSE_HINT = "At each blank line, pause for about two seconds."
SILENCE_RMS = 300  # int16 RMS below this = silence (about -40 dBFS)
SILENCE_MIN_S = 0.8
FRAME_S = 0.02


def frame_rms(pcm: bytes, frame_s: float = FRAME_S) -> list[float]:
    """RMS of each 20 ms frame of 16-bit mono PCM."""
    from array import array

    samples = array("h")
    samples.frombytes(pcm[: len(pcm) // 2 * 2])
    if sys.byteorder == "big":
        samples.byteswap()
    n = max(1, int(RATE * frame_s))
    out = []
    for i in range(0, len(samples), n):
        chunk = samples[i : i + n]
        out.append((sum(s * s for s in chunk) / len(chunk)) ** 0.5)
    return out


def silences(pcm: bytes, min_s: float = SILENCE_MIN_S, rms_max: float = SILENCE_RMS) -> list[tuple[int, int]]:
    """Silent runs (start, end) in samples, at least min_s long, not touching the start or the end of the audio."""
    rms = frame_rms(pcm)
    n = int(RATE * FRAME_S)
    runs, start = [], None
    for i, r in enumerate(rms + [rms_max + 1]):  # sentinel closes a final run
        if r < rms_max and start is None:
            start = i
        elif r >= rms_max and start is not None:
            if start > 0 and i < len(rms) and (i - start) * FRAME_S >= min_s:
                runs.append((start * n, i * n))
            start = None
    return runs


CANDIDATE_MIN_S = 0.35  # silences this long can be a cut between lines / pages (a pause after "!" can be longer)


def speech_span(pcm: bytes, rms_max: float = SILENCE_RMS) -> tuple[int, int]:
    """(first, last) sample with speech: leading and trailing silence are not part of the timeline."""
    rms = frame_rms(pcm)
    n = int(RATE * FRAME_S)
    loud = [i for i, r in enumerate(rms) if r >= rms_max]
    if not loud:
        return 0, len(pcm) // 2
    return loud[0] * n, min(len(pcm) // 2, (loud[-1] + 1) * n)


def expected_cuts(pcm: bytes, text_lengths: list[int], runs: list[tuple[int, int]]) -> tuple[list[int], float, float]:
    """Where the N-1 cuts should fall: speech time + the pauses between lines (Menna, 2026-11-24; the old share of
    characters x total time drifted when the reader paused ~2 s between lines).
    Expected cut k = start + rate x (characters of lines 1..k) + (k-1) x P + P/2, where
    P = typical pause between lines = median of the N-1 longest silences, and
    rate = (speech span - (N-1) x P) / all characters, fitted on this batch.
    Returns (cuts in samples, rate in s per character, P in s)."""
    n = len(text_lengths)
    start, end = speech_span(pcm)
    longest = sorted((b - a for a, b in runs), reverse=True)[: n - 1]
    pause = sorted(longest)[len(longest) // 2] if longest else 0
    rate = max(1, (end - start) - (n - 1) * pause) / max(1, sum(text_lengths))  # samples per character
    out, acc = [], 0
    for k, chars in enumerate(text_lengths[:-1]):
        acc += chars
        out.append(round(start + rate * acc + k * pause + pause / 2))
    return out, rate / RATE, pause / RATE


RATIO_MIN, RATIO_MAX = 0.6, 1.6  # length check: a piece's SPEECH time vs its fitted speech time (Menna, 2026-11-23/24)
TIE_S = 0.5  # candidates this close in distance to an expected cut count as a tie -> the longer silence wins


def choose_cuts(candidates: list[int], expected: list[int], lengths: list[int] | None = None,
                tie: int = round(TIE_S * RATE)) -> list[int] | None:
    """Pick len(expected) candidates, strictly in order, minimising the total distance to the expected cut points
    (dynamic programming, O(N·M²)). None if there are fewer candidates than cuts.
    lengths (silence lengths, same units): for each expected cut, the candidates whose distance is within `tie` of
    the closest one all cost the same, and among them the LONGER silence wins (a short pause inside a line, e.g.
    after «دقيقتين،», must not beat the real pause between two lines by a few hundredths of a second)."""
    k, m = len(expected), len(candidates)
    if m < k:
        return None

    def step(i: int, j: int) -> tuple[float, float]:  # (distance, -silence length), compared in that order
        d = abs(candidates[j] - expected[i])
        if lengths is None:
            return d, 0
        d_min = min(abs(c - expected[i]) for c in candidates)
        return (d_min, -lengths[j]) if d <= d_min + tie else (d, 0)

    inf = (float("inf"), 0)
    add = lambda a, b: (a[0] + b[0], a[1] + b[1])  # noqa: E731
    cost = [[inf] * m for _ in range(k)]
    back = [[-1] * m for _ in range(k)]
    for j in range(m):
        cost[0][j] = step(0, j)
    for i in range(1, k):
        for j in range(i, m):
            best, arg = inf, -1
            for p in range(i - 1, j):
                if cost[i - 1][p] < best:
                    best, arg = cost[i - 1][p], p
            if arg >= 0:
                cost[i][j] = add(best, step(i, j))
                back[i][j] = arg
    j = min(range(m), key=lambda x: cost[k - 1][x])
    if cost[k - 1][j][0] == float("inf"):
        return None
    picked = [j]
    for i in range(k - 1, 0, -1):
        j = back[i][j]
        picked.append(j)
    return [candidates[x] for x in reversed(picked)]


def split_report(pcm: bytes, text_lengths: list[int], cuts_s: list[float] | None = None,
                 details: list | None = None) -> tuple[list[bytes] | None, list[str]]:
    """Cut a batch into len(text_lengths) pieces. Candidates = silences >= 0.35 s (cut in their middle); the N-1
    cuts are the in-order candidates closest to the expected cuts (expected_cuts: speech time + pauses).
    Length check: exactly N pieces, and each piece's SPEECH time (pauses around it trimmed) within 0.6x-1.6x of
    rate x its characters. Automatic cuts: a failed check returns None (nothing is used).
    cuts_s: manual cut times in seconds (N-1, increasing) instead of the automatic choice; then an out-of-range
    piece is only a WARNING and the pieces are returned (Menna listens to every clip).
    details: if a list is given, it gets (speech s, expected s, ratio, ok) per piece.
    Returns (pieces or None, report lines: silences, fit, cuts and each piece's speech length vs expected)."""
    n = len(text_lengths)
    if n == 1:
        return [pcm], ["single line: no split"]
    sec = lambda samples: samples / RATE  # noqa: E731
    runs = silences(pcm, min_s=CANDIDATE_MIN_S)
    report = ["silences (start s, length s): " + (", ".join(f"({sec(a):.2f}, {sec(b - a):.2f})" for a, b in runs) or "none")]
    mids = [(a + b) // 2 for a, b in runs]
    expected, rate_s, pause_s = expected_cuts(pcm, text_lengths, runs)
    report.append(f"fitted: {rate_s:.3f} s per character, {pause_s:.2f} s pause between lines")
    report.append("expected cuts (s): " + ", ".join(f"{sec(e):.2f}" for e in expected))
    if cuts_s is not None:
        cuts = [round(c * RATE) for c in cuts_s]
        if len(cuts) != n - 1 or any(b <= a for a, b in zip([0] + cuts, cuts + [len(pcm) // 2])):
            report.append(f"FAIL: --cuts needs {n - 1} increasing time(s) inside 0-{sec(len(pcm) // 2):.2f} s, got {cuts_s}")
            return None, report
        report.append("manual cuts (s): " + ", ".join(f"{sec(c):.2f}" for c in cuts))
    else:
        cuts = choose_cuts(mids, expected, [b - a for a, b in runs])
        if cuts is None:
            report.append(f"FAIL: {len(mids)} candidate silence(s) for {n - 1} cut(s)")
            return None, report
        report.append("chosen cuts (s): " + ", ".join(f"{sec(c):.2f}" for c in cuts))
    bounds = [0] + [c * 2 for c in cuts] + [len(pcm)]  # byte offsets (2 bytes per sample)
    pieces = [pcm[bounds[i] : bounds[i + 1]] for i in range(n)]
    manual = cuts_s is not None
    ok = len(pieces) == n
    for i, (piece, chars) in enumerate(zip(pieces, text_lengths), start=1):
        got = len(trim(piece)) / 2 / RATE  # speech only: the pauses around a line are not counted
        want = rate_s * chars
        ratio = got / max(1e-6, want)
        good = RATIO_MIN <= ratio <= RATIO_MAX
        ok = ok and good
        if details is not None:
            details.append((got, want, ratio, good))
        flag = "ok" if good else ("WARNING (manual cuts: kept)" if manual else "OUT OF RANGE")
        report.append(f"piece {i}: {got:.2f} s speech vs expected {want:.2f} s ({chars} chars, x{ratio:.2f}) {flag}")
    if manual and len(pieces) == n:
        return pieces, report
    return (pieces if ok else None), report


def split_pages(pcm: bytes, text_lengths: list[int]) -> list[bytes] | None:
    """split_report without the report."""
    return split_report(pcm, text_lengths)[0]


# ---- saved batches: the raw audio is kept before splitting, so a failed split never wastes a request ----

BATCH_DIR = Path(__file__).resolve().parent / "_batches"  # gitignored


def save_batch(pcm: bytes, job: str, target: Path, items: list[tuple[str, str]], batch_dir: Path | None = None) -> Path:
    """Raw batch audio (WAV) + <same name>.json with the job, the target and the (id, text) list. Returns the json."""
    folder = batch_dir or BATCH_DIR
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{time.strftime('%Y%m%d-%H%M%S')}-{job}-{items[0][0].replace('/', '_')}-{len(items)}"
    (folder / f"{stem}.wav").write_bytes(wav_header(len(pcm)) + pcm)
    meta = folder / f"{stem}.json"
    meta.write_text(json.dumps({"job": job, "target": str(Path(target).resolve()), "wav": f"{stem}.wav",
                                "items": [{"id": i, "text": t} for i, t in items]}, ensure_ascii=False, indent=1) + "\n",
                    encoding="utf-8")
    print(f"  raw batch saved: {meta}", flush=True)
    return meta


def load_batch(meta: Path) -> tuple[dict, bytes]:
    info = json.loads(meta.read_text(encoding="utf-8"))
    raw = (meta.parent / info["wav"]).read_bytes()
    return info, raw[44:]  # skip the 44-byte WAV header written by wav_header


def print_report(lines: list[str]) -> None:
    for line in lines:
        print(f"    {line}", flush=True)


def to_mp3(pcm: bytes, kbps: int = 64) -> bytes:
    import lameenc

    enc = lameenc.Encoder()
    enc.set_bit_rate(kbps)
    enc.set_in_sample_rate(RATE)
    enc.set_channels(1)
    enc.set_quality(2)
    return bytes(enc.encode(pcm) + enc.flush())


def wav_header(n_bytes: int) -> bytes:  # used by tests / debugging
    return struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + n_bytes, b"WAVE", b"fmt ", 16, 1, 1, RATE, RATE * 2, 2, 16, b"data", n_bytes)


def page_jobs(story: dict) -> list[tuple[int, str, list[tuple[str, str]]]]:
    """(page number, file rel path, [(speaker, text), ...]); a girl version for pages that have girl lines."""
    jobs = []
    for i, page in enumerate(story["pages"], start=1):
        lines = page["lines"]
        jobs.append((i, f"audio/page-{i:02d}.mp3", [(ln["who"], ln["text"]) for ln in lines]))
        if any("textGirl" in ln for ln in lines):
            jobs.append((i, f"audio/page-{i:02d}-girl.mp3", [(ln["who"], ln.get("textGirl", ln["text"])) for ln in lines]))
    return jobs


@functools.lru_cache(maxsize=None)
def load_pronounce(path: Path = PRONOUNCE_FILE) -> dict[str, str]:
    """Word -> how to say it (diacritics), audio only; never shown on screen."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


ARABIC_MARKS = "ؐ-ًؚ-ٰٟۖ-ۭـ"  # harakat, shadda, sukun, tanween, tatweel
PREFIXES = "وفبل"  # one-letter prefixes a pronounce.json word may carry
WORD_CHAR = rf"[\w{ARABIC_MARKS}]"  # a diacritic is part of the word (Menna, 2026-11-24: «بصّت» became «بُصّّت»)


def speakable(text: str, pronounce: dict[str, str] | None = None) -> str:
    """Text sent to the TTS: no «» quote marks, and pronunciation fixes for whole words only.
    A word ends only where neither a letter nor a diacritic follows, so «بص» never matches inside «بصّت».
    A one-letter prefix و ف ب ل is allowed (Menna, 2026-11-24): «ورمشت» uses the «رمشت» rule -> «ورَمَشِتْ»;
    a word that has its own entry (e.g. «لعينيك») still uses that entry.
    One pass, longest words first: a replacement is never matched again by another entry."""
    out = text.replace("«", "").replace("»", "").strip()
    table = load_pronounce() if pronounce is None else pronounce
    if not table:
        return out
    alt = "|".join(re.escape(w) for w in sorted(table, key=len, reverse=True))
    pattern = rf"(?<!{WORD_CHAR})(?:(?P<whole>{alt})|(?P<pre>[{PREFIXES}])(?P<word>{alt}))(?!{WORD_CHAR})"

    def say(mt: re.Match) -> str:
        if mt.group("whole") is not None:
            return table[mt.group("whole")]
        return mt.group("pre") + table[mt.group("word")]

    return re.sub(pattern, say, out)


def is_narrator_only(story: dict) -> bool:
    return all(ln["who"] == "narrator" for page in story["pages"] for ln in page["lines"])


def page1_voice(who: str) -> Voice:
    """Looka's story page 1 settings (Menna's reference, commit 48b1a46): the narrator's page-1 style, voice Cleo,
    temperature 1; the other characters keep their agreed CAST voice and style, at temperature 1 too."""
    if who == "narrator":
        return Voice(CAST["narrator"].name, NARRATOR_PAGE1_STYLE, NARRATOR_PAGE1_TEMPERATURE)
    return Voice(CAST[who].name, CAST[who].style, NARRATOR_PAGE1_TEMPERATURE)


# Menna, 2026-11-24: the settings that made «قصة القمر» (dadd-moon pages 1, 3, 4, 5 on 2026-11-23 ~11:05, recorded in
# assets/stories/dadd-moon/audio/manifest.json; script = commit 5891507): voice Cleo, temperature 0.7, this narrator
# style. Kept here word for word so a later CAST change never alters it. (Those pages were one --batch request, so the
# pause hint was added to the style; page by page it is not needed.)
MOON_NARRATOR_STYLE = (
    "Natural everyday Cairene Egyptian Arabic (not Modern Standard Arabic). Like an Egyptian woman telling a bedtime "
    "حدوتة to a 7-year-old in a natural way, at a normal everyday speaking pace: warm, with a smile in her voice, "
    "clear and alive."
)
MOON_TEMPERATURE = 0.7


def moon_voice(who: str) -> Voice:
    """«قصة القمر» settings: the narrator's moon style, voice Cleo, temperature 0.7; others keep CAST, at 0.7."""
    if who == "narrator":
        return Voice(CAST["narrator"].name, MOON_NARRATOR_STYLE, MOON_TEMPERATURE)
    return Voice(CAST[who].name, CAST[who].style, MOON_TEMPERATURE)


def make_story(folder: Path, synth: Synth = gemini_synth, only: set[int] | None = None, force: bool = False,
               pause_s: float = 0, batch: int = 1, page1: bool = False, dry_run: bool = False,
               moon: bool = False) -> list[str]:
    """batch > 1 (narrator-only stories): up to `batch` pages per call, split at the long pauses; a batch whose
    split does not look right is redone page by page. Multi-speaker stories always go page by page.
    page1: every request uses the page-1 settings (page1_voice). dry_run: print the requests, no API call."""
    story_path = folder / "story.json"
    story = json.loads(story_path.read_text(encoding="utf-8"))
    made: list[str] = []
    todo = [(rel, lines) for page_no, rel, lines in page_jobs(story)
            if not (only and page_no not in only) and (force or not (folder / rel).exists())]
    if page1 and moon:
        raise ValueError("choose --page1 or --moon-style, not both")
    voice_of = page1_voice if page1 else moon_voice if moon else (lambda who: CAST[who])

    if dry_run:
        if batch > 1:
            print("--dry-run is only built for page-by-page story runs; nothing was sent")
            return []
        n_req = n_chars = 0
        for rel, lines in todo:
            turns = [(speakable(t), voice_of(who)) for who, t in lines]
            for chunk in chunks_of_two_voices(turns):
                n_req += 1
                chars = sum(len(t) for t, _ in chunk)
                n_chars += chars
                voices = list(dict.fromkeys(v.name for _, v in chunk))
                whos = list(dict.fromkeys(who for who, _ in lines))
                temps = {v.temperature for _, v in chunk}
                if n_req == 1 and (page1 or moon):
                    print(f"narrator style ({'page 1' if page1 else 'moon'}):\n{voice_of('narrator').style}\n")
                print(f"  request {n_req}: {rel}  {' + '.join(voices)} ({'multi' if len(voices) > 1 else 'single'}"
                      f"-speaker; {', '.join(whos)}), {len(chunk)} line(s), {chars} characters, "
                      f"temperature {temps.pop() if len(temps) == 1 and None not in temps else TEMPERATURE}")
        print(f"DRY RUN: {n_req} request(s), {n_chars} characters, {len(todo)} file(s); no API call made")
        return []

    (folder / "audio").mkdir(exist_ok=True)

    def one_page(rel: str, lines: list[tuple[str, str]]) -> None:
        turns = [(speakable(t), voice_of(who)) for who, t in lines]
        pcm = join_lines([call_with_retry(synth, c) for c in chunks_of_two_voices(turns)])
        save(rel, pcm)

    def save(rel: str, pcm: bytes) -> None:
        (folder / rel).write_bytes(to_mp3(pcm))
        made.append(rel)
        print("  made", rel, flush=True)

    try:
        if batch > 1 and not is_narrator_only(story):
            print("  --batch ignored: not a narrator-only story (page by page)", flush=True)
        if batch > 1 and is_narrator_only(story):
            narrator = CAST["narrator"]
            batch_voice = Voice(narrator.name, f"{narrator.style} {BATCH_PAUSE_HINT}")
            for i in range(0, len(todo), batch):
                group = todo[i : i + batch]
                texts = [" ".join(speakable(t) for _, t in lines) for _, lines in group]
                if len(group) == 1:
                    one_page(*group[0])
                else:
                    pcm = call_with_retry(synth, [("\n\n".join(texts), batch_voice)])
                    save_batch(pcm, "story", folder, [(rel, t) for (rel, _), t in zip(group, texts)])
                    pieces, report = split_report(pcm, [len(t) for t in texts])
                    print_report(report)
                    if pieces is None:
                        print(f"  batch {', '.join(r for r, _ in group)}: split check failed (raw audio kept in _batches), "
                              "redoing page by page", flush=True)
                        for rel, lines in group:
                            one_page(rel, lines)
                            time.sleep(pause_s)
                    else:
                        for (rel, _), piece in zip(group, pieces):
                            save(rel, piece)
                time.sleep(pause_s)
        else:
            for rel, lines in todo:
                one_page(rel, lines)
                time.sleep(pause_s)
    except QuotaExceeded:
        print("STOPPED: free daily quota reached (429). Run the same command tomorrow; finished files are kept.")
    finally:
        point_story_at_audio(folder)
    return made


def point_story_at_audio(folder: Path) -> None:
    """story.json gets audio / audioGirl for every page file that exists; the audio manifest is rewritten."""
    story_path = folder / "story.json"
    story = json.loads(story_path.read_text(encoding="utf-8"))
    for i, page in enumerate(story["pages"], start=1):
        if (folder / f"audio/page-{i:02d}.mp3").exists():
            page["audio"] = f"audio/page-{i:02d}.mp3"
        if (folder / f"audio/page-{i:02d}-girl.mp3").exists():
            page["audioGirl"] = f"audio/page-{i:02d}-girl.mp3"
    story_path.write_text(json.dumps(story, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    write_manifest(folder / "audio")


class BatchSplitFailed(RuntimeError):
    """An alert batch did not split cleanly: nothing of it is saved and the run stops (no line-by-line retry)."""


def make_voice_lines(lines_json: Path, synth: Synth = gemini_synth, only: set[str] | None = None, force: bool = False,
                     pause_s: float = 0, batch: int = 1, dry_run: bool = False) -> list[str]:
    """Looka's spoken alerts (all in her one voice: Tari + her exact story style).
    batch > 1: boy lines together and girl lines together, up to `batch` lines per call, split at the long pauses
    like narrator pages with the same checks. If a batch does not split cleanly: nothing of it is saved and the run
    STOPS (Menna, 2026-11-24: no automatic line-by-line retry, to save requests).
    dry_run: no API call; prints each request's exact text (after pronounce.json), voice and style, and the count."""
    data = json.loads(lines_json.read_text(encoding="utf-8"))
    looka = CAST["looka"]  # the alerts are Looka speaking: her exact voice and style from the story
    made: list[str] = []
    todo = [(vid, text) for vid, text in data["lines"].items()
            if not (only and vid not in only and vid.removesuffix("_girl") not in only)
            and (force or not (lines_json.parent / f"{vid}.mp3").exists())]
    if batch > 1:  # boy lines first, then girl lines; a batch never mixes the two
        boys = [x for x in todo if not x[0].endswith("_girl")]
        girls = [x for x in todo if x[0].endswith("_girl")]
        groups = [g[i : i + batch] for g in (boys, girls) for i in range(0, len(g), batch)]
    else:
        groups = [[x] for x in todo]
    batch_voice = Voice(looka.name, f"{looka.style} {BATCH_PAUSE_HINT}")

    if dry_run:
        for n, group in enumerate(groups, start=1):
            voice = batch_voice if len(group) > 1 else looka
            text = "\n\n".join(speakable(t) for _, t in group)
            print(f"--- request {n}/{len(groups)}: {', '.join(v for v, _ in group)}")
            print(f"voice: {voice.name}")
            print(f"style: {voice.style}")
            print(f"text:\n{text}\n")
        print(f"DRY RUN: {len(groups)} request(s) for {len(todo)} line(s); no API call made")
        return []

    def save(vid: str, pcm: bytes) -> None:
        target = lines_json.parent / f"{vid}.mp3"
        target.write_bytes(to_mp3(pcm))
        made.append(target.name)
        print("  made", target.name, flush=True)

    def one_line(vid: str, text: str) -> None:
        save(vid, call_with_retry(synth, [(speakable(text), looka)]))

    try:
        for group in groups:
            texts = [speakable(t) for _, t in group]
            if len(group) == 1:
                one_line(*group[0])
            else:
                pcm = call_with_retry(synth, [("\n\n".join(texts), batch_voice)])
                meta = save_batch(pcm, "voice", lines_json.parent, [(vid, t) for (vid, _), t in zip(group, texts)])
                pieces, report = split_report(pcm, [len(t) for t in texts])
                print_report(report)
                if pieces is None:
                    print(f"  raw audio kept: try again with no API call: --resplit {meta}", flush=True)
                    raise BatchSplitFailed(", ".join(v for v, _ in group))
                for (vid, _), piece in zip(group, pieces):
                    save(vid, piece)
            time.sleep(pause_s)
    except BatchSplitFailed as e:
        print(f"STOPPED: batch {e} did not split cleanly; nothing of it was saved. Files already made are kept.", flush=True)
    except QuotaExceeded:
        print("STOPPED: free daily quota reached (429). Run the same command tomorrow; finished files are kept.")
    write_manifest(lines_json.parent)
    return made


# ---- --by-speaker: every character's lines of a story in as few single-voice requests as possible ----
# Menna, 2026-11-24: Lulu's voice drifted between pages because every page was its own request. Here each
# speaker's lines go together (one voice, one style, one request where possible), are split at the long pauses,
# and every page is then built from its clips. Clips are cached as WAV in _batches/clips/<story id>/ so a stopped
# run never asks for the same line twice.

SPEAKER_ORDER = ["narrator", "looka", "grandma", "child"]
CLIP_GAP_S = 0.45  # silence between two clips on a page
CLIP_PAD_S = 0.05  # silence kept before / after the speech of each clip
MAX_BATCH_CHARS = 1500  # characters per request (our own cap to keep one request and its split manageable)
# Menna, 2026-11-24: the NARRATOR's --by-speaker request matches Looka's story page 1 (her reference for Lulu):
# the narrator style, voice and temperature of commit 48b1a46 (page-01.mp3 was committed with that script; every
# script version up to it had this same style and temperature=1). Only the pause hint is added (the split needs it).
# Looka / Teta and the page-by-page mode keep CAST and TEMPERATURE.
NARRATOR_PAGE1_STYLE = (f"{EG} A warm, gentle bedtime story for a 7-year-old: slow and clear, smiling, "
                        "soft pauses between sentences.")
NARRATOR_PAGE1_TEMPERATURE = 1.0


def speaker_voice(who: str, batch: bool) -> Voice:
    """The voice + style of one --by-speaker request (batch = more than one line: the pause hint is added)."""
    base = CAST[who]
    if who == "narrator":
        style, temperature = NARRATOR_PAGE1_STYLE, NARRATOR_PAGE1_TEMPERATURE
    else:
        style, temperature = base.style, None
    return Voice(base.name, f"{style} {BATCH_PAUSE_HINT}" if batch else style, temperature)


@dataclass
class Clip:
    cid: str  # p05-l2, or p11-l2-girl for a girl-only version
    page: int
    who: str
    text: str  # after speakable() (pronounce.json applied)


def story_clips(story: dict, pages: set[int] | None) -> list[Clip]:
    """Every line of the chosen pages; lines with textGirl also get a girl clip (same speaker)."""
    out = []
    for p, page in enumerate(story["pages"], start=1):
        if pages and p not in pages:
            continue
        for i, ln in enumerate(page["lines"], start=1):
            out.append(Clip(f"p{p:02d}-l{i}", p, ln["who"], speakable(ln["text"])))
            if "textGirl" in ln:
                out.append(Clip(f"p{p:02d}-l{i}-girl", p, ln["who"], speakable(ln["textGirl"])))
    return out


def speaker_requests(clips: list[Clip], max_chars: int = MAX_BATCH_CHARS) -> list[tuple[str, list[Clip]]]:
    """(speaker, clips) per request: speakers in SPEAKER_ORDER, lines in story order, as few requests as fit."""
    reqs: list[tuple[str, list[Clip]]] = []
    whos = SPEAKER_ORDER + sorted({c.who for c in clips} - set(SPEAKER_ORDER))
    for who in whos:
        group: list[Clip] = []
        for c in (c for c in clips if c.who == who):
            if group and sum(len(x.text) + 2 for x in group) + len(c.text) > max_chars:
                reqs.append((who, group))
                group = []
            group.append(c)
        if group:
            reqs.append((who, group))
    return reqs


def clip_dir(story: dict) -> Path:
    return BATCH_DIR / "clips" / story["id"]


def trim(pcm: bytes) -> bytes:
    """Cut the silence before and after the speech, keeping CLIP_PAD_S on each side."""
    a, b = speech_span(pcm)
    pad = int(RATE * CLIP_PAD_S)
    return pcm[max(0, a - pad) * 2 : min(len(pcm) // 2, b + pad) * 2]


def save_clips(folder: Path, story: dict, items: list[tuple[str, bytes]]) -> None:
    d = clip_dir(story)
    d.mkdir(parents=True, exist_ok=True)
    for cid, pcm in items:
        (d / f"{cid}.wav").write_bytes(wav_header(len(pcm)) + pcm)


def build_pages(folder: Path, story: dict, pages: set[int] | None, force: bool) -> list[str]:
    """page-XX.mp3 (and page-XX-girl.mp3 when the page has girl lines) from the cached clips, in line order,
    CLIP_GAP_S apart; a page is built only when all its clips exist. Existing page files need force."""
    d = clip_dir(story)
    made = []
    (folder / "audio").mkdir(exist_ok=True)

    def read(cid: str) -> bytes | None:
        f = d / f"{cid}.wav"
        return trim(f.read_bytes()[44:]) if f.exists() else None

    for p, page in enumerate(story["pages"], start=1):
        if pages and p not in pages:
            continue
        versions = [("", False)] + ([("-girl", True)] if any("textGirl" in ln for ln in page["lines"]) else [])
        for suffix, girl in versions:
            rel = f"audio/page-{p:02d}{suffix}.mp3"
            if (folder / rel).exists() and not force:
                print(f"  kept {rel} (exists; --force to rebuild)", flush=True)
                continue
            parts = []
            for i, ln in enumerate(page["lines"], start=1):
                cid = f"p{p:02d}-l{i}" + ("-girl" if girl and "textGirl" in ln else "")
                parts.append(read(cid))
            if any(x is None for x in parts):
                print(f"  {rel}: clips missing, not built", flush=True)
                continue
            out = bytearray()
            for k, x in enumerate(parts):
                out += (silence(CLIP_GAP_S) if k else b"") + x
            (folder / rel).write_bytes(to_mp3(bytes(out)))
            made.append(rel)
            print("  made", rel, flush=True)
    point_story_at_audio(folder)
    return made


def make_story_by_speaker(folder: Path, synth: Synth = gemini_synth, pages: set[int] | None = None, force: bool = False,
                          pause_s: float = 0, dry_run: bool = False, max_chars: int = MAX_BATCH_CHARS,
                          speakers: set[str] | None = None, redo: bool = False) -> list[str]:
    """Each speaker's lines in as few single-voice requests as possible, split at the long pauses (raw batch saved to
    _batches first), clips cached; then every page is joined from its clips. A failed split STOPS the run (nothing
    of that batch is used; the raw audio can be re-split with --resplit, with --cuts if needed)."""
    story = json.loads((folder / "story.json").read_text(encoding="utf-8"))
    clips = story_clips(story, pages)
    cached = {f.stem for f in clip_dir(story).glob("*.wav")} if clip_dir(story).exists() else set()
    if speakers:
        clips = [c for c in clips if c.who in speakers]
    todo = [c for c in clips if redo or c.cid not in cached]  # redo: ask again even for cached clips (overwritten)
    reqs = speaker_requests(todo, max_chars)

    if dry_run:
        print(f"DRY RUN --by-speaker: {folder.name}, pages {sorted({c.page for c in clips})}"
              + (f", speaker(s) {', '.join(sorted(speakers))}" if speakers else ""))
        n_cached = sum(c.cid in cached for c in clips)
        print(f"{len(clips)} clip(s) ({sum(c.cid.endswith('-girl') for c in clips)} girl-only), {n_cached} already "
              f"cached" + (" (--redo: they would be asked again and OVERWRITTEN)" if redo and n_cached else ""))
        for n, (who, group) in enumerate(reqs, start=1):
            voice = speaker_voice(who, len(group) > 1)
            print(f"\n=== request {n}/{len(reqs)}: {who} (voice {voice.name}), {len(group)} line(s), "
                  f"{sum(len(c.text) for c in group)} characters, temperature "
                  f"{voice.temperature if voice.temperature is not None else TEMPERATURE}, single-speaker")
            print(f"--- style:\n{voice.style}")
            print(f"--- transcript ({', '.join(c.cid for c in group)}):\n" + "\n\n".join(c.text for c in group))
        print(f"\nDRY RUN: {len(reqs)} request(s); no API call made")
        return []

    try:
        for n, (who, group) in enumerate(reqs, start=1):
            voice = speaker_voice(who, len(group) > 1)
            texts = [c.text for c in group]
            print(f"request {n}/{len(reqs)}: {who} ({voice.name}), {len(group)} line(s)", flush=True)
            if len(group) == 1:
                save_clips(folder, story, [(group[0].cid, call_with_retry(synth, [(texts[0], voice)]))])
            else:
                pcm = call_with_retry(synth, [("\n\n".join(texts), voice)])
                meta = save_batch(pcm, "speaker", folder, [(c.cid, c.text) for c in group])
                pieces, report = split_report(pcm, [len(t) for t in texts])
                print_report(report)
                if pieces is None:
                    raise BatchSplitFailed(f"{meta}")
                save_clips(folder, story, [(c.cid, x) for c, x in zip(group, pieces)])
            time.sleep(pause_s)
    except BatchSplitFailed as e:
        print(f"STOPPED: the batch did not split cleanly; its clips were not used. Re-split with no API call: "
              f"--resplit {e} (add --cuts if needed).", flush=True)
    except QuotaExceeded:
        print("STOPPED: free daily quota reached (429). Run the same command tomorrow; cached clips are kept.")
    return build_pages(folder, story, pages, force)


def resplit(meta: Path, cuts_s: list[float] | None = None, force: bool = False, clips_only: bool = False) -> list[str]:
    """Split a saved batch again (stories/tools/_batches/<name>.json) with NO API call; the files are saved only
    if the length check passes. story → <folder>/audio/page-XX.mp3 + story.json; voice → <folder>/<id>.mp3.
    cuts_s: manual cut times (seconds, N-1) instead of the automatic choice. Files that already exist are
    overwritten only with force=True; otherwise nothing is saved."""
    info, pcm = load_batch(meta)
    items = info["items"]
    target = Path(info["target"])
    print(f"resplit {meta.name}: {info['job']}, {len(items)} piece(s): {', '.join(x['id'] for x in items)}", flush=True)
    details: list = []
    pieces, report = split_report(pcm, [len(x["text"]) for x in items], cuts_s, details)
    print_report(report)
    warned = [x["id"] for x, d in zip(items, details) if not d[3]]
    if pieces is not None and warned:
        print(f"  WARNING: {len(warned)} piece(s) out of 0.6x-1.6x, kept because the cuts are manual — listen to: "
              f"{', '.join(warned)}", flush=True)
    if pieces is None:
        print("STOPPED: the split check failed; nothing was saved.", flush=True)
        return []
    if info["job"] == "speaker":  # clips of a --by-speaker batch: cache them, then build the pages they belong to
        story = json.loads((target / "story.json").read_text(encoding="utf-8"))
        existing = [x["id"] for x in items if (clip_dir(story) / f"{x['id']}.wav").exists()]
        if existing and not force:
            print(f"STOPPED: {len(existing)} clip(s) already cached ({', '.join(existing)}); add --force to overwrite. "
                  "Nothing was saved.", flush=True)
            return []
        save_clips(target, story, [(x["id"], piece) for x, piece in zip(items, pieces)])
        for n, (x, d) in enumerate(zip(items, details), start=1):
            w = x["text"].split()
            print(f"  clip {n:2d} {x['id']}: {d[0]:5.2f} s speech, x{d[2]:.2f}{'' if d[3] else ' WARNING'} | "
                  f"{' '.join(w[:3])} … {' '.join(w[-3:])}", flush=True)
        print(f"  saved {len(items)} clip(s) to {clip_dir(story)}", flush=True)
        if clips_only:
            print("  pages not built (--clips-only)", flush=True)
            return [f"{x['id']}.wav" for x in items]
        return build_pages(target, story, {int(x["id"][1:3]) for x in items}, force)
    rels =[x["id"] if info["job"] == "story" else f"{x['id']}.mp3" for x in items]
    existing = [r for r in rels if (target / r).exists()]
    if existing and not force:
        print(f"STOPPED: {len(existing)} file(s) already exist ({', '.join(existing)}); add --force to overwrite. "
              "Nothing was saved.", flush=True)
        return []
    made = []
    for rel, piece in zip(rels, pieces):
        (target / rel).write_bytes(to_mp3(piece))
        made.append(rel)
        print("  made", rel, flush=True)
    if info["job"] == "story":
        point_story_at_audio(target)
    else:
        write_manifest(target)
    return made


def write_manifest(folder: Path) -> None:
    (folder / "manifest.json").write_text(json.dumps({
        "tool": "Gemini TTS (Google AI Studio free tier)", "model": MODEL, "made": time.strftime("%Y-%m-%d"),
        "cast": {k: {"voice": v.name, "style": v.style} for k, v in CAST.items()},
        "alerts": "looka (same voice and style as in the story)", "temperature": TEMPERATURE,
        "pronounce": load_pronounce(),
        "note": "AI voices (SynthID watermark). Check Google's terms before any commercial release.",
    }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def parse_pages(spec: str) -> set[int]:
    """'2-15' or '2,3,7' or '2-5,9' -> page numbers."""
    out: set[int] = set()
    for part in (x.strip() for x in spec.split(",") if x.strip()):
        a, _, b = part.partition("-")
        out |= set(range(int(a), int(b or a) + 1))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job", nargs="?", choices=["story", "voice"])
    ap.add_argument("path", nargs="?", type=Path)
    ap.add_argument("--resplit", type=Path, metavar="BATCH_JSON",
                    help="split a saved batch from stories/tools/_batches/ again; no API call")
    ap.add_argument("--cuts", default="", metavar="S1,S2,...",
                    help="with --resplit: manual cut times in seconds (N-1 values) instead of the automatic choice")
    ap.add_argument("--only", default="", help="story: page numbers '1,2'; voice: ids 'too_close,low_blink'")
    ap.add_argument("--force", action="store_true", help="remake files that exist")
    ap.add_argument("--pause", type=float, default=20.0, help="seconds between calls (gentle on the per-minute limit)")
    ap.add_argument("--batch", type=int, default=1,
                    help="pages (narrator-only story) or alert lines (voice) per call; 1 = one by one")
    ap.add_argument("--dry-run", action="store_true",
                    help="voice: no API call; print each request's text (after pronounce.json), voice, style and the count")
    ap.add_argument("--clips-only", action="store_true",
                    help="with --resplit of a --by-speaker batch: cache the clips but do not build the pages yet")
    ap.add_argument("--by-speaker", action="store_true",
                    help="story: each speaker's lines in as few single-voice requests as possible, pages joined "
                         "from the clips (--only takes '2-15' or '2,3,4')")
    ap.add_argument("--max-chars", type=int, default=MAX_BATCH_CHARS, help="--by-speaker: characters per request")
    ap.add_argument("--page1", action="store_true",
                    help="story, page by page: use Looka's story page-1 settings (narrator page-1 style, temperature 1)")
    ap.add_argument("--usage", action="store_true",
                    help="print today's local request count for the current key (no API call)")
    ap.add_argument("--moon-style", action="store_true",
                    help="story, page by page: the «قصة القمر» settings (moon narrator style, Cleo, temperature 0.7)")
    ap.add_argument("--redo", action="store_true",
                    help="--by-speaker: ask again for clips that are already cached (they are overwritten; back up first)")
    ap.add_argument("--speaker", default="", help="--by-speaker: only these speakers, e.g. 'narrator' or 'looka,grandma'")
    a = ap.parse_args(argv)
    if a.usage:
        print_usage()
        return
    if a.cuts and not a.resplit:
        ap.error("--cuts works only with --resplit")
    if a.resplit:
        cuts = [float(x) for x in a.cuts.split(",") if x.strip()] or None
        made = resplit(a.resplit, cuts, force=a.force, clips_only=a.clips_only)
        print(f"made {len(made)} file(s) (no API call)")
        return
    if not a.job or not a.path:
        ap.error("job and path are required (or use --resplit BATCH_JSON)")
    if a.by_speaker:
        if a.job != "story":
            ap.error("--by-speaker is for the story job")
        pages = parse_pages(a.only) or None
        speakers = {x.strip() for x in a.speaker.split(",") if x.strip()} or None
        unknown = (speakers or set()) - set(CAST)
        if unknown:
            ap.error(f"unknown speaker(s): {', '.join(sorted(unknown))}; known: {', '.join(CAST)}")
        made = make_story_by_speaker(a.path, pages=pages, force=a.force, pause_s=a.pause, dry_run=a.dry_run,
                                     max_chars=a.max_chars, speakers=speakers, redo=a.redo)
        if not a.dry_run:
            print(f"made {len(made)} file(s)")
        return
    if a.job == "story":
        if (a.page1 or a.moon_style) and a.batch > 1:
            ap.error("--page1 / --moon-style are for page-by-page runs (no --batch)")
        if a.page1 and a.moon_style:
            ap.error("choose --page1 or --moon-style, not both")
        only = parse_pages(a.only) or None
        made = make_story(a.path, only=only, force=a.force, pause_s=a.pause, batch=max(1, a.batch), page1=a.page1,
                          dry_run=a.dry_run, moon=a.moon_style)
        if a.dry_run:
            return
    else:
        only_ids = {x.strip() for x in a.only.split(",") if x.strip()} or None
        made = make_voice_lines(a.path, only=only_ids, force=a.force, pause_s=a.pause, batch=max(1, a.batch), dry_run=a.dry_run)
        if a.dry_run:
            return
    print(f"made {len(made)} file(s)")


if __name__ == "__main__":
    sys.exit(main())
